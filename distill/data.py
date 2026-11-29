"""合成手语特征数据 + 确定性随机增强。

真实场景里输入是手语视频, 这里用可分的高斯团模拟每个动作类别的特征
分布, 让小网络也能学到结构; 弱类额外加噪, 用来演示"老师自己也不准"
的类别分析。
"""
from __future__ import annotations

import numpy as np

from .config import Config


def _rng(seed) -> np.random.Generator:
    return np.random.default_rng(seed)


class Dataset:
    """内存数据集: X [N,D] float32, y [N] int。"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X.astype(np.float32, copy=False)
        self.y = y.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return self.X.shape[0]


def generate_data(cfg: Config):
    """生成训练/验证集。类别均衡, 每类有固定的原型方向。"""
    rng = _rng(cfg.seed)
    d = cfg.input_dim
    # 每个类别一个随机原型 + 类内协方差, 固定种子 => 固定数据
    prototypes = rng.normal(size=(cfg.n_classes, d)).astype(np.float32)
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    # 每类随机缩放半径, 让类别难度不同
    radii = rng.uniform(2.5, 4.0, size=cfg.n_classes).astype(np.float32)

    def make(n: int):
        X = np.empty((n, d), np.float32)
        y = np.repeat(np.arange(cfg.n_classes, dtype=np.int64), n // cfg.n_classes)
        for c in range(cfg.n_classes):
            idx = np.where(y == c)[0]
            base = prototypes[c] * radii[c]
            noise = rng.normal(scale=1.0, size=(len(idx), d))
            if c in cfg.weak_classes:
                # 弱类: 类内散布大, 老师也会犯错
                noise *= cfg.weak_extra_noise
            X[idx] = base + noise
        return Dataset(X, y)

    train = make(cfg.n_train)
    val = make(cfg.n_val)
    return train, val


def augment(X: np.ndarray, rng: np.random.Generator, cfg: Config) -> np.ndarray:
    """随机增强: 逐特征高斯噪声 + 整体随机缩放(模拟动作幅度变化)。"""
    n = X.shape[0]
    scale = rng.uniform(1.0 - cfg.aug_scale, 1.0 + cfg.aug_scale, size=(n, 1)).astype(np.float32)
    noise = rng.normal(scale=cfg.aug_noise, size=X.shape).astype(np.float32)
    return (X * scale + noise).astype(np.float32)


class AugmentedIndex:
    """增强样本索引: 每个 (原样本 i, 增强份 a) 对应一条独立样本。

    老师缓存按增强后的样本逐条计算并存储, 保证学生拿到的软标签与
    自己看到的增强输入严格对应(需求 3)。
    """

    def __init__(self, base: Dataset, cfg: Config):
        self.base = base
        self.n_aug = cfg.n_aug
        self.pairs = [(i, a) for i in range(len(base)) for a in range(cfg.n_aug)]
        # 每个 pair 独立 RNG key, 重算任意分片都能复现同一份增强
        self._aug_seeds = [
            np.random.default_rng([cfg.seed, 17, i, a]).integers(0, 2**31 - 1)
            for (i, a) in self.pairs
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def build_all(self, cfg: Config) -> Dataset:
        """构造全部增强样本(顺序与 pairs 一致)。"""
        Xs, ys = [], []
        for (i, a), s in zip(self.pairs, self._aug_seeds):
            rng = np.random.default_rng(s)
            Xs.append(augment(self.base.X[i:i + 1], rng, cfg)[0])
            ys.append(self.base.y[i])
        return Dataset(np.stack(Xs), np.stack(ys))

    def build_range(self, start: int, end: int, cfg: Config) -> Dataset:
        """只构造 [start,end) 区间的增强样本, 供分片计算缓存。"""
        Xs, ys = [], []
        for pos in range(start, end):
            i, _a = self.pairs[pos]
            rng = np.random.default_rng(self._aug_seeds[pos])
            Xs.append(augment(self.base.X[i:i + 1], rng, cfg)[0])
            ys.append(self.base.y[i])
        return Dataset(np.stack(Xs), np.stack(ys))
