"""老师输出缓存: 一次计算, 多次复用, top-K 压缩存储。

设计要点
--------
1. 缓存按"增强样本"逐条生成(AugmentedIndex 的 pair 顺序), 保证软标签
   与增强输入一一对应(需求 3)。
2. 分片存储 + 原子替换: 每个 shard 先写 .tmp 再 rename, 缓存构建中断后
   重跑只补缺片, 学生也永远不会读到写了一半的分片(需求 5)。
3. top-K 模式只存 K 个类别的 (索引, 概率); 读回时把缺失类补 0 并重新
   归一化, 还原成完整概率向量喂给学生(需求 1)。
4. 同一份缓存目录带配置指纹, 数据/增强/模型变了会被识别出来。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time

import numpy as np

from .config import Config
from .data import AugmentedIndex, Dataset
from .models import MLP


# 类数超过 uint8 范围时索引升级 uint16
def _index_dtype(n_classes: int):
    return np.uint8 if n_classes <= 255 else np.uint16


def cache_fingerprint(cfg: Config, teacher_state: dict | None = None) -> str:
    """配置 + 老师权重的指纹; 任一变化都会使旧缓存失效。"""
    payload = json.dumps(cfg.to_dict(), sort_keys=True).encode()
    h = hashlib.sha256(payload)
    if teacher_state is not None:
        for w in teacher_state["W"] + teacher_state["b"]:
            h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()[:16]


class TeacherCache:
    """老师缓存目录的读写句柄。"""

    META = "meta.json"
    VAL_DIR = "teacher_val"

    def __init__(self, cache_dir: str):
        self.dir = cache_dir
        with open(os.path.join(cache_dir, self.META), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.top_k: int = self.meta["top_k"]
        self.n_classes: int = self.meta["n_classes"]
        self.total: int = self.meta["total"]
        self.shard_size: int = self.meta["shard_size"]
        self.idx_dtype = _index_dtype(self.n_classes)
        self._load_shard_index()

    # ------------------------------------------------ 初始化/元数据

    @classmethod
    def create(cls, cache_dir: str, cfg: Config, n_pairs: int,
               fingerprint: str) -> "TeacherCache":
        os.makedirs(cache_dir, exist_ok=True)
        meta = {
            "fingerprint": fingerprint,
            "top_k": cfg.cache_top_k,
            "n_classes": cfg.n_classes,
            "total": n_pairs,
            "shard_size": cfg.shard_size,
            "n_aug": cfg.n_aug,
            "shards": [],          # [{file, start, end, bytes}]
            "done": 0,
            "finished": False,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": cfg.to_dict(),
        }
        with open(os.path.join(cache_dir, cls.META), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return cls(cache_dir)

    def _load_shard_index(self) -> None:
        """分片按 pair 位置顺序排列, 形成对 [0, done) 的连续覆盖。"""
        self.shards = sorted(self.meta["shards"], key=lambda s: s["start"])
        self.done = self.meta["done"]

    def _write_meta(self) -> None:
        tmp = os.path.join(self.dir, self.META + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(self.dir, self.META))

    # ------------------------------------------------ 分片写入

    def _write_shard(self, shard_id: int, start: int, end: int,
                     probs: np.ndarray) -> str:
        """原始 .npy 存储(无容器开销), 同目录临时文件 + 原子替换,
        保证学生永远读不到写了一半的分片。top-K 分片存两个数组文件。"""
        if self.top_k and self.top_k < self.n_classes:
            # 只保留概率最高的 K 个类, 按概率降序
            order = np.argpartition(-probs, self.top_k - 1, axis=1)[:, :self.top_k]
            rows = np.arange(probs.shape[0])[:, None]
            top_p = probs[rows, order]
            order2 = np.argsort(-top_p, axis=1)
            top_idx = np.take_along_axis(order, order2, axis=1).astype(self.idx_dtype)
            # 概率用 float16: 软标签对精度不敏感, 存储再省一半
            top_p = np.take_along_axis(top_p, order2, axis=1).astype(np.float16)
            # 未压缩原始数组: 缓存大小直接由 K 决定, 压缩比可预测
            idx_path = os.path.join(self.dir, f"shard_{shard_id:05d}.idx.npy")
            prb_path = os.path.join(self.dir, f"shard_{shard_id:05d}.prb.npy")
            tmp_i = os.path.join(self.dir, f".tmp_{shard_id:05d}.idx.npy")
            tmp_p = os.path.join(self.dir, f".tmp_{shard_id:05d}.prb.npy")
            np.save(tmp_i, top_idx, allow_pickle=False)
            np.save(tmp_p, top_p, allow_pickle=False)
            os.replace(tmp_i, idx_path)
            os.replace(tmp_p, prb_path)
            return prb_path  # 字节统计在 add_shard 里按两个文件合计
        path = os.path.join(self.dir, f"shard_{shard_id:05d}.full.npy")
        tmp = os.path.join(self.dir, f".tmp_{shard_id:05d}.full.npy")
        np.save(tmp, probs.astype(np.float32), allow_pickle=False)
        os.replace(tmp, path)
        return path

    def add_shard(self, start: int, end: int, probs: np.ndarray) -> None:
        assert start == self.meta["done"], "分片必须按 pair 顺序连续追加"
        shard_id = len(self.shards)
        path = self._write_shard(shard_id, start, end, probs)
        if self.top_k and self.top_k < self.n_classes:
            files = [os.path.basename(path).replace(".prb.npy", ".idx.npy"),
                     os.path.basename(path)]
        else:
            files = [os.path.basename(path)]
        size = sum(os.path.getsize(os.path.join(self.dir, f)) for f in files)
        self.meta["shards"].append(
            {"files": files, "start": start, "end": end, "bytes": size})
        self.meta["done"] = end
        self.meta["finished"] = (end >= self.total)
        self._write_meta()
        self._load_shard_index()

    # ------------------------------------------------ 读取

    def ready_pairs(self):
        """已就绪的 (全局位置, 原样本 i, 增强份 a) 列表, 按位置排序。"""
        n_aug = self.meta["n_aug"]
        return [(pos, pos // n_aug, pos % n_aug) for pos in range(self.done)]

    def _shard_for(self, pos: int) -> int:
        for sid, s in enumerate(self.shards):
            if s["start"] <= pos < s["end"]:
                return sid
        raise KeyError(pos)

    def get_probs(self, positions: list[int]) -> np.ndarray:
        """按全局位置取回概率, 重建为完整 [m, C] 向量。

        top-K 缓存: 缺失类补 0, 行内重新归一化(保留的概率质量之和
        归一为 1), 得到与完整缓存同形状的软标签。
        """
        out = np.empty((len(positions), self.n_classes), np.float32)
        by_shard: dict[int, list[int]] = {}
        for row, pos in enumerate(positions):
            by_shard.setdefault(self._shard_for(pos), []).append((row, pos))
        for sid, rows in by_shard.items():
            s = self.shards[sid]
            files = s["files"]
            if len(files) == 1:
                p = np.load(os.path.join(self.dir, files[0]))
            else:
                idx_f, prb_f = files
                top_idx = np.load(os.path.join(self.dir, idx_f)).astype(np.int64)
                top_prob = np.load(os.path.join(self.dir, prb_f))
                p = np.zeros((top_idx.shape[0], self.n_classes), np.float32)
                np.put_along_axis(p, top_idx, top_prob, axis=1)
                p /= p.sum(axis=1, keepdims=True)
            for row, pos in rows:
                out[row] = p[pos - s["start"]]
        return out

    # ------------------------------------------------ 统计

    def bytes_on_disk(self) -> int:
        """缓存数据文件总字节 = 训练软标签分片 + 老师验证输出。"""
        return self.train_bytes() + self.val_bytes()

    def train_bytes(self) -> int:
        """训练集老师软标签分片占用的字节(压缩比只看这部分)。"""
        return sum(s["bytes"] for s in self.shards)

    def val_bytes(self) -> int:
        vd = os.path.join(self.dir, self.VAL_DIR)
        if not os.path.isdir(vd):
            return 0
        return sum(os.path.getsize(os.path.join(vd, f)) for f in os.listdir(vd))

    def logical_array_bytes(self) -> int:
        """等效"完整概率缓存"的逻辑字节数, 用于算压缩比。"""
        return self.done * self.n_classes * 4

    def progress(self) -> dict:
        return {
            "done": self.done,
            "total": self.total,
            "finished": self.meta["finished"],
            "fraction": (self.done / self.total) if self.total else 0.0,
            "top_k": self.top_k,
            "n_classes": self.n_classes,
            "bytes": self.bytes_on_disk(),
            "train_bytes": self.train_bytes(),
            "val_bytes": self.val_bytes(),
            "logical_full_bytes": self.logical_array_bytes(),
            "shards": len(self.shards),
        }


# ---------------------------------------------------------------- 缓存构建

def compute_teacher_cache(teacher: MLP, aug_index: AugmentedIndex, cfg: Config,
                          cache_dir: str, pace_sleep: float = 0.0,
                          should_stop=None, val: Dataset | None = None) -> TeacherCache:
    """跑老师、落盘缓存。已存在且指纹一致时断点续算。

    pace_sleep: 每个分片前 sleep 秒数, 仅用于演示"缓存没算完学生先训"。
    val: 若提供, 立即把老师验证集输出落盘(不依赖训练缓存进度),
         保证学生在部分缓存阶段也能做验证评估。
    """
    fp = cache_fingerprint(cfg, teacher.state_dict())
    meta_path = os.path.join(cache_dir, TeacherCache.META)
    if os.path.exists(meta_path):
        cache = TeacherCache(cache_dir)
        if cache.meta.get("fingerprint") != fp:
            raise RuntimeError(f"缓存指纹不匹配(老师/配置已变更): {cache_dir}")
        if val is not None and not os.path.isdir(
                os.path.join(cache_dir, TeacherCache.VAL_DIR)):
            save_teacher_val(teacher, val, cache_dir)
        if cache.meta["finished"]:
            return cache
        start = cache.done
    else:
        os.makedirs(cache_dir, exist_ok=True)
        cache = TeacherCache.create(cache_dir, cfg, len(aug_index), fp)
        if val is not None:
            save_teacher_val(teacher, val, cache_dir)
        start = 0

    for st in range(start, len(aug_index), cfg.shard_size):
        if should_stop is not None and should_stop():
            break
        if pace_sleep:
            time.sleep(pace_sleep)
        en = min(st + cfg.shard_size, len(aug_index))
        batch = aug_index.build_range(st, en, cfg)
        probs = teacher.forward(batch.X)
        cache.add_shard(st, en, probs)
    return cache


def load_teacher_val(cache_dir: str) -> dict:
    """读取老师验证集输出缓存(两个并排 .npy 数组)。"""
    d = os.path.join(cache_dir, TeacherCache.VAL_DIR)
    return {"probs": np.load(os.path.join(d, "probs.npy")),
            "y": np.load(os.path.join(d, "y.npy"))}


def save_teacher_val(teacher: MLP, val: Dataset, cache_dir: str) -> None:
    """老师在验证集上的输出, 供看板做师生对比与类别分析。"""
    probs = teacher.forward(val.X)
    d = os.path.join(cache_dir, TeacherCache.VAL_DIR)
    tmp_d = os.path.join(cache_dir, ".tmp_teacher_val")
    os.makedirs(tmp_d, exist_ok=True)
    np.save(os.path.join(tmp_d, "probs.npy"), probs.astype(np.float32),
            allow_pickle=False)
    np.save(os.path.join(tmp_d, "y.npy"), val.y, allow_pickle=False)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.replace(tmp_d, d)
