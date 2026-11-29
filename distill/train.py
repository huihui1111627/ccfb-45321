"""训练流程: 老师硬标签训练 + 学生读缓存蒸馏训练。

学生训练不依赖老师在线推理, 只从 TeacherCache 读软标签; 缓存只完成
一部分时也能先训已就绪的样本(需求 5)。所有过程事件写入 JSONL,
Web 看板按文件读取展示。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np

from .cache import TeacherCache
from .config import CLASS_NAMES, Config
from .data import AugmentedIndex, Dataset
from .metrics import accuracy, class_gaps, per_class_recall
from .models import (Adam, MLP, hard_cross_entropy, soft_distill_weighted)


# ---------------------------------------------------------------- 日志

class RunLogger:
    """一次训练运行的 JSONL 事件日志 + 最终摘要。"""

    def __init__(self, run_dir: str):
        self.dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.events_path = os.path.join(run_dir, "events.jsonl")
        self._fh = open(self.events_path, "a", encoding="utf-8")

    def log(self, event: dict) -> None:
        event = {"t": time.time(), **event}
        self._fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def save_summary(self, summary: dict, name: str = "summary.json") -> None:
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- 老师训练

def train_teacher(train: Dataset, val: Dataset, cfg: Config,
                  logger: RunLogger | None = None) -> MLP:
    """用真实标签训练老师网络(一次性成本, 之后输出全部走缓存)。"""
    rng = np.random.default_rng(cfg.seed + 1)
    sizes = (cfg.input_dim,) + tuple(cfg.teacher_hidden) + (cfg.n_classes,)
    model = MLP(sizes, seed=cfg.seed + 2)
    opt = Adam(model, cfg.teacher_lr)
    n = len(train)
    for epoch in range(cfg.teacher_epochs):
        perm = rng.permutation(n)
        for st in range(0, n, cfg.teacher_batch):
            idx = perm[st:st + cfg.teacher_batch]
            probs = model.forward(train.X[idx], cache=True)
            loss, dlogits = hard_cross_entropy(probs, train.y[idx])
            dW, db = model.backward(dlogits, cfg.teacher_weight_decay)
            opt.step(dW, db)
        if logger is not None and (epoch % 5 == 0 or epoch == cfg.teacher_epochs - 1):
            tr = accuracy(model.forward(train.X), train.y)
            va = accuracy(model.forward(val.X), val.y)
            logger.log({"event": "teacher_epoch", "epoch": epoch,
                        "loss": loss, "train_acc": tr, "val_acc": va})
    return model


# ---------------------------------------------------------------- 学生蒸馏

@dataclass
class TrainOptions:
    run_name: str = "student"
    val_every: int = 5            # 每隔多少 epoch 在验证集评估
    downweight_weak: bool = True  # 老师弱类软标签降权(需求 7)
    class_weight_override: dict | None = None  # 手动指定类别软标签权重


class Distiller:
    """读 TeacherCache 训练学生。"""

    def __init__(self, cache: TeacherCache, aug_index: AugmentedIndex,
                 val: Dataset, teacher_val_probs: np.ndarray,
                 cfg: Config, logger: RunLogger, opts: TrainOptions):
        self.cache = cache
        self.aug = aug_index
        self.aug_ds = aug_index.build_all(cfg)   # 增强样本特征(与 pair 同序)
        self.val = val
        self.teacher_val = teacher_val_probs
        self.cfg = cfg
        self.logger = logger
        self.opts = opts
        self.class_weights = self._compute_class_weights()
        sizes = (cfg.input_dim,) + tuple(cfg.student_hidden) + (cfg.n_classes,)
        self.model = MLP(sizes, seed=cfg.seed + 101)
        self.opt = Adam(self.model, cfg.student_lr)
        self.rng = np.random.default_rng(cfg.seed + 202)

    def _compute_class_weights(self) -> np.ndarray:
        """根据老师在各类上的验证集召回决定软标签权重。"""
        cfg = self.cfg
        rec = per_class_recall(self.teacher_val, self.val.y, cfg.n_classes)
        w = np.ones(cfg.n_classes, np.float32)
        if self.opts.downweight_weak:
            for c in range(cfg.n_classes):
                if not np.isnan(rec[c]) and rec[c] < cfg.weak_class_threshold:
                    w[c] = cfg.weak_class_weight
        if self.opts.class_weight_override:
            for c, vw in self.opts.class_weight_override.items():
                w[int(c)] = float(vw)
        self.logger.log({"event": "class_weights", "weights": w.tolist(),
                         "teacher_recall": np.nan_to_num(rec).tolist()})
        return w

    def _ready_arrays(self):
        """当前缓存已就绪的位置、特征、标签、软标签概率。"""
        pairs = self.cache.ready_pairs()
        positions = [p for p, _i, _a in pairs]
        if not positions:
            return None
        X = self.aug_ds.X[positions]
        y = self.aug_ds.y[positions]
        t_probs = self.cache.get_probs(positions)
        return positions, X, y, t_probs

    def evaluate(self) -> dict:
        sp = self.model.forward(self.val.X)
        gaps = class_gaps(sp, self.teacher_val, self.val.y, self.cfg.n_classes)
        return {"student_val_acc": gaps["student_acc"],
                "teacher_val_acc": gaps["teacher_acc"],
                "student_recall": gaps["student_recall"].tolist(),
                "teacher_recall": gaps["teacher_recall"].tolist(),
                "gap": gaps["gap"].tolist(),
                "worst_order": gaps["worst_order"]}

    def train(self, epochs: int | None = None) -> dict:
        cfg = self.cfg
        epochs = cfg.student_epochs if epochs is None else epochs
        ready = self._ready_arrays()
        if ready is None:
            raise RuntimeError("缓存尚无可用分片, 无法开始学生训练")
        positions, X_all, y_all, t_all = ready
        self.logger.log({"event": "train_start", "ready_samples": len(positions),
                         "cache_fraction": self.cache.progress()["fraction"],
                         "class_weights": self.class_weights.tolist()})
        n = len(positions)
        step = 0
        for epoch in range(epochs):
            # 每个 epoch 重新查看缓存进度: 后台补算的新分片会被纳入
            if epoch > 0:
                fresh = self._ready_arrays()
                if fresh is not None and len(fresh[0]) > n:
                    positions, X_all, y_all, t_all = fresh
                    n = len(positions)
                    self.logger.log({"event": "cache_grew", "epoch": epoch,
                                     "ready_samples": n,
                                     "cache_fraction": self.cache.progress()["fraction"]})
            perm = self.rng.permutation(n)
            for st in range(0, n, cfg.student_batch):
                idx = perm[st:st + cfg.student_batch]
                Xb, yb, tb = X_all[idx], y_all[idx], t_all[idx]

                t0 = time.perf_counter()
                teacher_probs = self.cache.get_probs([positions[p] for p in idx])
                t_cache = time.perf_counter() - t0
                # 与分片批量读出的结果一致(读缓存计时才是真实路径)
                assert np.array_equal(teacher_probs, tb)

                t0 = time.perf_counter()
                probs = self.model.forward(Xb, cache=True)
                z = self.model._pre[-1]  # 输出层 logits(forward 已缓存)
                hard_loss, d_hard = hard_cross_entropy(probs, yb)
                w_per_sample = self.class_weights[yb]
                soft_loss, d_soft = soft_distill_weighted(
                    z, teacher_probs, cfg.temperature, w_per_sample)
                total = (1 - cfg.alpha) * hard_loss + cfg.alpha * soft_loss
                dlogits = (1 - cfg.alpha) * d_hard + cfg.alpha * d_soft
                dW, db = self.model.backward(dlogits, cfg.student_weight_decay)
                self.opt.step(dW, db)
                t_compute = time.perf_counter() - t0

                if step % 10 == 0:
                    self.logger.log({
                        "event": "train_step", "step": step, "epoch": epoch,
                        "loss": total, "hard_loss": hard_loss,
                        "soft_loss": soft_loss,
                        "alpha": cfg.alpha, "temperature": cfg.temperature,
                        "read_cache_s": t_cache, "compute_s": t_compute,
                        "batch_size": len(idx),
                    })
                step += 1

            if (epoch + 1) % self.opts.val_every == 0 or epoch == epochs - 1:
                metrics = self.evaluate()
                self.logger.log({"event": "validation", "epoch": epoch, **metrics})

        # 训练结束: 落盘学生验证输出与最终逐类差距
        sp = self.model.forward(self.val.X)
        np.savez(os.path.join(self.logger.dir, "student_val.npz"),
                 probs=sp.astype(np.float32), y=self.val.y)
        final = self.evaluate()
        final["class_names"] = list(CLASS_NAMES)
        final["ready_samples"] = n
        final["cache_fraction"] = self.cache.progress()["fraction"]
        self.logger.save_summary(final)
        self.logger.log({"event": "train_end", **{k: v for k, v in final.items()
                                                  if isinstance(v, (int, float, str))}})
        return final
