"""全局配置: 数据规模、模型结构、蒸馏超参、缓存策略、自测阈值。"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any


# 12 个模拟手语动作类别
CLASS_NAMES = [
    "hello", "thanks", "sorry", "yes", "no", "help",
    "eat", "drink", "sleep", "work", "friend", "home",
]


@dataclass
class Config:
    # ---------- 数据 ----------
    n_classes: int = 12
    input_dim: int = 48
    n_train: int = 720
    n_val: int = 240
    n_aug: int = 2                      # 每个训练样本的随机增强份数
    aug_noise: float = 0.35             # 增强高斯噪声标准差
    aug_scale: float = 0.12             # 增强随机缩放幅度
    # 老师自己偏弱的类别(看板会标红, 训练时可自动降低老师软标签权重)
    weak_classes: tuple = (9, 11)
    weak_extra_noise: float = 1.6       # 弱类额外特征噪声
    seed: int = 20261130

    # ---------- 老师模型 ----------
    teacher_hidden: tuple = (128, 96)
    teacher_epochs: int = 60
    teacher_lr: float = 0.01
    teacher_weight_decay: float = 1e-4
    teacher_batch: int = 64

    # ---------- 学生模型 ----------
    student_hidden: tuple = (32,)
    student_epochs: int = 80
    student_lr: float = 0.015
    student_weight_decay: float = 2e-4
    student_batch: int = 64

    # ---------- 蒸馏 ----------
    alpha: float = 0.6                  # 软标签(老师)损失权重, 硬标签权重 = 1-alpha
    temperature: float = 4.0            # 软化温度 T
    cache_top_k: int = 5                # 每个样本只保留概率最高的 K 个类 (0=完整输出)
    shard_size: int = 256               # 缓存分片大小(增强样本条目数)
    # 老师在某类上准确率低于该值时, 该类样本软标签权重乘以下列系数
    weak_class_threshold: float = 0.75
    weak_class_weight: float = 0.4

    # ---------- 自测验收阈值 ----------
    student_teacher_ratio: float = 0.85  # 学生准确率 >= 老师准确率 * 该比例
    cache_size_ratio: float = 0.5        # top-K 缓存大小 <= 完整缓存 * 该比例
    topk_gap_tolerance: float = 0.05     # top-K 学生与完整缓存学生准确率差距上限

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["weak_classes"] = list(self.weak_classes)
        return out

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        valid = {f.name for f in dataclasses.fields(cls)}
        d = {k: (tuple(v) if k == "weak_classes" else v) for k, v in d.items() if k in valid}
        return cls(**d)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
