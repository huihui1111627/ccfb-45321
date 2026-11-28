"""Configuration for the distillation demo.

Everything is deterministic given ``seed``: data, augmentations, teacher init,
student init, batch order and augmentation parameters are all derived from
seeded generators.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class DataConfig:
    seed: int = 20260101
    num_classes: int = 32          # 手语动作类别
    dim: int = 48                  # 视频特征维度
    n_train: int = 3200
    n_val: int = 2000
    center: float = 3.4            # 类中心到原点的距离（越大越可分）
    base_sigma: float = 0.9        # 每个类的观测噪声
    hard_sigma_mult: float = 1.4   # 难类（易混淆手势）的噪声倍数
    near_confusions: list = field(
        default_factory=lambda: [[0, 1], [2, 3], [6, 7], [10, 11],
                                  [12, 13], [14, 15], [24, 25]])
    hard_classes: list = field(default_factory=lambda: [16, 17, 18, 26, 27, 30, 31])
    # 数据增强：逐样本按 p 概率施加，位移/缩放/噪声分别由增强种子决定
    aug_flip_p: float = 0.5
    aug_shift_p: float = 0.5
    aug_shift_scale: float = 0.18
    aug_scale_p: float = 0.5
    aug_scale_range: tuple = (0.92, 1.08)
    aug_noise_p: float = 0.5
    aug_noise_scale: float = 0.25


@dataclass
class TeacherConfig:
    seed: int = 101
    hidden: int = 160
    epochs: int = 24
    batch_size: int = 64
    lr: float = 0.03
    l2: float = 1e-4
    # 模拟：老师比学生慢几十倍，每样本的额外"计算"时间（毫秒）
    ms_per_sample_slowdown: float = 0.20


@dataclass
class StudentConfig:
    name: str = "student"
    hidden: int = 24
    epochs: int = 14
    batch_size: int = 64
    lr: float = 0.02
    l2: float = 1e-4
    temperature: float = 2.0      # 软化程度
    teacher_weight: float = 0.7   # KD 部分总权重
    # 老师不确定（置信度低）的样本按配置调低老师那部分的比重
    low_conf_threshold: float = 0.55
    low_conf_weight_scale: float = 0.35
    # 按类别调低：老师在这些类别上本来就不准的样本，KD 权重再乘
    weak_class_weight_scale: float = 0.35


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    student: StudentConfig = field(default_factory=StudentConfig)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        def build(cls, sub):
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in sub.items() if k in known})

        return Config(data=build(DataConfig, d.get("data", {})),
                      teacher=build(TeacherConfig, d.get("teacher", {})),
                      student=build(StudentConfig, d.get("student", {})))

    def subset_dict(self, only_student=False):
        d = self.to_dict()
        if only_student:
            return {"student": d["student"]}
        return d


def config_hash(cfg: Config, only_student: bool = False) -> str:
    """Teacher cache / student run are keyed by config so that reruns hit the
    same cache or are guaranteed to be bit-identical."""
    payload = json.dumps(cfg.subset_dict(only_student), sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]
