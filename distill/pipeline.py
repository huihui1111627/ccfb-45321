"""可复用的端到端流程: 数据 -> 老师 -> 缓存 -> 学生 -> 看板数据。"""
from __future__ import annotations

import os
import shutil

import numpy as np

from .cache import TeacherCache, compute_teacher_cache, load_teacher_val
from .config import Config
from .data import generate_data
from .train import Distiller, RunLogger, TrainOptions, train_teacher


def prepare_teacher(cfg: Config, out_dir: str, logger: RunLogger | None = None):
    """生成数据并训练老师; 老师权重落盘以便多次复用。"""
    os.makedirs(out_dir, exist_ok=True)
    train, val = generate_data(cfg)
    model_path = os.path.join(out_dir, "teacher.npz")
    if os.path.exists(model_path):
        from .models import MLP
        teacher = MLP((cfg.input_dim,) + tuple(cfg.teacher_hidden) + (cfg.n_classes,),
                      seed=cfg.seed + 2)
        sd = np.load(model_path)
        teacher.load_state_dict({"sizes": np.atleast_1d(sd["sizes"]).tolist(),
                                 "W": [sd[f"W{k}"] for k in range(len(sd["sizes"]) - 1)],
                                 "b": [sd[f"b{k}"] for k in range(len(sd["sizes"]) - 1)]})
        return train, val, teacher
    teacher = train_teacher(train, val, cfg, logger)
    sd = teacher.state_dict()
    np.savez(model_path, sizes=np.array(sd["sizes"]),
             **{f"W{k}": w for k, w in enumerate(sd["W"])},
             **{f"b{k}": b for k, b in enumerate(sd["b"])})
    return train, val, teacher


def build_cache(cfg: Config, out_dir: str, teacher, aug_index, top_k: int,
                pace_sleep: float = 0.0, should_stop=None) -> TeacherCache:
    """按指定 top_k 构建(或续算)一份老师缓存。"""
    cfg_k = Config.from_dict(cfg.to_dict())
    object.__setattr__(cfg_k, "cache_top_k", top_k)
    tag = "full" if top_k in (0, cfg.n_classes) else f"top{top_k}"
    cache_dir = os.path.join(out_dir, f"cache_{tag}")
    _train, val = generate_data(cfg)
    cache = compute_teacher_cache(teacher, aug_index, cfg_k, cache_dir,
                                  pace_sleep=pace_sleep, should_stop=should_stop,
                                  val=val)
    return cache


def train_student(cfg: Config, out_dir: str, cache: TeacherCache, aug_index,
                  run_name: str, opts: TrainOptions | None = None,
                  epochs: int | None = None) -> dict:
    """用一份缓存训练学生并返回最终摘要。"""
    val_data = load_teacher_val(cache.dir)
    opts = opts or TrainOptions(run_name=run_name)
    opts.run_name = run_name
    logger = RunLogger(os.path.join(out_dir, "runs", run_name))
    logger.log({"event": "run_config", "top_k": cache.top_k,
                "alpha": cfg.alpha, "temperature": cfg.temperature,
                "student_hidden": list(cfg.student_hidden)})
    distiller = Distiller(cache, aug_index,
                          _lazy_val(cfg), val_data["probs"], cfg, logger, opts)
    summary = distiller.train(epochs)
    logger.close()
    return summary


def _lazy_val(cfg: Config):
    _train, val = generate_data(cfg)
    return val


def reset_output(out_dir: str) -> None:
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
