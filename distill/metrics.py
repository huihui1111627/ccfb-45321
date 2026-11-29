"""评估指标: 总体准确率、逐类召回、师生类别差距。"""
from __future__ import annotations

import numpy as np


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float((probs.argmax(axis=1) == y).mean())


def per_class_recall(probs: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """每个类别的召回率(该类样本中被预测正确的比例), 无样本记 nan。"""
    pred = probs.argmax(axis=1)
    out = np.full(n_classes, np.nan)
    for c in range(n_classes):
        m = y == c
        if m.any():
            out[c] = float((pred[m] == c).mean())
    return out


def confusion_counts(probs: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    pred = probs.argmax(axis=1)
    cm = np.zeros((n_classes, n_classes), np.int64)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    return cm


def class_gaps(student_probs: np.ndarray, teacher_probs: np.ndarray,
               y: np.ndarray, n_classes: int) -> dict:
    """逐类对比: 老师召回、学生召回、差距(老师-学生), 按差距降序。"""
    t_rec = per_class_recall(teacher_probs, y, n_classes)
    s_rec = per_class_recall(student_probs, y, n_classes)
    gap = t_rec - s_rec
    order = np.argsort(-np.nan_to_num(gap, nan=-1.0))
    return {
        "teacher_recall": t_rec,
        "student_recall": s_rec,
        "gap": gap,
        "worst_order": order.tolist(),
        "teacher_acc": accuracy(teacher_probs, y),
        "student_acc": accuracy(student_probs, y),
    }
