"""纯 numpy 的 MLP、损失函数与 Adam 优化器。

老师和学生共用同一个 MLP 类, 只是隐藏层宽度/深度不同。
反向传播为手写梯度, 全程确定性(无随机 dropout 等), 配合固定种子
可以做到逐位复现。
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 数值工具

def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


# ---------------------------------------------------------------- MLP

class MLP:
    """全连接 ReLU 网络 + softmax 输出。"""

    def __init__(self, sizes: tuple[int, ...], seed: int):
        assert len(sizes) >= 2
        rng = np.random.default_rng(seed)
        self.sizes = tuple(sizes)
        self.W, self.b = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # He 初始化
            self.W.append((rng.normal(scale=np.sqrt(2.0 / fan_in),
                                      size=(fan_in, fan_out))).astype(np.float32))
            self.b.append(np.zeros(fan_out, np.float32))
        self._pre, self._act = None, None

    def forward(self, X: np.ndarray, cache: bool = False) -> np.ndarray:
        """返回 softmax 概率; cache=True 时保存中间量供反向传播。"""
        h = X.astype(np.float32, copy=False)
        pre, act = [], [h]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            pre.append(z)
            if k < len(self.W) - 1:
                h = np.maximum(z, 0.0)
            else:
                h = softmax(z)
            act.append(h)
        if cache:
            self._pre, self._act = pre, act
        return h

    def backward(self, dlogits: np.ndarray, weight_decay: float = 0.0):
        """从输出层 logits 梯度反传, 返回每层的 dW/db 列表。"""
        pre, act = self._pre, self._act
        dW, db = [None] * len(self.W), [None] * len(self.W)
        delta = dlogits.astype(np.float32, copy=False)
        for k in range(len(self.W) - 1, -1, -1):
            dW[k] = act[k].T @ delta + weight_decay * self.W[k]
            db[k] = delta.sum(axis=0)
            if k > 0:
                delta = (delta @ self.W[k].T) * (pre[k - 1] > 0)
        return dW, db

    def params(self):
        return self.W, self.b

    def state_dict(self) -> dict:
        return {
            "sizes": list(self.sizes),
            "W": [w.copy() for w in self.W],
            "b": [bv.copy() for bv in self.b],
        }

    def load_state_dict(self, sd: dict) -> None:
        self.sizes = tuple(sd["sizes"])
        self.W = [w.copy() for w in sd["W"]]
        self.b = [bv.copy() for bv in sd["b"]]


# ---------------------------------------------------------------- 损失

def hard_cross_entropy(probs: np.ndarray, y: np.ndarray):
    """真实标签 CE。probs 为 softmax 输出, 返回 (均值损失, logits 梯度)。"""
    n = probs.shape[0]
    p_true = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
    loss = float(-np.log(p_true).mean())
    d = probs.copy()
    d[np.arange(n), y] -= 1.0
    return loss, d / n


def soft_distill_loss(student_logits: np.ndarray, teacher_probs: np.ndarray,
                      temperature: float):
    """温度软化的 KL 蒸馏损失: T^2 * KL(teacher_T || student_T)。

    返回 (均值损失, 对未缩放 logits 的梯度)。乘 T^2 是标准做法, 保证
    温度变化时软损失与硬损失的相对量级稳定。
    """
    n = student_logits.shape[0]
    s_logT = log_softmax(student_logits / temperature)
    t_logT = np.log(np.clip(teacher_probs, 1e-12, 1.0)) / temperature
    t_T = np.exp(t_logT)
    t_T /= t_T.sum(axis=1, keepdims=True)
    loss = float((t_T * (np.log(np.clip(t_T, 1e-12, 1.0)) - s_logT)).sum(axis=1).mean())
    loss *= temperature * temperature
    dlogits = (np.exp(s_logT) - t_T) / n * temperature
    return loss, dlogits


def soft_distill_weighted(student_logits: np.ndarray, teacher_probs: np.ndarray,
                          temperature: float, weights: np.ndarray):
    """带逐样本权重的蒸馏损失(用于老师弱类降权, 需求 7)。

    weights: [n] 每个样本软标签部分的权重。损失为加权平均(1/n 归一)。
    """
    n = student_logits.shape[0]
    s_logT = log_softmax(student_logits / temperature)
    t_T = softmax(np.log(np.clip(teacher_probs, 1e-12, 1.0)) / temperature)
    row_kl = (t_T * (np.log(np.clip(t_T, 1e-12, 1.0)) - s_logT)).sum(axis=1)
    w = weights.astype(np.float32)
    loss = float((w * row_kl).mean()) * temperature * temperature
    dlogits = ((np.exp(s_logT) - t_T) * w[:, None]) / n * temperature
    return loss, dlogits


# ---------------------------------------------------------------- Adam

class Adam:
    def __init__(self, model: MLP, lr: float, betas=(0.9, 0.999), eps=1e-8):
        self.model = model
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        W, b = model.params()
        self.mW = [np.zeros_like(w) for w in W]
        self.vW = [np.zeros_like(w) for w in W]
        self.mb = [np.zeros_like(x) for x in b]
        self.vb = [np.zeros_like(x) for x in b]

    def step(self, dW, db) -> None:
        self.t += 1
        W, b = self.model.params()
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for k in range(len(W)):
            self.mW[k] = self.b1 * self.mW[k] + (1 - self.b1) * dW[k]
            self.vW[k] = self.b2 * self.vW[k] + (1 - self.b2) * dW[k] ** 2
            self.mb[k] = self.b1 * self.mb[k] + (1 - self.b1) * db[k]
            self.vb[k] = self.b2 * self.vb[k] + (1 - self.b2) * db[k] ** 2
            mh = self.mW[k] / bc1
            vh = self.vW[k] / bc2
            W[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)
            b[k] -= self.lr * (self.mb[k] / bc1) / (np.sqrt(self.vb[k] / bc2) + self.eps)
