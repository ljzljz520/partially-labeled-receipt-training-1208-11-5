"""线性打分模型与确定性参数初始化（纯 Python 运算）。"""

from __future__ import annotations

from .data import DIM

_INIT_SEED = 0x5EED1211


def initial_weights(seed: int = _INIT_SEED) -> list[float]:
    """LCG 确定性初始化，保证集中训练与半监督训练起点逐位相同。"""
    state = seed & 0xFFFFFFFF
    w = [0.0] * DIM
    for i in range(DIM):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        # 映射到 (-0.05, 0.05) 的小随机数，避免初始得分过大
        w[i] = ((state / 0x7FFFFFFF) - 0.5) * 0.1
    return w


def linear_score(weights: list[float], features: list[float]) -> float:
    s = 0.0
    for w, x in zip(weights, features):
        s += w * x
    return s
