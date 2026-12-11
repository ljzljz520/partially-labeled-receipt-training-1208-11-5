"""小票部分行标价训练工具（纯标准库实现）。"""

from .data import Row, Receipt, RowStatus, SAMPLE_RECEIPTS, hash_bucket, build_features
from .model import DIM, initial_weights, linear_score
from .trainer import Seat, Trainer, Mode

__all__ = [
    "Row",
    "Receipt",
    "RowStatus",
    "SAMPLE_RECEIPTS",
    "hash_bucket",
    "build_features",
    "DIM",
    "initial_weights",
    "linear_score",
    "Seat",
    "Trainer",
    "Mode",
]
