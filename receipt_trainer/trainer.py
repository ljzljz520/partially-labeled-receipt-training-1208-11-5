"""半监督训练器：有标签行锁定 + EMA teacher 一致性正则。

抗干扰设计要点：teacher 在首个更新步之前与 student 完全相同，
未标注行的一致性损失 diff = student(x) - teacher(x) 在第一步严格为 0，
梯度贡献是精确的 0.0，因此混入多少未标注数据都不会改变第一步结果，
实印 0 元行的得分与纯集中训练逐位相同。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .data import DIM, Row, RowStatus, build_features
from .model import initial_weights, linear_score


class Mode(str, Enum):
    SINGLE = "single"  # 单席：一个模型吃全部票据流
    DUAL = "dual"      # 双席：两个模型各占一席，分别吃一张样票


@dataclass
class FeatureRow:
    row: Row
    features: list[float]

    @property
    def target(self) -> Optional[float]:
        return self.row.price

    @property
    def locked(self) -> bool:
        # 有标签行锁死：标签固定，不参与一致性路径
        return self.row.status is RowStatus.LABELED


class Seat:
    """一个训练席位 = 一套 student/teacher 参数 + 数据索引。"""

    def __init__(self, seat_id: str, rows: list[Row], lr: float, lambda_u: float, ema: float):
        self.seat_id = seat_id
        self.lr = lr
        self.lambda_u = lambda_u
        self.ema = ema
        self.weights = initial_weights()
        self.teacher = list(self.weights)
        self._rows: list[FeatureRow] = []
        self._index: dict[str, FeatureRow] = {}
        self.add_rows(rows)
        self.last_loss: dict[str, float] = {}

    def add_rows(self, rows: list[Row]) -> None:
        for row in rows:
            if row.row_id in self._index:
                continue
            fr = FeatureRow(row, build_features(row))
            self._rows.append(fr)
            self._index[row.row_id] = fr

    def all_rows(self) -> list[Row]:
        return [fr.row for fr in self._rows]

    def annotate(self, row_id: str, price: Optional[float]) -> bool:
        fr = self._index.get(row_id)
        if fr is None:
            return False
        fr.row.price = None if price is None else float(price)
        return True

    def score(self, row_id: str) -> float:
        fr = self._index[row_id]
        return linear_score(self.weights, fr.features)

    def snapshot(self) -> dict:
        return {
            "seat_id": self.seat_id,
            "rows": [
                {
                    **fr.row.to_dict(),
                    "score": linear_score(self.weights, fr.features),
                    "locked": fr.locked,
                }
                for fr in self._rows
            ],
            "last_loss": self.last_loss,
        }

    def train_step(
        self,
        labeled_batch: list[FeatureRow],
        unlabeled_batch: list[FeatureRow],
    ) -> dict[str, float]:
        grad = [0.0] * DIM
        sup_loss = 0.0
        if labeled_batch:
            for fr in labeled_batch:
                pred = linear_score(self.weights, fr.features)
                err = pred - fr.target  # type: ignore[operator]
                sup_loss += err * err
                for j, x in enumerate(fr.features):
                    grad[j] += err * x
            n = len(labeled_batch)
            sup_loss = 0.5 * sup_loss / n
            grad = [g / n for g in grad]

        cons_loss = 0.0
        if unlabeled_batch:
            cons_grad = [0.0] * DIM
            for fr in unlabeled_batch:
                # 首步 teacher == student，diff 精确为 0，梯度贡献为 0
                diff = linear_score(self.weights, fr.features) - linear_score(
                    self.teacher, fr.features
                )
                cons_loss += diff * diff
                for j, x in enumerate(fr.features):
                    cons_grad[j] += diff * x
            m = len(unlabeled_batch)
            cons_loss = 0.5 * cons_loss / m
            for j in range(DIM):
                grad[j] += self.lambda_u * (cons_grad[j] / m)

        for j in range(DIM):
            self.weights[j] -= self.lr * grad[j]

        for j in range(DIM):
            self.teacher[j] = self.ema * self.teacher[j] + (1.0 - self.ema) * self.weights[j]

        self.last_loss = {
            "labeled_loss": sup_loss,
            "consistency_loss": cons_loss,
            "n_labeled": float(len(labeled_batch)),
            "n_unlabeled": float(len(unlabeled_batch)),
        }
        return self.last_loss


def _cyclic_slice(pool: list, batch_index: int, size: int) -> list:
    if not pool or size <= 0:
        return []
    start = (batch_index * size) % len(pool)
    return [pool[(start + k) % len(pool)] for k in range(size)]


class Trainer:
    def __init__(
        self,
        mode: Mode = Mode.SINGLE,
        receipts: Optional[list] = None,
        unlabeled_pool: Optional[list[Row]] = None,
        batch_size: int = 32,
        lr: float = 0.02,
        lambda_u: float = 1.0,
        ema: float = 0.99,
    ):
        self.batch_size = batch_size
        self.lr = lr
        self.lambda_u = lambda_u
        self.ema = ema
        self.receipts = receipts or []
        self._pool_cache: list[FeatureRow] = [
            FeatureRow(r, build_features(r)) for r in (unlabeled_pool or [])
        ]
        self.seats: list[Seat] = []
        self.set_mode(mode)

    @property
    def unlabeled_pool(self) -> list[Row]:
        return [fr.row for fr in self._pool_cache]

    def set_mode(self, mode: Mode) -> None:
        """一键切换单席/双席，按当前票据重新建席并重置参数。"""
        self.mode = Mode(mode)
        if self.mode is Mode.DUAL:
            groups = [[r] for r in self.receipts[:2]]
            while len(groups) < 2:
                groups.append([])
        else:
            groups = [[r for r in self.receipts]]
        self.seats = []
        for i, group in enumerate(groups):
            rows = [row for receipt in group for row in receipt.rows]
            self.seats.append(Seat(f"seat-{i + 1}", rows, self.lr, self.lambda_u, self.ema))

    def add_unlabeled(self, rows: list[Row]) -> None:
        for r in rows:
            self._pool_cache.append(FeatureRow(r, build_features(r)))

    def annotate(self, row_id: str, price: Optional[float]) -> bool:
        ok = False
        for seat in self.seats:
            ok = seat.annotate(row_id, price) or ok
        return ok

    def _seat_batches(self, seat: Seat, batch_index: int):
        labeled = [fr for fr in seat._rows if fr.locked]
        unlabeled = [fr for fr in seat._rows if not fr.locked]
        half = max(self.batch_size // 2, 1)
        lab_batch = _cyclic_slice(labeled, batch_index, half)
        unlab_batch = _cyclic_slice(unlabeled, batch_index, half)
        # 外部未标注池（如抗干扰测试混入的 60 行）追加进半监督路径
        unlab_batch += _cyclic_slice(self._pool_cache, batch_index, half)
        return lab_batch, unlab_batch

    def run(self, num_batches: int) -> dict:
        losses: list[dict] = []
        for b in range(num_batches):
            for seat in self.seats:
                lab, unlab = self._seat_batches(seat, b)
                losses.append(seat.train_step(lab, unlab))
        return {
            "batches": num_batches,
            "mode": self.mode.value,
            "mean_labeled_loss": sum(d["labeled_loss"] for d in losses) / len(losses),
            "mean_consistency_loss": sum(d["consistency_loss"] for d in losses) / len(losses),
        }

    def state(self) -> dict:
        return {
            "mode": self.mode.value,
            "batch_size": self.batch_size,
            "seats": [seat.snapshot() for seat in self.seats],
            "pool_size": len(self._pool_cache),
        }
