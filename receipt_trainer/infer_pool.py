"""多进程推理边界：两进程队列批跑 + 队尾票对调 + 单票参考值比对。

设计约束（对应验收）：
* 每行三类得分是行内纯函数，模型权重经 initializer 显式下发，
  不依赖进程编号、队列位置或同批其它行；
* 两个进程各吃一条有序票队列，取各自队尾票对调后重跑；
* 与主进程里“单票独立跑”的参考值逐行逐类比较，最大偏差 <= 0.0002。

统一使用 fork 上下文：Linux 下与父进程同一份已导入代码，启动快、
worker 函数与参数均可直接 pickle。
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .classification import (
    CLASSES,
    SCORE_TOLERANCE,
    ClassifierModel,
    ReceiptClassification,
    classify_receipt,
    get_model,
)
from .data import Receipt

_CTX = mp.get_context("fork")

_WORKER_MODEL: Optional[ClassifierModel] = None


def _init_worker(model: ClassifierModel) -> None:
    global _WORKER_MODEL
    _WORKER_MODEL = model


def _worker_classify_receipts(receipts: list[Receipt]) -> list[ReceiptClassification]:
    model = _WORKER_MODEL or get_model()
    return [classify_receipt(receipt, model) for receipt in receipts]


def classify_two_queues(
    queue_a: Sequence[Receipt],
    queue_b: Sequence[Receipt],
    model: Optional[ClassifierModel] = None,
) -> list[ReceiptClassification]:
    """两个进程分别处理两条队列（Pool=2，两个异步任务各占一个 worker）。"""
    model = model or get_model()
    with _CTX.Pool(processes=2, initializer=_init_worker, initargs=(model,)) as pool:
        future_a = pool.apply_async(_worker_classify_receipts, (list(queue_a),))
        future_b = pool.apply_async(_worker_classify_receipts, (list(queue_b),))
        result_a = future_a.get()
        result_b = future_b.get()
    return result_a + result_b


def classify_receipts_parallel(
    receipts: Sequence[Receipt],
    workers: int = 4,
    model: Optional[ClassifierModel] = None,
    chunk_size: Optional[int] = None,
) -> list[ReceiptClassification]:
    """通用多进程批推理：按块切票，imap 回收，顺序与输入一致。"""
    receipts = list(receipts)
    if not receipts:
        return []
    model = model or get_model()
    if chunk_size is None:
        chunk_size = max(1, (len(receipts) + workers * 4 - 1) // (workers * 4))
    chunks = [receipts[i:i + chunk_size] for i in range(0, len(receipts), chunk_size)]
    with _CTX.Pool(processes=max(1, workers), initializer=_init_worker,
                   initargs=(model,)) as pool:
        results: list[list[ReceiptClassification]] = []
        for chunk_result in pool.imap(_worker_classify_receipts, chunks):
            results.append(chunk_result)
    return [rc for chunk in results for rc in chunk]


def _max_score_diff(
    actual: Sequence[ReceiptClassification],
    reference: Sequence[ReceiptClassification],
) -> tuple[float, list[dict]]:
    """逐行逐类比较两组分类结果，返回最大绝对差与最差明细。"""
    ref_by_receipt = {rc.receipt_id: rc for rc in reference}
    worst: list[dict] = []
    max_diff = 0.0
    for rc in actual:
        ref = ref_by_receipt[rc.receipt_id]
        ref_by_row = {r.row_id: r for r in ref.rows}
        for row_cls in rc.rows:
            ref_row = ref_by_row[row_cls.row_id]
            for c in CLASSES:
                diff = abs(row_cls.scores[c] - ref_row.scores[c])
                if diff > max_diff:
                    max_diff = diff
                worst.append({
                    "receipt_id": rc.receipt_id,
                    "row_id": row_cls.row_id,
                    "class": c,
                    "actual": row_cls.scores[c],
                    "reference": ref_row.scores[c],
                    "diff": diff,
                })
    worst.sort(key=lambda item: item["diff"], reverse=True)
    return max_diff, worst


@dataclass
class BoundaryReport:
    n_receipts: int
    n_rows: int
    queue_split: int
    tail_a: str
    tail_b: str
    swapped_a: str
    swapped_b: str
    max_diff_normal: float
    max_diff_swapped: float
    max_diff_position: float
    worst_diffs: list[dict] = field(default_factory=list)
    threshold: float = SCORE_TOLERANCE
    reference_classifications: list[ReceiptClassification] = field(default_factory=list)
    normal_classifications: list[ReceiptClassification] = field(default_factory=list)
    swapped_classifications: list[ReceiptClassification] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.max_diff_swapped <= self.threshold
            and self.max_diff_normal <= self.threshold
            and self.max_diff_position <= self.threshold
        )

    def summary(self) -> dict:
        return {
            "n_receipts": self.n_receipts,
            "n_rows": self.n_rows,
            "tail_a": self.tail_a,
            "tail_b": self.tail_b,
            "swapped": [self.swapped_a, self.swapped_b],
            "max_diff_normal": self.max_diff_normal,
            "max_diff_swapped": self.max_diff_swapped,
            "max_diff_position": self.max_diff_position,
            "threshold": self.threshold,
            "passed": self.passed,
            "worst": self.worst_diffs[:5],
        }


def verify_tail_swap(
    receipts: Sequence[Receipt],
    threshold: float = SCORE_TOLERANCE,
    model: Optional[ClassifierModel] = None,
) -> BoundaryReport:
    """完整边界核验：正常双队列 -> 队尾对调重跑 -> 单票独立参考值比对。"""
    receipts = list(receipts)
    if len(receipts) < 2:
        raise ValueError("队尾对调核验至少需要两张票")
    model = model or get_model()

    split = len(receipts) // 2
    queue_a = receipts[:split]
    queue_b = receipts[split:]
    if not queue_a or not queue_b:
        raise ValueError("两张进程队列都必须非空")
    tail_a = queue_a[-1]
    tail_b = queue_b[-1]

    # 单票独立参考值：主进程逐票独立推理，不经过任何进程池
    reference = [classify_receipt(r, model) for r in receipts]
    n_rows = sum(len(r.rows) for r in receipts)

    normal = classify_two_queues(queue_a, queue_b, model=model)
    max_normal, worst_normal = _max_score_diff(normal, reference)

    # 把两个进程排在队尾的票对调位置，重新跑批
    swapped_queue_a = queue_a[:-1] + [tail_b]
    swapped_queue_b = queue_b[:-1] + [tail_a]
    swapped = classify_two_queues(swapped_queue_a, swapped_queue_b, model=model)
    max_swapped, worst_swapped = _max_score_diff(swapped, reference)

    # 对调前后同一票（按 receipt_id 归位）的得分也必须一致：位置不影响推理
    normal_by_id = {rc.receipt_id: rc for rc in normal}
    swapped_by_id = {rc.receipt_id: rc for rc in swapped}
    position_diffs: list[float] = []
    for rid, rc in normal_by_id.items():
        other = swapped_by_id[rid]
        a_rows = {r.row_id: r for r in rc.rows}
        b_rows = {r.row_id: r for r in other.rows}
        for row_id, a_row in a_rows.items():
            b_row = b_rows[row_id]
            for c in CLASSES:
                position_diffs.append(abs(a_row.scores[c] - b_row.scores[c]))
    max_position = max(position_diffs or [0.0])

    worst = sorted(worst_swapped + worst_normal, key=lambda d: d["diff"], reverse=True)

    return BoundaryReport(
        n_receipts=len(receipts),
        n_rows=n_rows,
        queue_split=split,
        tail_a=tail_a.receipt_id,
        tail_b=tail_b.receipt_id,
        swapped_a=f"{tail_b.receipt_id} -> 进程A队尾",
        swapped_b=f"{tail_a.receipt_id} -> 进程B队尾",
        max_diff_normal=max_normal,
        max_diff_swapped=max_swapped,
        max_diff_position=max_position,
        worst_diffs=worst,
        threshold=threshold,
        reference_classifications=reference,
        normal_classifications=normal,
        swapped_classifications=swapped,
    )
