"""8 万条核销流水的四核回放与活动余量看板。

回放路径与 30 单业务路径共用同一个三分类模型和同一道业务闸门
（``redemption.evaluate_line``），因此压力结果与签领流程口径一致。
多进程只做无状态的行推理/闸门，按块聚合，主进程汇总出活动余量，
再与独立纸账逐批次严丝合缝比对，并序列化为可直接显示的看板载荷。
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .catalog import ActivityBatch, PaperLedger, RedemptionFlow
from .classification import ClassifierModel, classify_row, get_model
from .data import Row
from .redemption import evaluate_line

_CTX = mp.get_context("fork")

_FLOW_MODEL: Optional[ClassifierModel] = None
_BATCH_MAP: dict[str, ActivityBatch] = {}


def _init_flow_worker(model: ClassifierModel, batches: Sequence[ActivityBatch]) -> None:
    global _FLOW_MODEL, _BATCH_MAP
    _FLOW_MODEL = model
    _BATCH_MAP = {b.batch_id: b for b in batches}


# 元组字段顺序与 RedemptionFlow 一致（冻结 dataclass 直接 pickle 也可以，
# 但紧凑元组跨进程传输更快）
def _flow_to_tuple(f: RedemptionFlow) -> tuple:
    return (
        f.flow_id, f.receipt_id, f.row_id, f.name, f.qty, f.price, f.category,
        f.is_gift, f.voided, f.waiver, f.sku, f.batch_id,
    )


def _process_flow_chunk(tuples: list[tuple]) -> dict:
    model = _FLOW_MODEL or get_model()
    issued: dict[str, int] = {}
    rejected: dict[str, int] = {}
    accepted_lines = 0
    digest = hashlib.sha256()

    for t in tuples:
        (_flow_id, receipt_id, row_id, name, qty, price, category,
         is_gift, voided, waiver, sku, batch_id) = t
        row = Row(
            row_id=row_id, name=name, qty=float(qty), price=price,
            category=category, is_gift=is_gift, receipt_id=receipt_id,
            voided=voided, waiver=waiver, sku=sku,
        )
        row_cls = classify_row(row, model)
        digest.update(
            f"{row_id}:{row_cls.scores['gift_zero']:.12f},"
            f"{row_cls.scores['void']:.12f},{row_cls.scores['unknown']:.12f};".encode()
        )
        ok, reason, batch, deduct_qty = evaluate_line(row, row_cls, batch_id, _BATCH_MAP)
        if ok and batch is not None:
            issued[batch.batch_id] = issued.get(batch.batch_id, 0) + deduct_qty
            accepted_lines += 1
        else:
            rejected[reason or "unknown"] = rejected.get(reason or "unknown", 0) + 1

    return {
        "issued": issued,
        "rejected": rejected,
        "accepted_lines": accepted_lines,
        "checksum": digest.hexdigest(),
        "n": len(tuples),
    }


@dataclass
class ReplayReport:
    total: int
    workers: int
    chunks: int
    elapsed: float
    issued_by_batch: dict[str, int] = field(default_factory=dict)
    accepted_lines: int = 0
    rejected_by_reason: dict[str, int] = field(default_factory=dict)
    checksums: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "workers": self.workers,
            "chunks": self.chunks,
            "elapsed_seconds": self.elapsed,
            "issued_by_batch": self.issued_by_batch,
            "accepted_lines": self.accepted_lines,
            "rejected_by_reason": self.rejected_by_reason,
            "checksums": self.checksums,
        }


def replay_flows(
    flows: Sequence[RedemptionFlow],
    batches: Sequence[ActivityBatch],
    *,
    workers: int = 4,
    model: Optional[ClassifierModel] = None,
    chunk_count: Optional[int] = None,
) -> ReplayReport:
    """四核（或指定进程数）回放全部流水，返回按批次聚合的核销量。"""
    flows = list(flows)
    model = model or get_model()
    n = len(flows)
    if chunk_count is None:
        chunk_count = max(workers * 4, 8)
    chunk_size = max(1, (n + chunk_count - 1) // chunk_count)
    chunks = [
        [_flow_to_tuple(f) for f in flows[i:i + chunk_size]]
        for i in range(0, n, chunk_size)
    ]

    t0 = time.perf_counter()
    with _CTX.Pool(processes=max(1, workers), initializer=_init_flow_worker,
                   initargs=(model, tuple(batches))) as pool:
        chunk_results = pool.map(_process_flow_chunk, chunks)
    elapsed = time.perf_counter() - t0

    issued: dict[str, int] = {}
    rejected: dict[str, int] = {}
    accepted = 0
    checksums: list[str] = []
    total_seen = 0
    for res in chunk_results:
        total_seen += res["n"]
        accepted += res["accepted_lines"]
        checksums.append(res["checksum"])
        for bid, q in res["issued"].items():
            issued[bid] = issued.get(bid, 0) + q
        for reason, cnt in res["rejected"].items():
            rejected[reason] = rejected.get(reason, 0) + cnt

    return ReplayReport(
        total=total_seen, workers=workers, chunks=len(chunks), elapsed=elapsed,
        issued_by_batch=issued, accepted_lines=accepted,
        rejected_by_reason=rejected, checksums=checksums,
    )


def build_dashboard(
    batches: Sequence[ActivityBatch],
    report: ReplayReport,
    paper: Optional[PaperLedger] = None,
) -> dict:
    """活动余量看板载荷：余量 = 配额 - 已核销（回放无退回），并对纸账。"""
    rows = []
    all_match = True
    for b in batches:
        issued = report.issued_by_batch.get(b.batch_id, 0)
        remaining = b.quota - issued
        row = {
            "batch_id": b.batch_id,
            "activity": b.activity,
            "sku": b.sku,
            "product": b.product,
            "quota": b.quota,
            "issued": issued,
            "remaining": remaining,
        }
        if paper is not None:
            paper_issued = paper.issued.get(b.batch_id, 0)
            paper_remaining = paper.remaining(b.batch_id)
            match = issued == paper_issued and remaining == paper_remaining
            all_match = all_match and match
            row.update({
                "paper_issued": paper_issued,
                "paper_remaining": paper_remaining,
                "paper_match": match,
            })
        rows.append(row)

    rejected_total = sum(report.rejected_by_reason.values())
    return {
        "ok": all_match,
        "all_paper_match": all_match,
        "total_flows": report.total,
        "accepted_lines": report.accepted_lines,
        "rejected_total": rejected_total,
        "rejected_by_reason": report.rejected_by_reason,
        "workers": report.workers,
        "replay_elapsed_seconds": report.elapsed,
        "batches": rows,
        "checksums": report.checksums,
    }


def replay_and_display(
    flows: Sequence[RedemptionFlow],
    batches: Sequence[ActivityBatch],
    paper: PaperLedger,
    *,
    workers: int = 4,
    model: Optional[ClassifierModel] = None,
) -> tuple[dict, ReplayReport]:
    """回放 -> 对账 -> 序列化看板，返回 (可直接显示的 JSON 载荷, 报告)。

    计时覆盖整条“算出余量并显示到位”的路径（含进程池创建与 JSON 序列化）。
    """
    t0 = time.perf_counter()
    report = replay_flows(flows, batches, workers=workers, model=model)
    board = build_dashboard(batches, report, paper)
    board["display_elapsed_seconds"] = time.perf_counter() - t0
    board["payload_bytes"] = len(json.dumps(board, ensure_ascii=False).encode("utf-8"))
    return board, report


def render_dashboard_html(board: dict) -> str:
    """把看板渲染成静态 HTML 表格（CLI/无 JS 场景也能直接显示）。"""
    trs = []
    for r in board["batches"]:
        mark = "✓" if r.get("paper_match", True) else "✗"
        trs.append(
            "<tr>"
            f"<td>{r['batch_id']}</td><td>{r['activity']}</td><td>{r['sku']}</td>"
            f"<td>{r['quota']}</td><td>{r['issued']}</td><td><b>{r['remaining']}</b></td>"
            f"<td>{r.get('paper_issued', '-')}</td><td>{r.get('paper_remaining', '-')}</td>"
            f"<td>{mark}</td></tr>"
        )
    return (
        "<table border='1' cellspacing='0' cellpadding='6'>"
        "<tr><th>批次</th><th>活动</th><th>SKU</th><th>配额</th><th>已核销</th>"
        "<th>活动余量</th><th>纸账已核</th><th>纸账余量</th><th>对账</th></tr>"
        + "".join(trs) + "</table>"
    )
