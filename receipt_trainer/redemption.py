"""门店柜员按小票核销赠品的业务流程。

闭环：
  模型三分类 -> 仅 gift_zero 且通过业务闸门的行允许动库存
  -> 柜员给出拣货（实物 SKU + 活动批次 + 数量）
  -> 生成签领单号（内嵌当次分类结果指纹与每行三类得分）
  -> 原子扣减批次配额、追加不可变台账
  -> 后续赠品退回凭原签领单号/票号/行号查回原单并回补配额
  -> 对账：签领单/台账/分类结果/纸账四方勾稽核回。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from .catalog import (
    ACTIVITY_BATCHES,
    BATCH_BY_ID,
    BIZ_DATE,
    RETURN_DATE,
    ActivityBatch,
    PaperLedger,
    ScenarioBundle,
    match_batch,
)
from .classification import (
    CLASSES,
    GIFT_CONFIDENCE_THRESHOLD,
    GIFT_ZERO,
    UNKNOWN,
    VOID,
    ClassifierModel,
    ReceiptClassification,
    RowClassification,
    classify_receipt,
)
from .data import Receipt, Row

# 闸门拦截原因（也是 8 万流水回放的拒绝分类）
BLOCK_VOID = "void"
BLOCK_MANUAL_FREE = "manual_free"
BLOCK_NOT_GIFT_CLASS = "not_gift_class"
BLOCK_LOW_CONFIDENCE = "low_confidence"
BLOCK_NOT_ZERO_PRICE = "not_zero_price"
BLOCK_NO_BATCH = "no_batch_match"
BLOCK_BATCH_KEYWORD = "batch_keyword_mismatch"
BLOCK_SKU_MISMATCH = "sku_mismatch"
BLOCK_BAD_QTY = "bad_qty"
BLOCK_DUPLICATE = "duplicate"
BLOCK_QUOTA = "quota_exceeded"
BLOCK_PICK_NOT_FOUND = "pick_row_not_found"

MANUAL_FREE_MARKERS = ("人工免单", "授权免单", "经理授权", "主管授权", "招待免", "免单")
VOID_MARKERS = ("作废", "VOID", "Void", "void")


class RedemptionError(Exception):
    """业务校验失败；携带全部原因，调用方可展示给柜员。"""

    def __init__(self, message: str, reasons: Optional[list[dict]] = None):
        super().__init__(message)
        self.reasons = reasons or []


@dataclass
class TellerPick:
    """柜员在零价行里挑出的实物与对上的活动批次。"""

    row_id: str
    batch_id: str
    sku: Optional[str] = None
    qty: Optional[int] = None  # None 时取票面数量（赠品按件，必须为整数）
    teller: str = "柜员-王芳"


@dataclass
class SignOffLine:
    row_id: str
    name: str
    sku: str
    batch_id: str
    qty: int
    label: str
    confidence: float
    scores: dict[str, float]


@dataclass
class SignOffOrder:
    order_no: str
    receipt_id: str
    title: str
    biz_date: str
    teller: str
    lines: list[SignOffLine]
    classification_digest: str
    seq: int
    status: str = "signed"

    def line_for_row(self, row_id: str) -> Optional[SignOffLine]:
        return next((ln for ln in self.lines if ln.row_id == row_id), None)

    @property
    def total_qty(self) -> int:
        return sum(ln.qty for ln in self.lines)

    def to_dict(self) -> dict:
        return {
            "order_no": self.order_no,
            "receipt_id": self.receipt_id,
            "title": self.title,
            "biz_date": self.biz_date,
            "teller": self.teller,
            "status": self.status,
            "seq": self.seq,
            "classification_digest": self.classification_digest,
            "total_qty": self.total_qty,
            "lines": [
                {
                    "row_id": ln.row_id,
                    "name": ln.name,
                    "sku": ln.sku,
                    "batch_id": ln.batch_id,
                    "qty": ln.qty,
                    "label": ln.label,
                    "confidence": ln.confidence,
                    "scores": ln.scores,
                }
                for ln in self.lines
            ],
        }


@dataclass
class GiftReturn:
    return_no: str
    original_order_no: str
    receipt_id: str
    row_id: str
    line_seq: int
    batch_id: str
    sku: str
    qty: int
    returned_cumulative: int
    reason: str
    operator: str
    return_date: str

    def to_dict(self) -> dict:
        return {
            "return_no": self.return_no,
            "original_order_no": self.original_order_no,
            "receipt_id": self.receipt_id,
            "row_id": self.row_id,
            "line_seq": self.line_seq,
            "batch_id": self.batch_id,
            "sku": self.sku,
            "qty": self.qty,
            "returned_cumulative": self.returned_cumulative,
            "reason": self.reason,
            "operator": self.operator,
            "return_date": self.return_date,
        }


@dataclass
class LedgerEntry:
    seq: int
    kind: str  # signoff / return
    doc_no: str
    batch_id: str
    sku: str
    receipt_id: str
    row_id: str
    qty: int
    delta: int  # 对批次已核销口径的影响：签领 +qty，退回 -qty
    note: str


@dataclass
class CheckItem:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class ReconcileReport:
    ok: bool
    checks: list[CheckItem] = field(default_factory=list)
    mismatches: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in self.checks],
            "mismatches": self.mismatches,
        }


def evaluate_line(
    row: Row,
    row_cls: RowClassification,
    pick_batch_id: Optional[str],
    batches: dict[str, ActivityBatch],
    *,
    confidence_threshold: float = GIFT_CONFIDENCE_THRESHOLD,
) -> tuple[bool, Optional[str], Optional[ActivityBatch], int]:
    """纯业务闸门：返回 (是否允许核销, 拦截原因, 对上的批次, 扣减件数)。

    分类模型给出三类得分，但动库存的最终决定权在这道确定性闸门：
    作废/人工免单即使模型得分异常也一律硬拦。
    """
    name = row.name or ""
    if row.voided or row_cls.label == VOID or any(m in name for m in VOID_MARKERS):
        return False, BLOCK_VOID, None, 0
    if row.waiver or any(m in name for m in MANUAL_FREE_MARKERS):
        return False, BLOCK_MANUAL_FREE, None, 0
    if row_cls.label != GIFT_ZERO:
        return False, BLOCK_NOT_GIFT_CLASS, None, 0
    if row_cls.confidence < confidence_threshold:
        return False, BLOCK_LOW_CONFIDENCE, None, 0
    if row.price != 0.0:
        return False, BLOCK_NOT_ZERO_PRICE, None, 0

    batch = batches.get(pick_batch_id) if pick_batch_id else match_batch(row, tuple(batches.values()))
    if batch is None:
        return False, BLOCK_NO_BATCH, None, 0
    if not any(k in name for k in batch.keywords):
        return False, BLOCK_BATCH_KEYWORD, batch, 0
    if row.sku and row.sku != batch.sku:
        return False, BLOCK_SKU_MISMATCH, batch, 0
    if not isinstance(row.qty, (int, float)) or float(row.qty) != int(row.qty) or int(row.qty) <= 0:
        return False, BLOCK_BAD_QTY, batch, 0
    return True, None, batch, int(row.qty)


class RedemptionService:
    """签领/退回/台账/对账的有状态服务（单线程使用；多进程只做无状态推理与回放）。"""

    def __init__(
        self,
        batches: Sequence[ActivityBatch] = ACTIVITY_BATCHES,
        paper: Optional[PaperLedger] = None,
        model: Optional[ClassifierModel] = None,
    ):
        self.batches: dict[str, ActivityBatch] = {b.batch_id: b for b in batches}
        self.paper = paper
        self.model = model
        self.orders: dict[str, SignOffOrder] = {}
        self.orders_by_receipt: dict[str, list[str]] = {}
        self.returns: dict[str, GiftReturn] = {}
        self.returns_by_order: dict[str, list[str]] = {}
        self.entries: list[LedgerEntry] = []
        self.classifications: dict[str, ReceiptClassification] = {}
        self.issued: dict[str, int] = {bid: 0 for bid in self.batches}
        self.returned: dict[str, int] = {bid: 0 for bid in self.batches}
        self._order_seq = 0
        self._return_seq = 0
        self._entry_seq = 0
        self._returned_by_line: dict[tuple[str, str], int] = {}
        self._used_rows: set[tuple[str, str]] = set()

    # ----- 分类归档 -------------------------------------------------------

    def classify(self, receipt: Receipt) -> ReceiptClassification:
        rc = classify_receipt(receipt, self.model)
        self.classifications[receipt.receipt_id] = rc
        return rc

    def archive(self, classification: ReceiptClassification) -> None:
        self.classifications[classification.receipt_id] = classification

    # ----- 签领 -----------------------------------------------------------

    def auto_picks(self, receipt: Receipt, classification: ReceiptClassification,
                   teller: str = "柜员-王芳") -> list[TellerPick]:
        """模拟柜员动作：在零价赠品行里挑实物并按品名/SKU 对上活动批次。"""
        picks: list[TellerPick] = []
        for row in receipt.rows:
            rc = classification.by_row(row.row_id)
            if rc is None or rc.label != GIFT_ZERO or row.price != 0.0:
                continue
            batch = match_batch(row, tuple(self.batches.values()))
            if batch is None:
                continue
            picks.append(TellerPick(
                row_id=row.row_id, batch_id=batch.batch_id, sku=batch.sku,
                qty=int(row.qty) if float(row.qty).is_integer() else None,
                teller=teller,
            ))
        return picks

    def redeem(
        self,
        receipt: Receipt,
        classification: ReceiptClassification,
        picks: Sequence[TellerPick],
        *,
        teller: Optional[str] = None,
        biz_date: Optional[str] = None,
    ) -> SignOffOrder:
        if classification.receipt_id != receipt.receipt_id:
            raise RedemptionError(
                "分类结果与小票不是同一张票",
                [{"field": "receipt_id", "classification": classification.receipt_id,
                  "receipt": receipt.receipt_id}],
            )
        self.archive(classification)
        if not picks:
            raise RedemptionError("没有任何拣货行，不能生成签领单")

        row_by_id = {r.row_id: r for r in receipt.rows}
        cls_by_id = {r.row_id: r for r in classification.rows}
        reasons: list[dict] = []
        planned: list[tuple[TellerPick, Row, RowClassification, ActivityBatch, int]] = []
        plan_by_batch: dict[str, int] = {}
        seen_rows: set[str] = set()

        for pick in picks:
            row = row_by_id.get(pick.row_id)
            rc = cls_by_id.get(pick.row_id)
            if row is None or rc is None:
                reasons.append({"row_id": pick.row_id, "reason": BLOCK_PICK_NOT_FOUND})
                continue
            if pick.row_id in seen_rows:
                reasons.append({"row_id": pick.row_id, "reason": "duplicate_pick_in_order"})
                continue
            seen_rows.add(pick.row_id)
            if (receipt.receipt_id, pick.row_id) in self._used_rows:
                reasons.append({"row_id": pick.row_id, "reason": BLOCK_DUPLICATE,
                                "detail": "该行已签领，禁止重复占用配额"})
                continue

            ok, reason, batch, gate_qty = evaluate_line(row, rc, pick.batch_id, self.batches)
            if not ok:
                reasons.append({"row_id": pick.row_id, "reason": reason})
                continue
            assert batch is not None
            qty = pick.qty if pick.qty is not None else gate_qty
            if not isinstance(qty, int) or qty <= 0:
                reasons.append({"row_id": pick.row_id, "reason": BLOCK_BAD_QTY, "qty": qty})
                continue
            if float(row.qty) != int(row.qty) or qty > int(row.qty):
                reasons.append({"row_id": pick.row_id, "reason": BLOCK_BAD_QTY,
                                "pick_qty": qty, "receipt_qty": row.qty})
                continue
            if pick.sku and pick.sku != batch.sku:
                reasons.append({"row_id": pick.row_id, "reason": BLOCK_SKU_MISMATCH,
                               "pick_sku": pick.sku, "batch_sku": batch.sku})
                continue

            plan_by_batch[batch.batch_id] = plan_by_batch.get(batch.batch_id, 0) + qty
            planned.append((pick, row, rc, batch, qty))

        # 配额总量校验（整单一起算，任一不足则整单不落地）
        for bid, add_qty in plan_by_batch.items():
            batch = self.batches[bid]
            available = batch.quota - self.issued[bid] + self.returned[bid]
            if add_qty > available:
                reasons.append({
                    "row_id": None, "reason": BLOCK_QUOTA, "batch_id": bid,
                    "requested": add_qty, "available": available, "quota": batch.quota,
                })

        if reasons:
            raise RedemptionError("签领校验未通过，库存未做任何扣减", reasons)

        # 全部校验通过 -> 生成单号并落地
        self._order_seq += 1
        date_compact = (biz_date or receipt.biz_date or BIZ_DATE).replace("-", "")
        order_no = f"SL-{date_compact}-{self._order_seq:06d}"
        order_teller = teller or (planned[0][0].teller if planned else "柜员")
        lines: list[SignOffLine] = []
        for pick, row, rc, batch, qty in planned:
            line = SignOffLine(
                row_id=row.row_id, name=row.name, sku=batch.sku,
                batch_id=batch.batch_id, qty=qty, label=rc.label,
                confidence=rc.confidence, scores=dict(rc.scores),
            )
            lines.append(line)
            self._used_rows.add((receipt.receipt_id, row.row_id))
            self.issued[batch.batch_id] += qty
            self._entry_seq += 1
            self.entries.append(LedgerEntry(
                seq=self._entry_seq, kind="signoff", doc_no=order_no,
                batch_id=batch.batch_id, sku=batch.sku,
                receipt_id=receipt.receipt_id, row_id=row.row_id,
                qty=qty, delta=qty, note="赠品签领扣减",
            ))

        order = SignOffOrder(
            order_no=order_no, receipt_id=receipt.receipt_id, title=receipt.title,
            biz_date=biz_date or receipt.biz_date or BIZ_DATE,
            teller=order_teller, lines=lines,
            classification_digest=classification.digest(), seq=self._order_seq,
        )
        self.orders[order_no] = order
        self.orders_by_receipt.setdefault(receipt.receipt_id, []).append(order_no)
        return order

    # ----- 退回与原单追溯 -------------------------------------------------

    def get_order(self, order_no: str) -> SignOffOrder:
        order = self.orders.get(order_no)
        if order is None:
            raise KeyError(f"查无签领单：{order_no}")
        return order

    def find_signoff(
        self,
        order_no: Optional[str] = None,
        receipt_id: Optional[str] = None,
        row_id: Optional[str] = None,
    ) -> Optional[SignOffOrder]:
        """按单号 / 票号 / 行号查当初那笔签领单据（退回时的追溯入口）。"""
        if order_no is not None:
            return self.orders.get(order_no)
        candidates: list[SignOffOrder] = []
        if receipt_id is not None:
            for no in self.orders_by_receipt.get(receipt_id, []):
                candidates.append(self.orders[no])
        else:
            candidates = list(self.orders.values())
        if row_id is not None:
            candidates = [o for o in candidates if o.line_for_row(row_id) is not None]
        return candidates[0] if candidates else None

    def trace(self, **kwargs) -> dict:
        order = self.find_signoff(**kwargs)
        if order is None:
            return {"found": False, "query": kwargs}
        return {
            "found": True,
            "order": order.to_dict(),
            "returns": [self.returns[no].to_dict()
                        for no in self.returns_by_order.get(order.order_no, [])],
        }

    def register_return(
        self,
        order_no: str,
        row_id: str,
        qty: int,
        reason: str = "赠品退回",
        *,
        operator: str = "柜员-李娜",
        return_date: str = RETURN_DATE,
    ) -> GiftReturn:
        order = self.get_order(order_no)
        line = order.line_for_row(row_id)
        if line is None:
            raise RedemptionError(
                f"签领单 {order_no} 上没有行 {row_id}",
                [{"row_id": row_id, "reason": "return_row_not_on_order"}],
            )
        if not isinstance(qty, int) or qty <= 0:
            raise RedemptionError("退回数量必须是正整数",
                                  [{"row_id": row_id, "reason": BLOCK_BAD_QTY, "qty": qty}])
        already = self._returned_by_line.get((order_no, row_id), 0)
        if already + qty > line.qty:
            raise RedemptionError(
                f"退回数量超过原签领数量：原签 {line.qty}，已退 {already}，本次 {qty}",
                [{"row_id": row_id, "reason": "return_exceeds_signoff",
                  "signed_qty": line.qty, "already_returned": already, "qty": qty}],
            )

        self._return_seq += 1
        date_compact = return_date.replace("-", "")
        return_no = f"TH-{date_compact}-{self._return_seq:06d}"
        cumulative = already + qty
        self._returned_by_line[(order_no, row_id)] = cumulative
        self.returned[line.batch_id] += qty
        self._entry_seq += 1
        self.entries.append(LedgerEntry(
            seq=self._entry_seq, kind="return", doc_no=return_no,
            batch_id=line.batch_id, sku=line.sku,
            receipt_id=order.receipt_id, row_id=row_id,
            qty=qty, delta=-qty, note=f"赠品退回，关联原签领单 {order_no}",
        ))
        ret = GiftReturn(
            return_no=return_no, original_order_no=order_no,
            receipt_id=order.receipt_id, row_id=row_id,
            line_seq=order.lines.index(line), batch_id=line.batch_id, sku=line.sku,
            qty=qty, returned_cumulative=cumulative, reason=reason,
            operator=operator, return_date=return_date,
        )
        self.returns[return_no] = ret
        self.returns_by_order.setdefault(order_no, []).append(return_no)
        return ret

    # ----- 余量与对账 -----------------------------------------------------

    def remaining(self, batch_id: str) -> int:
        batch = self.batches[batch_id]
        return batch.quota - self.issued[batch_id] + self.returned[batch_id]

    def quota_board(self, paper: Optional[PaperLedger] = None) -> list[dict]:
        paper = paper or self.paper
        board = []
        for bid, b in self.batches.items():
            row = {
                "batch_id": bid,
                "activity": b.activity,
                "sku": b.sku,
                "product": b.product,
                "quota": b.quota,
                "issued": self.issued[bid],
                "returned": self.returned[bid],
                "remaining": self.remaining(bid),
            }
            if paper is not None and bid in paper.quota:
                row["paper_quota"] = paper.quota[bid]
                row["paper_issued"] = paper.issued[bid]
                row["paper_returned"] = paper.returned[bid]
                row["paper_remaining"] = paper.remaining(bid)
                row["paper_match"] = (
                    row["quota"] == paper.quota[bid]
                    and row["issued"] == paper.issued[bid]
                    and row["returned"] == paper.returned[bid]
                    and row["remaining"] == paper.remaining(bid)
                )
            board.append(row)
        return board

    def reconcile(self, paper: Optional[PaperLedger] = None,
                  include_paper: bool = True) -> ReconcileReport:
        checks: list[CheckItem] = []
        mismatches: list[dict] = []

        def add(name: str, ok: bool, detail: str = "") -> bool:
            checks.append(CheckItem(name, ok, detail))
            if not ok:
                mismatches.append({"check": name, "detail": detail})
            return ok

        # 1) 每张签领单都能勾回同一次分类结果（指纹 + 每行得分逐位一致）
        digest_ok = True
        score_ok = True
        for order in self.orders.values():
            rc = self.classifications.get(order.receipt_id)
            if rc is None:
                digest_ok = False
                mismatches.append({"order_no": order.order_no, "problem": "分类结果未归档"})
                continue
            if rc.digest() != order.classification_digest:
                digest_ok = False
                mismatches.append({"order_no": order.order_no,
                                    "problem": "分类指纹不一致"})
            cls_rows = {r.row_id: r for r in rc.rows}
            for ln in order.lines:
                cr = cls_rows.get(ln.row_id)
                if cr is None or cr.label != ln.label:
                    score_ok = False
                    mismatches.append({"order_no": order.order_no, "row_id": ln.row_id,
                                       "problem": "签领行在分类结果中不存在或标签不符"})
                    continue
                for c in CLASSES:
                    if abs(cr.scores[c] - ln.scores[c]) > 0.0:
                        score_ok = False
                        mismatches.append({"order_no": order.order_no, "row_id": ln.row_id,
                                            "class": c, "problem": "签领单得分与分类结果不一致"})
        add("order_links_to_same_classification", digest_ok)
        add("line_scores_match_classification", score_ok)

        # 2) 签领行全局唯一：同一票同一行只能签领一次
        add("signoff_rows_unique", len(self._used_rows) ==
            sum(len(o.lines) for o in self.orders.values()),
            f"used={len(self._used_rows)} lines={sum(len(o.lines) for o in self.orders.values())}")

        # 3) 台账分录与签领单/退回单一一对应，数量严密
        sign_entries = [e for e in self.entries if e.kind == "signoff"]
        ret_entries = [e for e in self.entries if e.kind == "return"]
        order_line_count = sum(len(o.lines) for o in self.orders.values())
        add("ledger_signoff_entries_match_lines", len(sign_entries) == order_line_count,
            f"entries={len(sign_entries)} lines={order_line_count}")
        add("ledger_return_entries_match_returns", len(ret_entries) == len(self.returns),
            f"entries={len(ret_entries)} returns={len(self.returns)}")

        entry_issue: dict[str, int] = {}
        for e in sign_entries:
            order = self.orders.get(e.doc_no)
            ln = order.line_for_row(e.row_id) if order else None
            if ln is None or ln.qty != e.qty or ln.batch_id != e.batch_id or ln.sku != e.sku:
                entry_issue[e.doc_no] = entry_issue.get(e.doc_no, 0) + 1
        add("ledger_entry_quantities_trace_to_order", not entry_issue, str(entry_issue))

        # 4) 汇总口径与账户一致
        sum_issued = {bid: 0 for bid in self.batches}
        sum_returned = {bid: 0 for bid in self.batches}
        for e in sign_entries:
            sum_issued[e.batch_id] += e.qty
        for e in ret_entries:
            sum_returned[e.batch_id] += e.qty
        add("issued_totals_match_ledger", sum_issued == dict(self.issued),
            f"ledger={sum_issued} account={dict(self.issued)}")
        add("returned_totals_match_ledger", sum_returned == dict(self.returned),
            f"ledger={sum_returned} account={dict(self.returned)}")

        # 5) 退回单必须能查回原签领单，且累计退回不超签领
        return_link_ok = True
        for ret in self.returns.values():
            order = self.orders.get(ret.original_order_no)
            if order is None or order.receipt_id != ret.receipt_id:
                return_link_ok = False
                mismatches.append({"return_no": ret.return_no, "problem": "原签领单不可查"})
                continue
            ln = order.line_for_row(ret.row_id)
            if ln is None or ret.returned_cumulative > ln.qty:
                return_link_ok = False
                mismatches.append({"return_no": ret.return_no, "problem": "退回数量越界"})
        add("returns_trace_to_original_order", return_link_ok)

        # 6) 与纸账逐批次严丝合缝
        if include_paper:
            paper = paper or self.paper
        else:
            paper = None
        if paper is not None:
            paper_ok = True
            for bid in self.batches:
                if (self.issued[bid] != paper.issued.get(bid, 0)
                        or self.returned[bid] != paper.returned.get(bid, 0)
                        or self.remaining(bid) != paper.remaining(bid)
                        or self.batches[bid].quota != paper.quota.get(bid, self.batches[bid].quota)):
                    paper_ok = False
                    mismatches.append({
                        "batch_id": bid,
                        "service": {"quota": self.batches[bid].quota, "issued": self.issued[bid],
                                    "returned": self.returned[bid], "remaining": self.remaining(bid)},
                        "paper": {"quota": paper.quota.get(bid), "issued": paper.issued.get(bid),
                                  "returned": paper.returned.get(bid),
                                  "remaining": paper.remaining(bid)},
                    })
            add("quota_board_matches_paper_ledger", paper_ok)

        return ReconcileReport(ok=all(c.ok for c in checks), checks=checks, mismatches=mismatches)


def run_scenario(
    bundle: ScenarioBundle,
    *,
    do_return: bool = True,
    return_target: Optional[tuple[str, str]] = None,
    model: Optional[ClassifierModel] = None,
) -> tuple[RedemptionService, list[SignOffOrder], Optional[GiftReturn], ReconcileReport]:
    """把 30 单场景完整过一遍堂：分类 -> 柜员拣货签领 -> 可选退回 -> 对账。

    返回 (服务, 签领单列表, 退回单或 None, 对账报告)。
    """
    service = RedemptionService(paper=bundle.paper, model=model)
    orders: list[SignOffOrder] = []
    for receipt in bundle.receipts:
        cls = service.classify(receipt)
        picks = service.auto_picks(receipt, cls)
        if picks:
            orders.append(service.redeem(receipt, cls, picks))

    ret: Optional[GiftReturn] = None
    if do_return and orders:
        if return_target is None:
            first = orders[0]
            target_line = first.lines[0]
            return_target = (first.order_no, target_line.row_id)
        order_no, row_id = return_target
        ret = service.register_return(order_no, row_id, 1, reason="顾客退回赠品(场景演练)")
        # 纸账同步记一笔退回，再做对账
        target_order = service.get_order(order_no)
        line = target_order.line_for_row(row_id)
        bundle.paper.returned[line.batch_id] += 1

    report = service.reconcile(bundle.paper)
    return service, orders, ret, report
