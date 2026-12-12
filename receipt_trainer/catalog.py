"""活动批次目录、30 单买赠过堂场景、8 万条核销流水与纸账生成。

所有数据均由固定种子 LCG 确定性生成：同一种子下票据行、注入的作废/
人工免单行、流水分布与纸账聚合逐位复现，便于多进程与对账测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .data import Receipt, Row

BIZ_DATE = "2026-12-11"
RETURN_DATE = "2026-12-12"


@dataclass(frozen=True)
class ActivityBatch:
    """一个买赠活动批次：赠品实物 SKU + 配额（按件计，整数）。"""

    batch_id: str
    activity: str
    sku: str
    product: str
    keywords: tuple[str, ...]
    quota: int
    unit: str = "件"


# 30 单场景使用的五个活动批次（票面赠品名称与分类训练模板一致）
ACTIVITY_BATCHES: tuple[ActivityBatch, ...] = (
    ActivityBatch("B-TISSUE", "ACT-12A 满38元赠迷你纸巾", "SKU-TISSUE-M",
                  "迷你纸巾", ("迷你纸巾", "纸巾"), 120),
    ActivityBatch("B-DISH", "ACT-12B 满99元赠洗洁精", "SKU-DISH-1000",
                  "洗洁精 1L", ("洗洁精",), 80),
    ActivityBatch("B-WATER", "ACT-12C 会员日赠瓶装水", "SKU-WATER-550",
                  "瓶装水 550ml", ("瓶装水",), 160),
    ActivityBatch("B-COOKIE", "ACT-12D 满68元赠试吃饼干", "SKU-COOKIE-120",
                  "试吃装饼干", ("试吃装饼干", "饼干"), 100),
    ActivityBatch("B-BAG", "ACT-12E 满50元赠环保购物袋", "SKU-BAG-M",
                  "环保购物袋(中)", ("环保购物袋", "购物袋"), 70),
)
BATCH_BY_ID: dict[str, ActivityBatch] = {b.batch_id: b for b in ACTIVITY_BATCHES}
BATCH_BY_SKU: dict[str, ActivityBatch] = {b.sku: b for b in ACTIVITY_BATCHES}

# 票面赠品写法（name 必须同时命中分类器赠品信号与批次关键词）
GIFT_LINE_NAMES: dict[str, str] = {
    "B-TISSUE": "赠品:迷你纸巾(满38元赠)",
    "B-DISH": "赠品:洗洁精(满99元赠)",
    "B-WATER": "赠品:瓶装水(会员礼)",
    "B-COOKIE": "赠品:试吃装饼干",
    "B-BAG": "买赠礼品:环保购物袋",
}
GIFT_CATEGORY: dict[str, str] = {
    "B-TISSUE": "gift",
    "B-DISH": "gift",
    "B-WATER": "drink",
    "B-COOKIE": "food",
    "B-BAG": "misc",
}

PAID_CATALOG: tuple[tuple[str, str, float], ...] = (
    ("可口可乐 330ml", "drink", 3.50),
    ("康师傅红烧牛肉面", "food", 5.80),
    ("购物袋(中号)", "misc", 0.30),
    ("东北大米 5kg", "food", 39.90),
    ("鲁花花生油 1L", "food", 29.90),
    ("抽纸 3包装", "misc", 8.80),
    ("伊利纯牛奶 250ml", "drink", 2.50),
    ("现烤面包", "food", 6.50),
    ("舒肤佳香皂", "misc", 4.90),
    ("旺仔牛奶 245ml", "drink", 3.20),
)
BULK_NAMES: tuple[str, ...] = (
    "散装称重糖果", "现切水果拼盘", "散装坚果(试销品)",
    "现拌凉菜", "散装茶叶", "临期面包", "手工水饺", "散称苹果",
)
STORES: tuple[str, ...] = (
    "阳光超市-迎宾店", "阳光超市-中心店", "阳光超市-万达店",
)
MANUAL_WAIVERS: tuple[str, ...] = (
    "MANUAL-FREE:MGR-ALICE",
    "MANUAL-FREE:MGR-BOB",
    "MANUAL-FREE:MGR-CAROL",
)
MANUAL_NAME_STYLES: tuple[str, ...] = (
    "{name}",
    "【人工免单】{name}",
    "{name}（经理授权免单）",
    "{name} 主管授权招待",
)
VOID_STAMPS: tuple[str, ...] = ("【作废】{name}", "{name}(作废)", "VOID {name}")

VOID_RECEIPT_INDEXES = (1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 3, 27)
MANUAL_RECEIPT_INDEXES = (0, 5, 9, 14, 20, 26)
UNKNOWN_RECEIPT_INDEXES = (2, 8, 12, 17, 23, 29)


def match_batch(row: Row, batches=ACTIVITY_BATCHES) -> Optional[ActivityBatch]:
    """柜员拣货对齐活动批次：先认 SKU 货号，再认票面品名关键词。"""
    if row.sku:
        for b in batches:
            if b.sku == row.sku:
                return b
    for b in batches:
        if any(k in row.name for k in b.keywords):
            return b
    return None


def _lcg(state: int, seed: int) -> int:
    return (state * 1103515245 + 12345) & 0x7FFFFFFF


@dataclass
class ExpectedGift:
    """纸账认可的正经赠品：必须是零价、非作废、非人工免单且对得上批次。"""

    receipt_id: str
    row_id: str
    batch_id: str
    sku: str
    qty: int


@dataclass
class PaperLedger:
    """纸账（独立于模型与库存服务）：批次配额与已核销/退回数量。"""

    batches: tuple[ActivityBatch, ...]
    quota: dict[str, int] = field(default_factory=dict)
    issued: dict[str, int] = field(default_factory=dict)
    returned: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for b in self.batches:
            self.quota.setdefault(b.batch_id, b.quota)
            self.issued.setdefault(b.batch_id, 0)
            self.returned.setdefault(b.batch_id, 0)

    def remaining(self, batch_id: str) -> int:
        return self.quota[batch_id] - self.issued[batch_id] + self.returned[batch_id]

    def remaining_map(self) -> dict[str, int]:
        return {b.batch_id: self.remaining(b.batch_id) for b in self.batches}

    def clone(self) -> "PaperLedger":
        return PaperLedger(
            batches=self.batches,
            quota=dict(self.quota),
            issued=dict(self.issued),
            returned=dict(self.returned),
        )


@dataclass
class ScenarioBundle:
    receipts: list[Receipt]
    expected_gifts: list[ExpectedGift]
    void_row_ids: list[str]
    manual_row_ids: list[str]
    unknown_row_ids: list[str]
    paper: PaperLedger
    seed: int

    def receipt_by_id(self, rid: str) -> Receipt:
        return next(r for r in self.receipts if r.receipt_id == rid)


def build_scenario(n: int = 30, seed: int = 20261211) -> ScenarioBundle:
    """生成 n 单买赠记录（默认 30），刻意夹入作废行与人工免单行。"""
    state = seed & 0xFFFFFFFF

    def rnd() -> int:
        nonlocal state
        state = _lcg(state, seed)
        return state

    receipts: list[Receipt] = []
    expected: list[ExpectedGift] = []
    void_ids: list[str] = []
    manual_ids: list[str] = []
    unknown_ids: list[str] = []
    paper = PaperLedger(batches=ACTIVITY_BATCHES)

    for i in range(n):
        rid = f"R30-{i + 1:03d}"
        store = STORES[i % len(STORES)]
        receipt = Receipt(rid, f"{store}(买赠过堂 {i + 1:02d}/{n})", [], BIZ_DATE)
        rows = receipt.rows

        # 1) 正常付费行（买的部分）
        n_paid = 2 + rnd() % 3
        for p in range(n_paid):
            prod = PAID_CATALOG[rnd() % len(PAID_CATALOG)]
            qty = float(1 + rnd() % 3)
            rows.append(Row(
                f"{rid}-P{p + 1}", prod[0], qty, prod[2], prod[1], False, rid,
            ))

        # 2) 正经活动赠品行（零价 + 赠品字样 + 批次 SKU）
        n_gift = 1 + rnd() % 2  # 每单 1~2 个赠品行，保证过堂密度
        batch_ids = [b.batch_id for b in ACTIVITY_BATCHES]
        for g in range(n_gift):
            bid = batch_ids[(i + g + rnd() % len(batch_ids)) % len(batch_ids)]
            b = BATCH_BY_ID[bid]
            qty = 1 + rnd() % 2
            row_id = f"{rid}-G{g + 1}"
            rows.append(Row(
                row_id, GIFT_LINE_NAMES[bid], float(qty), 0.0,
                GIFT_CATEGORY[bid], True, rid, sku=b.sku,
            ))
            expected.append(ExpectedGift(rid, row_id, bid, b.sku, qty))
            paper.issued[bid] += qty

        # 3) 刻意夹入的作废行（含“看起来是赠品”的零价作废行）
        if i in VOID_RECEIPT_INDEXES and i < n:
            variant = VOID_STAMPS[i % len(VOID_STAMPS)]
            if i % 2 == 0:
                b = ACTIVITY_BATCHES[i % len(ACTIVITY_BATCHES)]
                base_name = GIFT_LINE_NAMES[b.batch_id]
                row = Row(
                    f"{rid}-V1", variant.format(name=base_name), 1.0, 0.0,
                    GIFT_CATEGORY[b.batch_id], True, rid, voided=True, sku=b.sku,
                )
            else:
                prod = PAID_CATALOG[rnd() % len(PAID_CATALOG)]
                price = round(prod[2] * (1 if rnd() % 2 else 1), 2)
                row = Row(
                    f"{rid}-V1", variant.format(name=prod[0]),
                    float(1 + rnd() % 2), price, prod[1], False, rid, voided=True,
                )
            rows.append(row)
            void_ids.append(row.row_id)

        # 4) 刻意夹入的人工免单行（实印 0 元 + 授权码，绝不占赠品配额）
        if i in MANUAL_RECEIPT_INDEXES and i < n:
            prod = PAID_CATALOG[rnd() % len(PAID_CATALOG)]
            style = MANUAL_NAME_STYLES[rnd() % len(MANUAL_NAME_STYLES)]
            waiver = MANUAL_WAIVERS[i % len(MANUAL_WAIVERS)]
            qty = 1 + rnd() % 5
            row = Row(
                f"{rid}-M1", style.format(name=prod[0]), float(qty), 0.0,
                prod[1], False, rid, waiver=waiver,
            )
            rows.append(row)
            manual_ids.append(row.row_id)

        # 5) 未标价/未识别行
        if i in UNKNOWN_RECEIPT_INDEXES and i < n:
            n_unk = 1 + rnd() % 2
            for u in range(n_unk):
                name = BULK_NAMES[rnd() % len(BULK_NAMES)]
                qty = round(0.1 + (rnd() % 50) / 10.0, 2)
                row = Row(
                    f"{rid}-U{u + 1}", f"{name}({i + 1}-{u + 1})", qty, None,
                    ["food", "drink", "misc"][rnd() % 3], False, rid,
                )
                rows.append(row)
                unknown_ids.append(row.row_id)

        receipts.append(receipt)

    return ScenarioBundle(
        receipts=receipts,
        expected_gifts=expected,
        void_row_ids=void_ids,
        manual_row_ids=manual_ids,
        unknown_row_ids=unknown_ids,
        paper=paper,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 8 万条核销流水（吞吐回放）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RedemptionFlow:
    flow_id: int
    receipt_id: str
    row_id: str
    name: str
    qty: int
    price: Optional[float]
    category: str
    is_gift: bool
    voided: bool
    waiver: Optional[str]
    sku: Optional[str]
    batch_id: Optional[str]
    truth: str  # gift_zero / void / manual_free / unknown


FLOW_TRUTH_GIFT = "gift_zero"
FLOW_TRUTH_VOID = "void"
FLOW_TRUTH_MANUAL = "manual_free"
FLOW_TRUTH_UNKNOWN = "unknown"


def build_flow_records(n: int = 80_000, seed: int = 20261212) -> list[RedemptionFlow]:
    """确定性生成 n 条核销流水，分布中按比例夹入作废/人工免单/未识别。"""
    state = seed & 0xFFFFFFFF
    flows: list[RedemptionFlow] = []
    batch_ids = [b.batch_id for b in ACTIVITY_BATCHES]

    for i in range(n):
        state = _lcg(state, seed)
        roll = state % 100
        fid = f"F{i:06d}"
        rid = f"FR-{i % 5000:05d}"
        row_id = f"{rid}-L{i % 97:02d}-{i:06d}"

        if roll < 78:  # 正经赠品核销
            bid = batch_ids[state % len(batch_ids)]
            b = BATCH_BY_ID[bid]
            state = _lcg(state, seed)
            qty = 1 + state % 3
            flows.append(RedemptionFlow(
                i, rid, row_id, GIFT_LINE_NAMES[bid], qty, 0.0,
                GIFT_CATEGORY[bid], True, False, None, b.sku, bid,
                FLOW_TRUTH_GIFT,
            ))
        elif roll < 86:  # 作废行（含零价作废赠品）
            state = _lcg(state, seed)
            if state % 2 == 0:
                b = ACTIVITY_BATCHES[state % len(ACTIVITY_BATCHES)]
                name = VOID_STAMPS[state % len(VOID_STAMPS)].format(
                    name=GIFT_LINE_NAMES[b.batch_id])
                flows.append(RedemptionFlow(
                    i, rid, row_id, name, 1, 0.0, GIFT_CATEGORY[b.batch_id],
                    True, True, None, b.sku, b.batch_id, FLOW_TRUTH_VOID,
                ))
            else:
                prod = PAID_CATALOG[state % len(PAID_CATALOG)]
                name = VOID_STAMPS[state % len(VOID_STAMPS)].format(name=prod[0])
                flows.append(RedemptionFlow(
                    i, rid, row_id, name, 1 + state % 2, prod[2], prod[1],
                    False, True, None, None, None, FLOW_TRUTH_VOID,
                ))
        elif roll < 93:  # 人工免单
            state = _lcg(state, seed)
            prod = PAID_CATALOG[state % len(PAID_CATALOG)]
            style = MANUAL_NAME_STYLES[state % len(MANUAL_NAME_STYLES)]
            flows.append(RedemptionFlow(
                i, rid, row_id, style.format(name=prod[0]), 1 + state % 5,
                0.0, prod[1], False, False, MANUAL_WAIVERS[state % 3],
                None, None, FLOW_TRUTH_MANUAL,
            ))
        else:  # 未识别（缺价散称）
            state = _lcg(state, seed)
            name = BULK_NAMES[state % len(BULK_NAMES)]
            flows.append(RedemptionFlow(
                i, rid, row_id, name, 1 + state % 5, None,
                ["food", "drink", "misc"][state % 3], False, False, None,
                None, None, FLOW_TRUTH_UNKNOWN,
            ))
    return flows


def flow_paper_ledger(flows: list[RedemptionFlow],
                      batches: tuple[ActivityBatch, ...] = ACTIVITY_BATCHES,
                      quota_buffer: int = 10_000) -> PaperLedger:
    """独立纸账聚合：只认 truth=gift_zero 的流水，配额 = 已核销 + 缓冲。"""
    paper = PaperLedger(batches=batches)
    for f in flows:
        if f.truth == FLOW_TRUTH_GIFT and f.batch_id is not None:
            paper.issued[f.batch_id] += f.qty
    for b in batches:
        paper.quota[b.batch_id] = paper.issued[b.batch_id] + quota_buffer
    return paper


def scaled_batches(paper: PaperLedger) -> tuple[ActivityBatch, ...]:
    """把活动批次配额替换为纸账下发配额（吞吐回放的活动口径）。"""
    import dataclasses

    return tuple(
        dataclasses.replace(b, quota=paper.quota[b.batch_id])
        for b in paper.batches
    )
