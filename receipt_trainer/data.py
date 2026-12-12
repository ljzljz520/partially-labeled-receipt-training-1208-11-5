"""小票行数据模型、样票与特征抽取。

行状态区分两类容易混淆的数据：
* LABELED  —— 票面上实实在在印了价格的行（含实印 0.00 元的赠品行）；
* UNLABELED —— 票面上没打标签的行，价格缺失，只能走半监督路径。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

DIM = 14


class RowStatus(str, Enum):
    LABELED = "labeled"
    UNLABELED = "unlabeled"


@dataclass
class Row:
    """小票上的一行商品。

    price 为 None 表示票面未标价（UNLABELED）；
    price == 0.0 表示票面实印 0 元（LABELED 赠品行），二者语义完全不同。

    voided 表示该行被盖了作废章/打印了作废标记（作废项）；
    waiver 非空表示该行是人工免单（经理授权等），虽可能实印 0 元但不是活动赠品；
    sku 是柜员拣货时对上的实物条码/货号（场景数据可直接带好）。
    """

    row_id: str
    name: str
    qty: float
    price: Optional[float]
    category: str = "misc"
    is_gift: bool = False
    receipt_id: str = ""
    voided: bool = False
    waiver: Optional[str] = None
    sku: Optional[str] = None

    @property
    def status(self) -> RowStatus:
        return RowStatus.LABELED if self.price is not None else RowStatus.UNLABELED

    def to_dict(self) -> dict:
        return {
            "row_id": self.row_id,
            "name": self.name,
            "qty": self.qty,
            "price": self.price,
            "category": self.category,
            "is_gift": self.is_gift,
            "receipt_id": self.receipt_id,
            "status": self.status.value,
            "voided": self.voided,
            "waiver": self.waiver,
            "sku": self.sku,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Row":
        return cls(
            row_id=d["row_id"],
            name=d["name"],
            qty=float(d["qty"]),
            price=None if d.get("price") is None else float(d["price"]),
            category=d.get("category", "misc"),
            is_gift=bool(d.get("is_gift", False)),
            receipt_id=d.get("receipt_id", ""),
            voided=bool(d.get("voided", False)),
            waiver=d.get("waiver"),
            sku=d.get("sku"),
        )


@dataclass
class Receipt:
    receipt_id: str
    title: str
    rows: list[Row] = field(default_factory=list)
    biz_date: str = ""

    def labeled_rows(self) -> list[Row]:
        return [r for r in self.rows if r.status is RowStatus.LABELED]

    def unlabeled_rows(self) -> list[Row]:
        return [r for r in self.rows if r.status is RowStatus.UNLABELED]

    def gift_rows(self) -> list[Row]:
        return [r for r in self.rows if r.is_gift]

    def to_dict(self) -> dict:
        return {
            "receipt_id": self.receipt_id,
            "title": self.title,
            "biz_date": self.biz_date,
            "rows": [r.to_dict() for r in self.rows],
        }


def hash_bucket(text: str, buckets: int) -> int:
    """确定性 FNV-1a 哈希分桶，纯标准库、跨进程稳定。"""
    h = 0x811C9DC5
    for ch in text:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % buckets


def build_features(row: Row) -> list[float]:
    """把一行商品映射为定长稠密特征（14 维）。

    0..1   数量、log1p(数量)
    2..9   商品名 8 个哈希桶 one-hot
    10..12 品类 3 个哈希桶 one-hot
    13     赠品标记
    """
    x = [0.0] * DIM
    x[0] = float(row.qty)
    x[1] = math.log1p(max(row.qty, 0.0))
    x[2 + hash_bucket("name:" + row.name, 8)] = 1.0
    x[10 + hash_bucket("cat:" + row.category, 3)] = 1.0
    x[13] = 1.0 if row.is_gift else 0.0
    return x


def _sample_receipt_one() -> Receipt:
    """含赠品明细（实印 0 元）与未标价行的标注样票。"""
    rid = "R-0001"
    rows = [
        Row("r1-01", "可口可乐 330ml", 2.0, 3.50, "drink", receipt_id=rid),
        Row("r1-02", "康师傅红烧牛肉面", 1.0, 5.80, "food", receipt_id=rid),
        Row("r1-03", "购物袋(中号)", 1.0, 0.30, "misc", receipt_id=rid),
        # 实印 0 元的赠品行：LABELED，价格就是 0.00
        Row("r1-04", "赠品:迷你纸巾(满38元赠)", 1.0, 0.00, "gift", True, rid),
        Row("r1-05", "赠品:瓶装水(会员礼)", 2.0, 0.00, "gift", True, rid),
        # 没打标签的行：价格缺失，不是 0 元
        Row("r1-06", "散装称重糖果", 0.35, None, "food", receipt_id=rid),
        Row("r1-07", "现切水果拼盘", 1.0, None, "food", receipt_id=rid),
        Row("r1-08", "伊利纯牛奶 250ml", 6.0, 2.50, "drink", receipt_id=rid),
        Row("r1-09", "赠品:试吃装饼干", 1.0, 0.00, "gift", True, rid),
        Row("r1-10", "散装坚果(试销品)", 0.2, None, "food", receipt_id=rid),
    ]
    return Receipt(rid, "阳光超市-迎宾店(样票A·含赠品明细)", rows)


def _sample_receipt_two() -> Receipt:
    rid = "R-0002"
    rows = [
        Row("r2-01", "东北大米 5kg", 1.0, 39.90, "food", receipt_id=rid),
        Row("r2-02", "鲁花花生油 1L", 1.0, 29.90, "food", receipt_id=rid),
        Row("r2-03", "赠品:洗洁精(满99元赠)", 1.0, 0.00, "gift", True, rid),
        Row("r2-04", "散装鸡蛋", 1.2, None, "food", receipt_id=rid),
        Row("r2-05", "抽纸 3包装", 2.0, 8.80, "misc", receipt_id=rid),
        Row("r2-06", "现烤面包", 1.0, None, "food", receipt_id=rid),
        Row("r2-07", "赠品:购物券(0元兑换)", 1.0, 0.00, "gift", True, rid),
    ]
    return Receipt(rid, "阳光超市-中心店(样票B·双席第二席)", rows)


SAMPLE_RECEIPTS: list[Receipt] = [_sample_receipt_one(), _sample_receipt_two()]


def synthetic_unlabeled_rows(n: int, seed: int = 20261211) -> list[Row]:
    """确定性生成 n 行未标注数据，用于半监督抗干扰批次。"""
    names = ["散称苹果", "现拌凉菜", "散装茶叶", "试销酸奶", "临期面包", "手工水饺"]
    cats = ["food", "drink", "misc"]
    state = seed & 0xFFFFFFFF
    rows: list[Row] = []
    for i in range(n):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        qty = 0.1 + (state % 50) / 10.0
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        name = names[state % len(names)]
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        cat = cats[state % len(cats)]
        rows.append(Row(f"u-{i:03d}", f"{name}#{i}", qty, None, cat, False, "UNLABELED-POOL"))
    return rows
