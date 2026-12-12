"""小票行三分类模型：零价赠品 / 作废项 / 未识别行。

接续 ``data.build_features`` 的 14 维确定性特征，追加 7 个票面语义信号，
用固定种子做全批量 softmax 回归训练，权重在任何进程里逐位相同。

推理是“单行 -> 三个类别得分”的纯函数：不依赖批次构成、行序或进程编号，
因此多进程对调队尾票后，每行三类得分与单票独立参考值一致（验收阈值 0.0002）。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

from .data import DIM, Row, build_features

GIFT_ZERO = "gift_zero"   # 零价赠品：票面实印 0 元且命中活动赠品语义
VOID = "void"             # 作废项：作废章/作废字样
UNKNOWN = "unknown"       # 未识别行：缺价、人工免单或对不上任何活动的行

CLASSES: tuple[str, ...] = (GIFT_ZERO, VOID, UNKNOWN)
CLASS_ZH: dict[str, str] = {
    GIFT_ZERO: "零价赠品",
    VOID: "作废项",
    UNKNOWN: "未识别行",
}

GIFT_KEYWORDS = ("赠品", "买赠", "赠送", "赠礼", "礼品")
VOID_KEYWORDS = ("作废", "已作废", "VOID", "Void", "void")
MANUAL_FREE_KEYWORDS = ("人工免单", "授权免单", "经理授权", "主管授权", "招待免", "免单")

CLS_DIM = DIM + 7
TRAIN_SEED = 0x47494654  # "GIFT"，固定种子保证跨进程训练逐位一致
TRAIN_STEPS = 160
TRAIN_LR = 0.18
SCORE_TOLERANCE = 0.0002
GIFT_CONFIDENCE_THRESHOLD = 0.5


def row_features(row: Row) -> list[float]:
    """14 维基础特征 + 7 维三类语义信号，共 21 维。"""
    x = build_features(row)
    name = row.name or ""
    x.append(1.0 if row.price == 0.0 else 0.0)          # 14 实印 0 元
    x.append(1.0 if row.price is None else 0.0)       # 15 价格缺失
    x.append(1.0 if any(k in name for k in GIFT_KEYWORDS) else 0.0)  # 16 赠品字样
    x.append(1.0 if any(k in name for k in VOID_KEYWORDS) else 0.0)  # 17 作废字样
    x.append(1.0 if any(k in name for k in MANUAL_FREE_KEYWORDS) else 0.0)  # 18 人工免单字样
    x.append(1.0 if row.voided else 0.0)              # 19 作废标记位
    x.append(1.0 if row.waiver else 0.0)              # 20 人工免单授权位
    return x


@dataclass(frozen=True)
class ClassifierModel:
    """冻结的 softmax 权重：weights[c][j] 为类别 c 对特征 j 的系数。"""

    feature_dim: int
    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]
    seed: int = TRAIN_SEED
    steps: int = TRAIN_STEPS

    def logits(self, x: list[float]) -> list[float]:
        out = [0.0] * len(CLASSES)
        for c in range(len(CLASSES)):
            w = self.weights[c]
            s = self.bias[c]
            for j in range(self.feature_dim):
                s += w[j] * x[j]
            out[c] = s
        return out


def softmax3(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


@dataclass
class RowClassification:
    row_id: str
    receipt_id: str
    label: str
    scores: dict[str, float]
    logits: list[float]
    confidence: float

    def score_vector(self) -> list[float]:
        return [self.scores[c] for c in CLASSES]

    def to_dict(self) -> dict:
        return {
            "row_id": self.row_id,
            "receipt_id": self.receipt_id,
            "label": self.label,
            "label_zh": CLASS_ZH[self.label],
            "scores": {c: self.scores[c] for c in CLASSES},
            "logits": list(self.logits),
            "confidence": self.confidence,
        }


@dataclass
class ReceiptClassification:
    receipt_id: str
    title: str
    rows: list[RowClassification] = field(default_factory=list)
    model_seed: int = TRAIN_SEED

    def by_row(self, row_id: str) -> Optional[RowClassification]:
        for rc in self.rows:
            if rc.row_id == row_id:
                return rc
        return None

    def score_table(self) -> dict[str, dict[str, float]]:
        return {rc.row_id: {c: rc.scores[c] for c in CLASSES} for rc in self.rows}

    def digest(self) -> str:
        """对“同一轮分类结果”的规范化指纹：行序/类别序固定，跨进程可复算。"""
        payload = {
            "receipt_id": self.receipt_id,
            "model_seed": self.model_seed,
            "rows": [
                {"row_id": rc.row_id, "scores": [rc.scores[c] for c in CLASSES]}
                for rc in self.rows
            ],
        }
        canon = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            "receipt_id": self.receipt_id,
            "title": self.title,
            "model_seed": self.model_seed,
            "digest": self.digest(),
            "rows": [rc.to_dict() for rc in self.rows],
        }


def classify_row(row: Row, model: Optional[ClassifierModel] = None) -> RowClassification:
    model = model or get_model()
    x = row_features(row)
    logits = model.logits(x)
    probs = softmax3(logits)
    best = max(range(len(CLASSES)), key=lambda c: probs[c])
    label = CLASSES[best]
    return RowClassification(
        row_id=row.row_id,
        receipt_id=row.receipt_id,
        label=label,
        scores=dict(zip(CLASSES, probs)),
        logits=logits,
        confidence=probs[best],
    )


def classify_receipt(receipt, model: Optional[ClassifierModel] = None) -> ReceiptClassification:
    model = model or get_model()
    return ReceiptClassification(
        receipt_id=receipt.receipt_id,
        title=receipt.title,
        rows=[classify_row(row, model) for row in receipt.rows],
        model_seed=model.seed,
    )


def classification_digest(receipt_cls: ReceiptClassification) -> str:
    return receipt_cls.digest()


# ---------------------------------------------------------------------------
# 确定性训练语料与训练（固定种子、固定顺序，保证各进程起点/终点逐位相同）
# ---------------------------------------------------------------------------

def _lcg(state: int) -> int:
    return (state * 1103515245 + 12345) & 0x7FFFFFFF


def _training_corpus(seed: int = TRAIN_SEED) -> list[tuple[Row, int]]:
    """构造三类标注语料：模板覆盖场景与压力回放里出现的全部票面写法。"""
    state = seed & 0xFFFFFFFF
    corpus: list[tuple[Row, int]] = []

    gift_templates = [
        ("赠品:迷你纸巾(满38元赠)", "gift", "SKU-TISSUE-M"),
        ("赠品:洗洁精(满99元赠)", "gift", "SKU-DISH-1000"),
        ("赠品:瓶装水(会员礼)", "drink", "SKU-WATER-550"),
        ("赠品:试吃装饼干", "food", "SKU-COOKIE-120"),
        ("买赠礼品:环保购物袋", "misc", "SKU-BAG-M"),
        ("赠送:无糖茶(满59元)", "drink", "SKU-TEA-500"),
    ]
    paid_products = [
        ("可口可乐 330ml", "drink"),
        ("康师傅红烧牛肉面", "food"),
        ("东北大米 5kg", "food"),
        ("鲁花花生油 1L", "food"),
        ("抽纸 3包装", "misc"),
        ("伊利纯牛奶 250ml", "drink"),
        ("现烤面包", "food"),
        ("散称苹果", "food"),
    ]
    void_templates = [
        "【作废】{name}",
        "{name}(作废)",
        "VOID {name}",
        "已作废-{name}",
    ]
    manual_templates = [
        ("{name}", "MANUAL-FREE:MGR-001", False),
        ("【人工免单】{name}", "MANUAL-FREE:MGR-002", True),
        ("{name}（经理授权免单）", "MANUAL-FREE:MGR-003", True),
        ("{name} 主管授权招待", "MANUAL-FREE:MGR-004", True),
    ]
    unknown_templates = [
        ("散装称重糖果", None),
        ("现切水果拼盘", None),
        ("散装坚果(试销品)", None),
        ("现拌凉菜", None),
        ("散装茶叶", None),
        ("临期面包", None),
        ("手工水饺", None),
        ("未识别商品#9981", None),
    ]

    def next_u() -> int:
        nonlocal state
        state = _lcg(state)
        return state

    # 零价赠品：价格严格 0.00，is_gift=True，数量整数 1..3
    for i in range(72):
        tpl = gift_templates[next_u() % len(gift_templates)]
        qty = 1 + next_u() % 3
        name = tpl[0] if i % 4 else f"{tpl[0]}#{i}"
        row = Row(f"tr-g-{i:03d}", name, float(qty), 0.0, tpl[1], True,
                  "TRAIN", sku=tpl[2])
        corpus.append((row, 0))

    # 作废项：一半是有价商品盖作废，一半是“看起来像赠品”的零价作废行
    for i in range(54):
        prod = paid_products[next_u() % len(paid_products)]
        stamp = void_templates[next_u() % len(void_templates)]
        name = stamp.format(name=prod[0])
        zero_like = i % 3 == 0
        if zero_like:
            gt = gift_templates[next_u() % len(gift_templates)]
            name = void_templates[next_u() % len(void_templates)].format(name=gt[0])
            row = Row(f"tr-v-{i:03d}", name, float(1 + next_u() % 2), 0.0,
                      "gift", True, "TRAIN", voided=True, sku=gt[2])
        else:
            price = round(1.0 + (next_u() % 490) / 10.0, 2)
            row = Row(f"tr-v-{i:03d}", name, float(1 + next_u() % 3), price,
                      prod[1], False, "TRAIN", voided=True)
        corpus.append((row, 1))

    # 未识别行 A：价格缺失的散称/现做行
    for i in range(48):
        name = unknown_templates[next_u() % len(unknown_templates)][0]
        qty = round(0.1 + (next_u() % 50) / 10.0, 2)
        row = Row(f"tr-u-{i:03d}", f"{name}#{i}" if i % 3 == 0 else name,
                  qty, None, ["food", "drink", "misc"][next_u() % 3], False, "TRAIN")
        corpus.append((row, 2))

    # 未识别行 B：人工免单（实印 0 元但有授权，绝不是活动赠品）
    for i in range(36):
        prod = paid_products[next_u() % len(paid_products)]
        tpl = manual_templates[next_u() % len(manual_templates)]
        name = tpl[0].format(name=prod[0])
        row = Row(f"tr-m-{i:03d}", name, float(1 + next_u() % 6), 0.0,
                  prod[1], False, "TRAIN", waiver=tpl[1])
        corpus.append((row, 2))

    # 确定性洗牌（固定 LCG 顺序，不依赖随机模块）
    for i in range(len(corpus) - 1, 0, -1):
        j = next_u() % (i + 1)
        corpus[i], corpus[j] = corpus[j], corpus[i]
    return corpus


def train_classifier(
    seed: int = TRAIN_SEED,
    steps: int = TRAIN_STEPS,
    lr: float = TRAIN_LR,
) -> ClassifierModel:
    """固定种子全批量 softmax 回归；同输入下任意进程训练结果逐位相同。"""
    corpus = _training_corpus(seed)
    xs = [row_features(row) for row, _ in corpus]
    ys = [label for _, label in corpus]
    n = len(xs)
    d = CLS_DIM
    c = len(CLASSES)

    state = seed & 0xFFFFFFFF
    weights: list[list[float]] = []
    for _ in range(c):
        w = []
        for _j in range(d):
            state = _lcg(state)
            w.append(((state / 0x7FFFFFFF) - 0.5) * 0.08)
        weights.append(w)
    bias = [0.0] * c

    for _step in range(steps):
        grad_w = [[0.0] * d for _ in range(c)]
        grad_b = [0.0] * c
        for x, y in zip(xs, ys):
            logits = [
                bias[k] + sum(weights[k][j] * x[j] for j in range(d))
                for k in range(c)
            ]
            probs = softmax3(logits)
            for k in range(c):
                err = probs[k] - (1.0 if k == y else 0.0)
                grad_b[k] += err
                gw = grad_w[k]
                wk = weights[k]
                for j in range(d):
                    gw[j] += err * x[j]
        for k in range(c):
            for j in range(d):
                weights[k][j] -= lr * grad_w[k][j] / n
            bias[k] -= lr * grad_b[k] / n

    return ClassifierModel(
        feature_dim=d,
        weights=tuple(tuple(w) for w in weights),
        bias=tuple(bias),
        seed=seed,
        steps=steps,
    )


@lru_cache(maxsize=1)
def get_model() -> ClassifierModel:
    return train_classifier()
