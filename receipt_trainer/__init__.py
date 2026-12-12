"""小票部分行标价训练工具与赠品核销业务（纯标准库实现）。"""

from .data import Row, Receipt, RowStatus, SAMPLE_RECEIPTS, hash_bucket, build_features
from .model import DIM, initial_weights, linear_score
from .trainer import Seat, Trainer, Mode
from .classification import (
    CLASSES,
    CLASS_ZH,
    GIFT_ZERO,
    VOID,
    UNKNOWN,
    ClassifierModel,
    RowClassification,
    ReceiptClassification,
    classify_row,
    classify_receipt,
    get_model,
    train_classifier,
)
from .infer_pool import BoundaryReport, verify_tail_swap, classify_receipts_parallel
from .catalog import (
    ActivityBatch,
    PaperLedger,
    ScenarioBundle,
    build_scenario,
    build_flow_records,
    flow_paper_ledger,
    scaled_batches,
    match_batch,
)
from .redemption import (
    RedemptionError,
    RedemptionService,
    SignOffOrder,
    GiftReturn,
    TellerPick,
    run_scenario,
)
from .throughput import ReplayReport, replay_flows, replay_and_display, build_dashboard
from .redemption_web import RedemptionWorkbench

__all__ = [
    # 训练台（前序能力）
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
    # 三分类模型
    "CLASSES",
    "CLASS_ZH",
    "GIFT_ZERO",
    "VOID",
    "UNKNOWN",
    "ClassifierModel",
    "RowClassification",
    "ReceiptClassification",
    "classify_row",
    "classify_receipt",
    "get_model",
    "train_classifier",
    # 多进程边界
    "BoundaryReport",
    "verify_tail_swap",
    "classify_receipts_parallel",
    # 场景与纸账
    "ActivityBatch",
    "PaperLedger",
    "ScenarioBundle",
    "build_scenario",
    "build_flow_records",
    "flow_paper_ledger",
    "scaled_batches",
    "match_batch",
    # 签领核销
    "RedemptionError",
    "RedemptionService",
    "SignOffOrder",
    "GiftReturn",
    "TellerPick",
    "run_scenario",
    # 吞吐回放
    "ReplayReport",
    "replay_flows",
    "replay_and_display",
    "build_dashboard",
    # Web 工作台
    "RedemptionWorkbench",
]
