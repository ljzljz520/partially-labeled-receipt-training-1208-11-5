"""赠品核销业务验收测试（接续“能分辨 0 元行”的模型）。

覆盖任务要求的五组硬指标：
1. 三类切分：零价赠品 / 作废项 / 未识别行（含“长得像赠品的作废行”与人工免单）；
2. 多进程边界：两个进程队尾票对调重跑，每行三类得分对单票独立参考值最大偏差 <= 0.0002；
   且对调后这批分类结果直接生成的签领单号/扣减数量能与分类指纹严密勾稽；
3. 30 单买赠过堂：作废行与人工免单行零占用，正经赠品一行不漏；
4. 退回追溯：原签领单可按单号/票号/行号查回，退回回补配额，超额退回被拒；
5. 四核回放 8 万条流水：活动余量与纸账逐批严丝合缝，显示到位 < 1.2s
   （另以 taskset 限定四核跑独立子进程复核）；
6. Web 核销工作台端点可用。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from receipt_trainer.catalog import (
    ACTIVITY_BATCHES,
    BIZ_DATE,
    build_flow_records,
    build_scenario,
    flow_paper_ledger,
    scaled_batches,
)
from receipt_trainer.classification import (
    CLASSES,
    SCORE_TOLERANCE,
    classify_row,
    classify_receipt,
    get_model,
    row_features,
    softmax3,
    train_classifier,
)
from receipt_trainer.data import SAMPLE_RECEIPTS, Receipt, Row
from receipt_trainer.infer_pool import verify_tail_swap
from receipt_trainer.redemption import (
    BLOCK_DUPLICATE,
    RedemptionError,
    RedemptionService,
    TellerPick,
    run_scenario,
)
from receipt_trainer.throughput import replay_and_display
from receipt_trainer.webapp import make_handler
from receipt_trainer.trainer import Mode, Trainer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIMIT = 0.0002
TIME_LIMIT = 1.2
N_SCENARIO = 30
N_FLOWS = 80_000


def _post_json(url: str, payload: dict, timeout: float = 60.0):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class ThreeClassModelTests(unittest.TestCase):
    def test_scores_are_three_valid_probabilities(self):
        model = get_model()
        row = Row("t1", "赠品:迷你纸巾(满38元赠)", 1.0, 0.0, "gift", True, "R")
        rc = classify_row(row, model)
        self.assertEqual(set(rc.scores.keys()), set(CLASSES))
        self.assertEqual(len(rc.score_vector()), 3)
        self.assertAlmostEqual(sum(rc.scores.values()), 1.0, places=12)
        for v in rc.scores.values():
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)
        self.assertIn(rc.label, CLASSES)

    def test_tricky_rows_split_into_three_classes(self):
        cases = [
            # (行, 期望类别)
            (Row("g1", "赠品:洗洁精(满99元赠)", 1.0, 0.0, "gift", True, "R",
                 sku="SKU-DISH-1000"), "gift_zero"),
            (Row("g2", "赠品:瓶装水(会员礼)", 2.0, 0.0, "drink", True, "R",
                 sku="SKU-WATER-550"), "gift_zero"),
            # 看起来是零价赠品，但盖了作废章 -> 必须切到作废项
            (Row("v1", "【作废】赠品:迷你纸巾(满38元赠)", 1.0, 0.0, "gift", True,
                 "R", voided=True, sku="SKU-TISSUE-M"), "void"),
            (Row("v2", "康师傅红烧牛肉面(作废)", 1.0, 5.80, "food", False, "R",
                 voided=True), "void"),
            (Row("v3", "VOID 鲁花花生油 1L", 1.0, 29.90, "food", False, "R",
                 voided=True), "void"),
            # 人工免单：实印 0 元但有授权，模型归入未识别（业务层另有硬闸门）
            (Row("m1", "伊利纯牛奶 250ml", 6.0, 0.0, "drink", False, "R",
                 waiver="MANUAL-FREE:MGR-ALICE"), "unknown"),
            (Row("m2", "【人工免单】伊利纯牛奶 250ml", 1.0, 0.0, "drink", False, "R",
                 waiver="MANUAL-FREE:MGR-BOB"), "unknown"),
            # 价格缺失的散称行 -> 未识别
            (Row("u1", "散装称重糖果", 0.35, None, "food", False, "R"), "unknown"),
        ]
        model = get_model()
        for row, expected in cases:
            rc = classify_row(row, model)
            self.assertEqual(
                rc.label, expected,
                f"{row.row_id}《{row.name}》应判 {expected}，实际 {rc.label} "
                f"得分 { {k: round(v, 4) for k, v in rc.scores.items()} }",
            )

    def test_training_is_deterministic_across_runs(self):
        m1 = train_classifier()
        m2 = train_classifier()
        self.assertEqual(m1.weights, m2.weights)
        self.assertEqual(m1.bias, m2.bias)

    def test_scores_match_independent_manual_softmax(self):
        """测试侧用特征与权重独立复算 softmax，防止模型内部自证。"""
        bundle = build_scenario(5)
        model = get_model()
        checked = 0
        for receipt in bundle.receipts:
            rc = classify_receipt(receipt, model)
            self.assertEqual(rc.receipt_id, receipt.receipt_id)
            for row in receipt.rows:
                x = row_features(row)
                logits = [
                    model.bias[c] + sum(model.weights[c][j] * x[j]
                                        for j in range(model.feature_dim))
                    for c in range(len(CLASSES))
                ]
                probs = softmax3(logits)
                got = rc.by_row(row.row_id).score_vector()
                for a, b in zip(got, probs):
                    self.assertAlmostEqual(a, b, places=12)
                checked += 1
        self.assertGreater(checked, 20)


class MultiProcessBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_scenario(N_SCENARIO)
        cls.report = verify_tail_swap(cls.bundle.receipts, threshold=LIMIT)

    def test_tail_receipts_are_last_of_each_queue(self):
        receipts = self.bundle.receipts
        split = len(receipts) // 2
        self.assertEqual(self.report.tail_a, receipts[split - 1].receipt_id)
        self.assertEqual(self.report.tail_b, receipts[-1].receipt_id)
        self.assertIn(self.report.tail_b, self.report.swapped_a)
        self.assertIn(self.report.tail_a, self.report.swapped_b)

    def test_swapped_batch_scores_within_0002_of_single_reference(self):
        r = self.report
        self.assertLessEqual(r.max_diff_normal, LIMIT)
        self.assertLessEqual(r.max_diff_swapped, LIMIT)
        self.assertLessEqual(r.max_diff_position, LIMIT)
        # 纯行内推理 + 同一份冻结权重：跨进程实际逐位一致（远严于 0.0002）
        self.assertEqual(r.max_diff_swapped, 0.0)
        self.assertEqual(r.max_diff_normal, 0.0)
        self.assertEqual(r.max_diff_position, 0.0)
        self.assertTrue(r.passed)
        self.assertEqual(r.n_receipts, N_SCENARIO)

    def test_orders_and_quantities_reconcile_to_swapped_classification(self):
        """用对调后那一次多进程分类结果直接走签领，单号/数量必须勾回同一结果。"""
        report = self.report
        swapped = {rc.receipt_id: rc for rc in report.swapped_classifications}
        self.assertEqual(set(swapped), {r.receipt_id for r in self.bundle.receipts})

        service = RedemptionService(paper=self.bundle.paper)
        for receipt in self.bundle.receipts:
            cls = swapped[receipt.receipt_id]
            service.archive(cls)
            picks = service.auto_picks(receipt, cls)
            if picks:
                service.redeem(receipt, cls, picks)

        orders = list(service.orders.values())
        self.assertEqual(len(orders), N_SCENARIO)
        # 单号连续、带业务日期与顺序号
        expected_nos = [f"SL-{BIZ_DATE.replace('-', '')}-{i:06d}"
                        for i in range(1, N_SCENARIO + 1)]
        self.assertEqual([o.order_no for o in orders], expected_nos)

        # 每张单的分类指纹必须正是对调批次里那份分类结果的指纹
        for order in orders:
            self.assertEqual(
                order.classification_digest,
                swapped[order.receipt_id].digest(),
            )
            for line in order.lines:
                cr = swapped[order.receipt_id].by_row(line.row_id)
                self.assertIsNotNone(cr)
                self.assertEqual(line.scores, cr.scores)
                self.assertEqual(line.label, cr.label)

        # 扣减数量按批次汇总 == 纸账（48 行正经赠品）
        board = service.quota_board(self.bundle.paper)
        for row in board:
            self.assertEqual(row["issued"], self.bundle.paper.issued[row["batch_id"]])
            self.assertTrue(row["paper_match"])

        redeemed_ids = {ln.row_id for o in orders for ln in o.lines}
        expected_ids = {g.row_id for g in self.bundle.expected_gifts}
        self.assertEqual(redeemed_ids, expected_ids)
        self.assertFalse(set(self.bundle.void_row_ids) & redeemed_ids)
        self.assertFalse(set(self.bundle.manual_row_ids) & redeemed_ids)

        report_reconcile = service.reconcile(self.bundle.paper)
        self.assertTrue(report_reconcile.ok,
                        msg=[c.detail for c in report_reconcile.checks if not c.ok])


class ScenarioBusinessFlowTests(unittest.TestCase):
    def test_scenario_contains_void_and_manual_free_traps(self):
        bundle = build_scenario(N_SCENARIO)
        self.assertEqual(len(bundle.receipts), N_SCENARIO)
        self.assertGreaterEqual(len(bundle.void_row_ids), 10)
        self.assertGreaterEqual(len(bundle.manual_row_ids), 5)
        self.assertGreaterEqual(len(bundle.unknown_row_ids), 5)
        self.assertGreaterEqual(len(bundle.expected_gifts), 40)
        for rid in bundle.void_row_ids:
            row = next(r for rc in bundle.receipts for r in rc.rows if r.row_id == rid)
            self.assertTrue(row.voided or "作废" in row.name or "VOID" in row.name)
        for rid in bundle.manual_row_ids:
            row = next(r for rc in bundle.receipts for r in rc.rows if r.row_id == rid)
            self.assertIsNotNone(row.waiver)
            self.assertEqual(row.price, 0.0)  # 确实伪装成 0 元行

    def test_full_30_flow_zero_quota_for_void_and_manual(self):
        bundle = build_scenario(N_SCENARIO)
        service, orders, ret, report = run_scenario(bundle, do_return=True)

        self.assertTrue(report.ok, msg=str(report.mismatches))
        self.assertEqual(len(orders), N_SCENARIO)
        redeemed = {ln.row_id: ln for o in orders for ln in o.lines}

        # 两类陷阱绝对不准占用赠品配额
        for rid in bundle.void_row_ids + bundle.manual_row_ids:
            self.assertNotIn(rid, redeemed, f"陷阱行 {rid} 被签领占用配额")

        # 正经赠品一行不漏、数量一致
        self.assertEqual(set(redeemed), {g.row_id for g in bundle.expected_gifts})
        for g in bundle.expected_gifts:
            line = redeemed[g.row_id]
            self.assertEqual(line.batch_id, g.batch_id)
            self.assertEqual(line.sku, g.sku)
            self.assertEqual(line.qty, g.qty)

        # 余量对纸账严丝合缝（含一笔退回回补）
        for board_row in service.quota_board(bundle.paper):
            self.assertTrue(board_row["paper_match"], board_row)
        self.assertIsNotNone(ret)
        self.assertEqual(ret.qty, 1)
        self.assertTrue(all(c.ok for c in report.checks))

    def test_original_signoff_traceable_after_return(self):
        bundle = build_scenario(N_SCENARIO)
        service, orders, _ret, _report = run_scenario(bundle, do_return=False)
        order = orders[0]
        line = order.lines[0]

        # 退回前按三种入口都能查到当初那笔签领单
        self.assertIs(service.find_signoff(order_no=order.order_no), order)
        self.assertIs(service.find_signoff(receipt_id=order.receipt_id), order)
        self.assertIs(service.find_signoff(row_id=line.row_id), order)
        traced = service.trace(order_no=order.order_no)
        self.assertTrue(traced["found"])
        self.assertEqual(traced["order"]["order_no"], order.order_no)

        before_remaining = service.remaining(line.batch_id)
        ret = service.register_return(
            order.order_no, line.row_id, 1, "顾客退回赠品")
        self.assertEqual(ret.original_order_no, order.order_no)
        self.assertEqual(ret.batch_id, line.batch_id)
        self.assertEqual(service.remaining(line.batch_id), before_remaining + 1)

        traced_after = service.trace(receipt_id=order.receipt_id, row_id=line.row_id)
        self.assertTrue(traced_after["found"])
        self.assertEqual([r["return_no"] for r in traced_after["returns"]],
                         [ret.return_no])

    def test_return_more_than_signed_is_rejected(self):
        bundle = build_scenario(N_SCENARIO)
        service, orders, _r, _rep = run_scenario(bundle, do_return=False)
        order = orders[0]
        line = order.lines[0]
        with self.assertRaises(RedemptionError) as ctx:
            service.register_return(order.order_no, line.row_id, line.qty + 1)
        self.assertTrue(ctx.exception.reasons)
        # 拒绝后台账与余量不变
        self.assertEqual(len(service.returns), 0)

    def test_return_unknown_order_raises(self):
        service = RedemptionService()
        with self.assertRaises(KeyError):
            service.register_return("SL-20261211-999999", "whatever", 1)

    def test_duplicate_signoff_blocked_and_atomic(self):
        bundle = build_scenario(3)
        receipt = bundle.receipts[0]
        service = RedemptionService(paper=bundle.paper)
        cls = service.classify(receipt)
        picks = service.auto_picks(receipt, cls)
        self.assertTrue(picks)
        order = service.redeem(receipt, cls, picks)
        issued_after_first = dict(service.issued)

        with self.assertRaises(RedemptionError) as ctx:
            service.redeem(receipt, cls, picks)
        self.assertTrue(any(r.get("reason") == BLOCK_DUPLICATE
                            for r in ctx.exception.reasons))
        self.assertEqual(len(service.orders), 1)
        self.assertEqual(dict(service.issued), issued_after_first)
        self.assertEqual(order.order_no, list(service.orders)[0])

    def test_failed_order_is_atomic_no_deduction(self):
        bundle = build_scenario(2)
        receipt = bundle.receipts[0]
        service = RedemptionService(paper=bundle.paper)
        cls = service.classify(receipt)
        good = service.auto_picks(receipt, cls)[0]
        # 合法 pick + 一个指向不存在行的坏 pick：整单必须原子拒绝
        bad_missing = TellerPick(row_id="NO-SUCH-ROW", batch_id="B-TISSUE")
        with self.assertRaises(RedemptionError):
            service.redeem(receipt, cls, [good, bad_missing])
        self.assertEqual(service.orders, {})
        self.assertEqual(sum(service.issued.values()), 0)
        self.assertEqual(len(service.entries), 0)

    def test_voided_gift_looking_row_excluded_by_teller_flow(self):
        rid = "R-EDGE"
        receipt = Receipt(rid, "边界小票", [
            Row(f"{rid}-G1", "赠品:迷你纸巾(满38元赠)", 1.0, 0.0, "gift", True,
                rid, sku="SKU-TISSUE-M"),
            Row(f"{rid}-V1", "【作废】赠品:洗洁精(满99元赠)", 1.0, 0.0, "gift", True,
                rid, voided=True, sku="SKU-DISH-1000"),
        ])
        service = RedemptionService()
        cls = service.classify(receipt)
        picks = service.auto_picks(receipt, cls)
        self.assertEqual([p.row_id for p in picks], [f"{rid}-G1"])
        order = service.redeem(receipt, cls, picks)
        self.assertEqual([ln.row_id for ln in order.lines], [f"{rid}-G1"])
        self.assertEqual(service.issued["B-TISSUE"], 1)
        self.assertEqual(service.issued["B-DISH"], 0)

    def test_manual_free_row_hard_blocked_even_with_explicit_pick(self):
        rid = "R-MANUAL"
        receipt = Receipt(rid, "边界小票", [
            Row(f"{rid}-M1", "伊利纯牛奶 250ml", 3.0, 0.0, "drink", False, rid,
                waiver="MANUAL-FREE:MGR-ALICE"),
        ])
        service = RedemptionService()
        cls = service.classify(receipt)
        self.assertEqual(cls.rows[0].label, "unknown")
        pick = TellerPick(row_id=f"{rid}-M1", batch_id="B-WATER",
                          sku="SKU-WATER-550", qty=3)
        with self.assertRaises(RedemptionError) as ctx:
            service.redeem(receipt, cls, [pick])
        self.assertEqual(ctx.exception.reasons[0]["reason"], "manual_free")
        self.assertEqual(sum(service.issued.values()), 0)

    def test_quota_overflow_rejected_without_deduction(self):
        from receipt_trainer.catalog import ActivityBatch

        tiny = (ActivityBatch("B-TINY", "小配额活动", "SKU-X", "X", ("赠品",), 1),)
        rid = "R-QUOTA"
        receipt = Receipt(rid, "边界小票", [
            Row(f"{rid}-G1", "赠品:小礼品", 5.0, 0.0, "gift", True, rid,
                sku="SKU-X"),
        ])
        service = RedemptionService(batches=tiny)
        cls = service.classify(receipt)
        picks = [TellerPick(row_id=f"{rid}-G1", batch_id="B-TINY",
                            sku="SKU-X", qty=5)]
        with self.assertRaises(RedemptionError) as ctx:
            service.redeem(receipt, cls, picks)
        self.assertTrue(any(r.get("reason") == "quota_exceeded"
                            for r in ctx.exception.reasons))
        self.assertEqual(service.issued["B-TINY"], 0)


class ThroughputPressureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flows = build_flow_records(N_FLOWS)
        cls.paper = flow_paper_ledger(cls.flows)
        cls.batches = scaled_batches(cls.paper)

    def test_80k_four_core_replay_exact_paper_and_under_1_2s(self):
        self.assertEqual(len(self.flows), N_FLOWS)
        t0 = time.perf_counter()
        board, report = replay_and_display(
            self.flows, self.batches, self.paper, workers=4)
        wall = time.perf_counter() - t0

        self.assertEqual(report.total, N_FLOWS)
        self.assertEqual(report.accepted_lines
                         + sum(report.rejected_by_reason.values()), N_FLOWS)
        self.assertTrue(board["all_paper_match"],
                        msg=[b for b in board["batches"] if not b["paper_match"]])
        for batch in board["batches"]:
            self.assertEqual(batch["issued"], batch["paper_issued"])
            self.assertEqual(batch["remaining"], batch["paper_remaining"])
            self.assertEqual(
                batch["remaining"],
                batch["quota"] - batch["issued"],
            )
        self.assertLess(board["display_elapsed_seconds"], TIME_LIMIT,
                        f"显示到位耗时 {board['display_elapsed_seconds']:.3f}s 超 1.2s")
        self.assertLess(wall, TIME_LIMIT, f"端到端耗时 {wall:.3f}s 超 1.2s")
        # 四核并行应明显快于串行（机器核数足够时），且留有数量级余量
        self.assertLess(board["display_elapsed_seconds"], 1.0)

    def test_cli_subprocess_pinned_to_four_cores(self):
        """独立解释器 + taskset 四核亲和复跑演示脚本，解析机器可读结果行。"""
        demo = os.path.join(REPO_ROOT, "redemption_demo.py")
        self.assertTrue(os.path.exists(demo))
        cmd = [sys.executable, demo, "--throughput"]
        if os.path.exists("/usr/bin/taskset"):
            allowed = sorted(os.sched_getaffinity(0))
            cores = allowed[:4]
            cpulist = ",".join(str(c) for c in cores)
            cmd = ["/usr/bin/taskset", "-c", cpulist, *cmd]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                               timeout=180)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        match = re.search(r"THROUGHPUT_RESULT match=(\w+) elapsed=([0-9.]+).*ok=(\w+)",
                          proc.stdout)
        self.assertIsNotNone(match, f"未找到结果行:\n{proc.stdout[-2000:]}")
        self.assertEqual(match.group(1), "True")
        self.assertEqual(match.group(3), "True")
        elapsed = float(match.group(2))
        self.assertLess(elapsed, TIME_LIMIT, f"四核子进程耗时 {elapsed:.3f}s 超 1.2s")


class WebRedemptionWorkbenchTests(unittest.TestCase):
    def _start_server(self):
        trainer = Trainer(mode=Mode.SINGLE, receipts=SAMPLE_RECEIPTS)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(trainer))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_page_state_boundary_and_replay_endpoints(self):
        base = self._start_server()

        with urllib.request.urlopen(base + "/redemption", timeout=10) as resp:
            page = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
        for needle in ("赠品核销", "零价赠品", "作废项", "未识别行",
                       "队尾", "8 万流水", "签领单据"):
            self.assertIn(needle, page)

        with urllib.request.urlopen(base + "/api/redemption/state", timeout=30) as resp:
            state = json.loads(resp.read())
        self.assertEqual(len(state["receipts"]), N_SCENARIO)
        first = state["receipts"][0]
        self.assertIn("classification", first)
        first_row = first["rows"][0]
        self.assertIn("classification", first_row)
        self.assertEqual(set(first_row["classification"]["scores"].keys()), set(CLASSES))
        # 首屏尚未签领：内部勾稽仍应全部通过，纸账进度由看板表达
        self.assertTrue(state["reconcile"]["ok"])
        self.assertFalse(any(c["name"] == "quota_board_matches_paper_ledger"
                             for c in state["reconcile"]["checks"]))

        status, boundary = _post_json(base + "/api/redemption/boundary", {})
        self.assertEqual(status, 200)
        self.assertTrue(boundary["passed"])
        self.assertLessEqual(boundary["max_diff_swapped"], LIMIT)

        status, replay = _post_json(base + "/api/redemption/replay", {"workers": 4})
        self.assertEqual(status, 200)
        board = replay["board"]
        self.assertTrue(board["all_paper_match"])
        self.assertLess(board["display_elapsed_seconds"], TIME_LIMIT)

    def test_single_receipt_redeem_return_and_duplicate_reject(self):
        base = self._start_server()
        with urllib.request.urlopen(base + "/api/redemption/state", timeout=30) as resp:
            state = json.loads(resp.read())
        receipt_id = state["receipts"][0]["receipt_id"]

        status, redeem = _post_json(base + "/api/redemption/redeem",
                                    {"receipt_id": receipt_id})
        self.assertEqual(status, 200)
        order = redeem["order"]
        self.assertTrue(order["order_no"].startswith("SL-"))
        self.assertGreaterEqual(len(order["lines"]), 1)
        row_id = order["lines"][0]["row_id"]

        # 重复签领同一票同一行 -> 422 且带 duplicate 原因
        try:
            _post_json(base + "/api/redemption/redeem", {"receipt_id": receipt_id})
            self.fail("重复签领应当被拒绝")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 422)
            payload = json.loads(exc.read().decode("utf-8"))
            self.assertTrue(any(r.get("reason") == BLOCK_DUPLICATE
                                for r in payload["reasons"]))

        status, ret = _post_json(base + "/api/redemption/return",
                                 {"order_no": order["order_no"], "row_id": row_id,
                                  "qty": 1, "reason": "Web 退回演练"})
        self.assertEqual(status, 200)
        self.assertTrue(ret["return"]["return_no"].startswith("TH-"))
        # 只签了一单：内部勾稽必须全过；仅“与全量纸账比对”一项允许暂不平
        failed = [c["name"] for c in ret["reconcile"]["checks"] if not c["ok"]]
        self.assertEqual(failed, ["quota_board_matches_paper_ledger"])

        status, traced = _post_json(base + "/api/redemption/trace",
                                    {"order_no": order["order_no"]})
        self.assertEqual(status, 200)
        self.assertTrue(traced["found"])
        self.assertEqual(traced["order"]["order_no"], order["order_no"])

    def test_auto_all_golden_path_matches_paper_and_return(self):
        base = self._start_server()
        status, result = _post_json(base + "/api/redemption/auto-all", {})
        self.assertEqual(status, 200)
        self.assertEqual(result["orders"], N_SCENARIO)
        self.assertTrue(result["reconcile"]["ok"], msg=result["reconcile"]["mismatches"])
        self.assertTrue(all(b["paper_match"] for b in result["board"]))

        with urllib.request.urlopen(base + "/api/redemption/state", timeout=30) as resp:
            state = json.loads(resp.read())
        self.assertEqual(len(state["orders"]), N_SCENARIO)
        first_order = state["orders"][0]
        row_id = first_order["lines"][0]["row_id"]

        status, ret = _post_json(base + "/api/redemption/return",
                                 {"order_no": first_order["order_no"], "row_id": row_id,
                                  "qty": 1})
        self.assertEqual(status, 200)
        self.assertTrue(ret["reconcile"]["ok"], msg=ret["reconcile"]["mismatches"])

        with urllib.request.urlopen(base + "/api/redemption/state", timeout=30) as resp:
            state2 = json.loads(resp.read())
        self.assertEqual(len(state2["returns"]), 1)
        self.assertTrue(state2["reconcile"]["ok"])
        self.assertTrue(all(b["paper_match"] for b in state2["board"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
