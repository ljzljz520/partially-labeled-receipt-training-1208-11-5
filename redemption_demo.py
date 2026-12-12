#!/usr/bin/env python3
"""赠品核销业务全链路核验脚本（纯标准库）。

用法：
  python3 redemption_demo.py                # 跑全部核验
  python3 redemption_demo.py --boundary     # 仅多进程队尾对调边界
  python3 redemption_demo.py --scenario     # 仅 30 单买赠过堂 + 退回追溯
  python3 redemption_demo.py --throughput   # 仅 8 万流水四核回放（含 1.2s 限时）
  python3 redemption_demo.py --json         # 机器可读 JSON 报告

退出码 0 表示所有硬性指标通过。
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from receipt_trainer.catalog import (
    build_flow_records,
    build_scenario,
    flow_paper_ledger,
    scaled_batches,
)
from receipt_trainer.infer_pool import verify_tail_swap
from receipt_trainer.redemption import run_scenario
from receipt_trainer.throughput import replay_and_display

TIME_LIMIT_SECONDS = 1.2
SCORE_TOLERANCE = 0.0002
FLOW_COUNT = 80_000
SCENARIO_N = 30


def check_boundary() -> dict:
    bundle = build_scenario(SCENARIO_N)
    report = verify_tail_swap(bundle.receipts, threshold=SCORE_TOLERANCE)
    result = report.summary()
    result["ok"] = report.passed
    print("[边界] 两进程队尾票对调重跑 vs 单票独立参考值")
    print(f"  票/行: {report.n_receipts}/{report.n_rows}  "
          f"队尾A={report.tail_a}  队尾B={report.tail_b}")
    print(f"  正常批最大偏差={report.max_diff_normal:.3e}  "
          f"对调后最大偏差={report.max_diff_swapped:.3e}  "
          f"位置前后最大偏差={report.max_diff_position:.3e}  "
          f"阈值={SCORE_TOLERANCE}")
    print(f"  结果: {'PASS' if report.passed else 'FAIL'}")
    return result


def check_scenario() -> dict:
    bundle = build_scenario(SCENARIO_N)
    service, orders, ret, report = run_scenario(bundle, do_return=True)

    # 硬性业务断言：作废行/人工免单行不得出现在任何签领单上
    redeemed_row_ids = {ln.row_id for o in orders for ln in o.lines}
    void_leak = [rid for rid in bundle.void_row_ids if rid in redeemed_row_ids]
    manual_leak = [rid for rid in bundle.manual_row_ids if rid in redeemed_row_ids]

    expected_row_ids = {g.row_id for g in bundle.expected_gifts}
    missing = sorted(expected_row_ids - redeemed_row_ids)
    extra = sorted(redeemed_row_ids - expected_row_ids)

    trace = service.trace(order_no=ret.original_order_no) if ret else {"found": False}
    board = service.quota_board(bundle.paper)
    paper_ok = all(b.get("paper_match") for b in board)
    ok = (
        report.ok and not void_leak and not manual_leak
        and not missing and not extra and trace.get("found")
        and ret is not None and paper_ok and len(orders) == SCENARIO_N
    )

    print(f"[场景] {SCENARIO_N} 单买赠：正经赠品 {len(bundle.expected_gifts)} 行，"
          f"注入作废 {len(bundle.void_row_ids)} 行、人工免单 {len(bundle.manual_row_ids)} 行、"
          f"未识别 {len(bundle.unknown_row_ids)} 行")
    print(f"  生成签领单 {len(orders)} 张，签领行 {len(redeemed_row_ids)} 行；"
          f"作废占用={len(void_leak)}，人工免单占用={len(manual_leak)}，"
          f"漏签={len(missing)}，多签={len(extra)}")
    print(f"  退回单 {ret.return_no} 关联原签领单 {ret.original_order_no}（原单可查={trace.get('found')}）")
    print(f"  四方对账: {'PASS' if report.ok else 'FAIL'}；纸账余量逐批一致: {'PASS' if paper_ok else 'FAIL'}")
    for b in board:
        print(f"    {b['batch_id']}: 配额 {b['quota']} 已签 {b['issued']} "
              f"退回 {b['returned']} 余量 {b['remaining']} 纸账余量 {b['paper_remaining']}")
    print(f"  结果: {'PASS' if ok else 'FAIL'}")
    return {
        "ok": ok,
        "orders": len(orders),
        "signed_rows": len(redeemed_row_ids),
        "void_leak": void_leak,
        "manual_leak": manual_leak,
        "missing": missing,
        "extra": extra,
        "return_no": ret.return_no if ret else None,
        "original_order_no": ret.original_order_no if ret else None,
        "original_traceable": bool(trace.get("found")),
        "reconcile_ok": report.ok,
        "paper_ok": paper_ok,
        "board": board,
    }


def check_throughput(workers: int = 4) -> dict:
    t_gen = time.perf_counter()
    flows = build_flow_records(FLOW_COUNT)
    paper = flow_paper_ledger(flows)
    batches = scaled_batches(paper)
    gen_seconds = time.perf_counter() - t_gen

    board, report = replay_and_display(flows, batches, paper, workers=workers)
    elapsed = board["display_elapsed_seconds"]
    ok = board["all_paper_match"] and elapsed <= TIME_LIMIT_SECONDS and report.total == FLOW_COUNT

    print(f"[压测] 回放 {report.total} 条核销流水 / {workers} 进程，"
          f"生成数据 {gen_seconds:.3f}s（不计入显示限时）")
    print(f"  回放聚合 {report.elapsed:.3f}s，算出余量并序列化显示 {elapsed:.3f}s "
          f"（限时 {TIME_LIMIT_SECONDS}s）")
    print(f"  受理 {board['accepted_lines']} 行，拒绝 {board['rejected_total']} 行 "
          f"{board['rejected_by_reason']}")
    for b in board["batches"]:
        print(f"    {b['batch_id']}: 核销 {b['issued']} == 纸账 {b['paper_issued']}；"
              f"余量 {b['remaining']} == 纸账 {b['paper_remaining']} "
              f"{'✓' if b['paper_match'] else '✗'}")
    print(f"  结果: {'PASS' if ok else 'FAIL'}")
    print(f"THROUGHPUT_RESULT match={board['all_paper_match']} elapsed={elapsed:.4f} "
          f"limit={TIME_LIMIT_SECONDS} workers={workers} ok={ok}")
    return {
        "ok": ok,
        "flows": report.total,
        "workers": workers,
        "elapsed": elapsed,
        "replay_elapsed": report.elapsed,
        "within_time_limit": elapsed <= TIME_LIMIT_SECONDS,
        "paper_match": board["all_paper_match"],
        "accepted_lines": board["accepted_lines"],
        "rejected_by_reason": board["rejected_by_reason"],
        "batches": board["batches"],
    }


def _run_checks(args: argparse.Namespace) -> dict:
    run_all = not (args.boundary or args.scenario or args.throughput)
    results: dict = {}
    if run_all or args.boundary:
        results["boundary"] = check_boundary()
    if run_all or args.scenario:
        results["scenario"] = check_scenario()
    if run_all or args.throughput:
        results["throughput"] = check_throughput(args.workers)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="赠品核销业务全链路核验")
    parser.add_argument("--boundary", action="store_true", help="只跑多进程边界核验")
    parser.add_argument("--scenario", action="store_true", help="只跑 30 单场景")
    parser.add_argument("--throughput", action="store_true", help="只跑 8 万流水压测")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", action="store_true", help="输出纯 JSON 报告")
    args = parser.parse_args(argv)

    if args.json:
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            results = _run_checks(args)
        print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
    else:
        results = _run_checks(args)
        ok = all(v.get("ok", True) for v in results.values())
        print("\n=== 总体:", "ALL PASS" if ok else "HAS FAILURE", "===")

    ok = all(v.get("ok", True) for v in results.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
