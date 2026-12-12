"""门店柜员赠品核销工作台（stdlib http.server 页面与 API 编排）。

页面 /redemption 把“模型三分类 -> 柜员拣货对批次 -> 签领扣减 -> 退回追溯
-> 纸账对账 -> 8 万流水四核回放”整条流程暴露给柜员/验收人员。
"""

from __future__ import annotations

import json
from typing import Optional

from .catalog import (
    ACTIVITY_BATCHES,
    build_flow_records,
    build_scenario,
    flow_paper_ledger,
    scaled_batches,
)
from .infer_pool import verify_tail_swap
from .redemption import (
    RedemptionService,
    TellerPick,
)
from .throughput import replay_and_display


_REDEMPTION_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>门店柜员 · 小票赠品核销台</title>
<style>
  body { font-family: "PingFang SC", "Microsoft YaHei", sans-serif; margin: 22px; color: #1f2937; }
  h1 { font-size: 20px; margin-bottom: 4px; }
  h2 { font-size: 16px; margin: 22px 0 8px; }
  a { color: #2563eb; }
  .toolbar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin: 12px 0; }
  button { padding: 6px 14px; border: 1px solid #888; border-radius: 6px; background: #f5f5f5; cursor: pointer; font-size: 13px; }
  button.primary { background: #2563eb; color: #fff; border-color: #2563eb; }
  button.green { background: #16a34a; color: #fff; border-color: #16a34a; }
  button.warn { background: #d97706; color: #fff; border-color: #d97706; }
  button.small { padding: 2px 8px; font-size: 12px; }
  input { padding: 5px 8px; border: 1px solid #aaa; border-radius: 6px; width: 170px; }
  .legend { display: flex; gap: 16px; margin: 8px 0 14px; font-size: 13px; flex-wrap: wrap; }
  .chip { display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; margin-bottom: 10px; }
  th, td { border: 1px solid #ddd; padding: 5px 8px; text-align: left; vertical-align: top; }
  tr.gift_zero { background: #d9f2d9; }
  tr.void { background: #f3d4d4; }
  tr.unknown { background: #fff3cd; }
  tr.normal { background: #e8f1fd; }
  .tag { font-size: 11px; padding: 1px 7px; border-radius: 10px; color: #fff; white-space: nowrap; }
  .tag.gift_zero { background: #15803d; }
  .tag.void { background: #b91c1c; }
  .tag.unknown { background: #b45309; }
  .tag.normal { background: #1d4ed8; }
  .card { border: 1px solid #ccc; border-radius: 10px; padding: 10px 12px; margin-bottom: 12px; }
  .card h3 { margin: 2px 0 8px; font-size: 14px; }
  .muted { color: #6b7280; font-size: 12px; }
  #msg { font-size: 13px; color: #b91c1c; white-space: pre-wrap; }
  .ok { color: #15803d; font-weight: bold; }
  .bad { color: #b91c1c; font-weight: bold; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }
  .scores { font-variant-numeric: tabular-nums; font-size: 12px; }
  .digest { font-family: monospace; font-size: 11px; color: #6b7280; }
  @media (max-width: 1100px) { .grid2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<h1>门店柜员 · 按小票核销赠品</h1>
<div class="muted">流程：模型把每行切成 <b>零价赠品 / 作废项 / 未识别行</b> 三类 → 仅正经赠品可动库存 → 柜员挑实物、对上活动批次 → 签领扣减 → 退回可查原单。<a href="/">← 回到训练台</a></div>

<div class="toolbar">
  <button class="primary" onclick="loadState()">刷新分类与台账</button>
  <button onclick="runBoundary()">多进程队尾票对调核验（2 进程）</button>
  <button class="green" onclick="autoAll()">30 单全部自动拣货签领</button>
  <button class="warn" onclick="runReplay()">8 万流水 · 四核回放</button>
  <span id="msg"></span>
</div>

<div class="legend">
  <span><span class="chip" style="background:#d9f2d9;border:1px solid #15803d"></span>零价赠品（可签领）</span>
  <span><span class="chip" style="background:#f3d4d4;border:1px solid #b91c1c"></span>作废项（绝不占配额）</span>
  <span><span class="chip" style="background:#fff3cd;border:1px solid #b45309"></span>未识别行 / 人工免单（绝不占配额）</span>
  <span><span class="chip" style="background:#e8f1fd;border:1px solid #1d4ed8"></span>正常标价行</span>
</div>

<div id="boundary-box"></div>
<div id="replay-box"></div>

<h2>活动余量（对纸账）</h2>
<div id="board"></div>

<div class="grid2">
  <div>
    <h2>30 单买赠记录 · 三分类与签领</h2>
    <div id="receipts"></div>
  </div>
  <div>
    <h2>签领单据（退回追溯入口）</h2>
    <div class="toolbar" style="margin:4px 0">
      <input id="trace-key" placeholder="签领单号 / 票号 / 行号">
      <button class="small" onclick="trace()">查原单</button>
    </div>
    <div id="trace-box"></div>
    <div id="orders"></div>
    <h2>退回登记</h2>
    <div class="toolbar" style="margin:4px 0">
      <input id="ret-order" placeholder="原签领单号 SL-...">
      <input id="ret-row" placeholder="行号 R30-001-G1" style="width:150px">
      <input id="ret-qty" type="number" value="1" min="1" style="width:70px">
      <button class="warn" onclick="doReturn()">登记退回</button>
    </div>
    <div id="returns"></div>
    <h2>对账结果</h2>
    <div id="reconcile"></div>
  </div>
</div>

<script>
async function api(path, body) {
  const opt = body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {};
  const r = await fetch(path, opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const reasons = (data.reasons||[]).map(x => (x.row_id||'') + ' ' + x.reason + (x.detail?(' '+x.detail):'')).join('\\n');
    document.getElementById('msg').textContent = (data.error || ('请求失败 ' + r.status)) + (reasons ? '\\n' + reasons : '');
    return null;
  }
  document.getElementById('msg').textContent = '';
  return data;
}
function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function scoreCell(sc){
  return '<td class="scores">' + ['gift_zero','void','unknown'].map(k =>
    k.slice(0,4) + ' ' + (sc[k]==null?'-':sc[k].toFixed(4))).join('<br>') + '</td>';
}
function rowClass(r, cl){
  if (r.voided || cl.label === 'void') return 'void';
  if (r.waiver || cl.label === 'unknown') return 'unknown';
  if (cl.label === 'gift_zero' && r.price === 0) return 'gift_zero';
  return 'normal';
}
function rowTag(cl, r){
  if (r.voided || cl.label === 'void') return '<span class="tag void">作废项</span>';
  if (r.waiver) return '<span class="tag unknown">人工免单</span>';
  if (cl.label === 'gift_zero') return '<span class="tag gift_zero">零价赠品</span>';
  if (cl.label === 'unknown') return '<span class="tag unknown">未识别行</span>';
  return '<span class="tag normal">正常行</span>';
}
function priceText(r){ return r.price === null ? '—（缺失）' : Number(r.price).toFixed(2); }

async function loadState(){
  const s = await api('/api/redemption/state');
  if (!s) return;
  renderBoard(s.board);
  renderReceipts(s.receipts);
  renderOrders(s.orders);
  renderReturns(s.returns);
  renderReconcile(s.reconcile);
}
function boardMatchCell(b){
  if (b.paper_match) return '<span class="ok">严丝合缝</span>';
  if (b.issued <= (b.paper_issued||0)) return '<span class="muted">签领中 '+b.issued+'/'+b.paper_issued+'</span>';
  return '<span class="bad">不符</span>';
}
function renderBoard(board){
  const allMatch = board.every(b => b.paper_match);
  const totalIssued = board.reduce((a,b)=>a+b.issued,0);
  const totalPaper = board.reduce((a,b)=>a+(b.paper_issued||0),0);
  const progress = allMatch
    ? '<span class="ok">纸账平账：已签 '+totalIssued+' 件与纸账 '+totalPaper+' 件严丝合缝</span>'
    : '<span class="muted">纸账进度：已签 '+totalIssued+' / 纸账应签 '+totalPaper+' 件；30 单全部签领后自动平账</span>';
  document.getElementById('board').innerHTML = '<div style="margin:4px 0 8px">'+progress+'</div>'
    + '<table><tr><th>批次</th><th>活动</th><th>SKU</th><th>配额</th><th>已签领</th><th>已退回</th><th>活动余量</th><th>纸账余量</th><th>对账</th></tr>'
    + board.map(b => `<tr><td>${b.batch_id}</td><td>${esc(b.activity)}</td><td>${b.sku}</td>
      <td>${b.quota}</td><td>${b.issued}</td><td>${b.returned}</td><td><b>${b.remaining}</b></td>
      <td>${b.paper_remaining ?? '-'}</td>
      <td>${boardMatchCell(b)}</td></tr>`).join('')
    + '</table>';
}
function renderReceipts(receipts){
  document.getElementById('receipts').innerHTML = receipts.map(rc => `
    <div class="card">
      <h3>${rc.receipt_id} · ${esc(rc.title)} <span class="muted">${rc.biz_date||''}</span>
        <button class="small green" style="float:right" onclick="redeemOne('${rc.receipt_id}')">本票自动拣货签领</button>
      </h3>
      <table>
        <tr><th>行号</th><th>商品</th><th>数量</th><th>票面价</th><th>分类</th><th>三类得分</th></tr>
        ${rc.rows.map(r => { const cl = r.classification; return `
          <tr class="${rowClass(r, cl)}">
            <td>${r.row_id}</td><td>${esc(r.name)}${r.waiver?(' <span class="digest">'+esc(r.waiver)+'</span>'):''}</td>
            <td>${r.qty}</td><td>${priceText(r)}</td><td>${rowTag(cl,r)} <span class="muted">${cl.confidence.toFixed(3)}</span></td>
            ${scoreCell(cl.scores)}
          </tr>`; }).join('')}
      </table>
    </div>`).join('');
}
function orderRows(o){
  return o.lines.map(l => `<tr><td>${l.row_id}</td><td>${esc(l.name)}</td><td>${l.batch_id}</td><td>${l.sku}</td><td>${l.qty}</td>
    <td><button class="small warn" onclick="quickReturn('${o.order_no}','${l.row_id}')">退回1件</button></td></tr>`).join('');
}
function renderOrders(orders){
  document.getElementById('orders').innerHTML = orders.length ? ('<table><tr><th>签领单号</th><th>票号</th><th>柜员</th><th>分类指纹</th><th>明细</th></tr>'
    + orders.map(o => `<tr><td><b>${o.order_no}</b></td><td>${o.receipt_id}</td><td>${esc(o.teller)}</td>
      <td class="digest" title="当次分类结果 sha256">${o.classification_digest.slice(0,16)}…</td>
      <td><table style="margin:0">${orderRows(o)}</table></td></tr>`).join('') + '</table>')
    : '<div class="muted">尚无签领单（先点“30 单全部自动拣货签领”或某票的签领按钮）。</div>';
}
function renderReturns(returns){
  document.getElementById('returns').innerHTML = returns.length ? ('<table><tr><th>退回单号</th><th>原签领单</th><th>行号</th><th>批次</th><th>数量</th><th>日期</th><th>原因</th></tr>'
    + returns.map(r => `<tr><td>${r.return_no}</td><td><a href="#" onclick="fillTrace('${r.original_order_no}');return false">${r.original_order_no}</a></td>
      <td>${r.row_id}</td><td>${r.batch_id}</td><td>${r.qty}</td><td>${r.return_date}</td><td>${esc(r.reason)}</td></tr>`).join('') + '</table>')
    : '<div class="muted">尚无退回记录。</div>';
}
function renderReconcile(rep){
  if (!rep) return;
  document.getElementById('reconcile').innerHTML =
    '<div class="' + (rep.ok ? 'ok' : 'bad') + '">' + (rep.ok ? '内部勾稽通过：签领单 ↔ 同次分类结果 ↔ 台账分录 ↔ 退回记录 全部一致（与纸账的核对见上方余量看板）' : '对账存在差异') + '</div>'
    + '<table>' + rep.checks.map(c => `<tr><td>${c.ok?'✓':'✗'}</td><td>${esc(c.name)}</td><td class="muted">${esc(c.detail)}</td></tr>`).join('') + '</table>';
}
async function redeemOne(rid){
  const o = await api('/api/redemption/redeem', {receipt_id: rid});
  if (o) { document.getElementById('msg').textContent = '已生成签领单 ' + o.order_no + '，扣减 ' + o.total_qty + ' 件'; loadState(); }
}
async function autoAll(){
  const r = await api('/api/redemption/auto-all', {});
  if (r) { document.getElementById('msg').textContent = `已签领 ${r.orders} 单，共 ${r.total_lines} 行 / ${r.total_qty} 件；对账 ${r.reconcile.ok?'通过':'失败'}`; loadState(); }
}
async function doReturn(){
  const body = {order_no: document.getElementById('ret-order').value.trim(),
    row_id: document.getElementById('ret-row').value.trim(),
    qty: parseInt(document.getElementById('ret-qty').value,10) || 1};
  const r = await api('/api/redemption/return', body);
  if (r) { document.getElementById('msg').textContent = '退回单 ' + r.return_no + ' 已回补批次余量，原单 ' + r.original_order_no + ' 可查'; loadState(); }
}
function quickReturn(no, row){
  document.getElementById('ret-order').value = no;
  document.getElementById('ret-row').value = row;
  document.getElementById('ret-qty').value = 1;
  doReturn();
}
async function trace(){
  const key = document.getElementById('trace-key').value.trim();
  const body = /^SL-/.test(key) ? {order_no: key} : (/^R30-/.test(key) ? {receipt_id: key} : {row_id: key});
  const r = await api('/api/redemption/trace', body);
  const box = document.getElementById('trace-box');
  if (!r) return;
  if (!r.found) { box.innerHTML = '<div class="bad">查无原签领单：' + esc(key) + '</div>'; return; }
  const o = r.order;
  box.innerHTML = '<div class="card"><b>查到原签领单 ' + o.order_no + '</b>（票号 ' + o.receipt_id + '，分类指纹 ' + o.classification_digest.slice(0,24) + '…）'
    + '<table><tr><th>行号</th><th>商品</th><th>批次</th><th>数量</th><th>分类得分(gift/void/unk)</th></tr>'
    + o.lines.map(l => `<tr><td>${l.row_id}</td><td>${esc(l.name)}</td><td>${l.batch_id}</td><td>${l.qty}</td>
      <td class="scores">${l.scores.gift_zero.toFixed(4)} / ${l.scores.void.toFixed(4)} / ${l.scores.unknown.toFixed(4)}</td></tr>`).join('')
    + '</table><div class="muted">关联退回：' + (r.returns.length ? r.returns.map(x=>x.return_no+'('+x.qty+'件)').join(', ') : '无') + '</div></div>';
}
function fillTrace(no){ document.getElementById('trace-key').value = no; trace(); }

async function runBoundary(){
  const box = document.getElementById('boundary-box');
  box.innerHTML = '<div class="muted">两个进程队尾票对调重跑中…</div>';
  const r = await api('/api/redemption/boundary', {});
  if (!r) { box.innerHTML=''; return; }
  box.innerHTML = '<div class="card"><b>多进程边界核验</b>：'
    + (r.passed ? '<span class="ok">通过</span>' : '<span class="bad">未通过</span>')
    + `　对比 ${r.n_receipts} 票 / ${r.n_rows} 行，阈值 ${r.threshold}`
    + `<table style="margin-top:6px"><tr><th>队尾A</th><th>队尾B</th><th>对调后最大偏差</th><th>正常批最大偏差</th><th>位置前后最大偏差</th></tr>`
    + `<tr><td>${r.tail_a}</td><td>${r.tail_b}</td><td>${r.max_diff_swapped}</td><td>${r.max_diff_normal}</td><td>${r.max_diff_position}</td></tr></table></div>`;
}
async function runReplay(){
  const box = document.getElementById('replay-box');
  box.innerHTML = '<div class="muted">四核回放 80000 条流水…</div>';
  const r = await api('/api/redemption/replay', {workers: 4});
  if (!r) { box.innerHTML=''; return; }
  const b = r.board;
  box.innerHTML = '<div class="card"><b>8 万流水四核回放</b>：'
    + (b.all_paper_match ? '<span class="ok">活动余量与纸账严丝合缝</span>' : '<span class="bad">纸账不符</span>')
    + `　显示到位耗时 <b>${b.display_elapsed_seconds.toFixed(3)}s</b>（要求 ≤ 1.2s），进程 ${b.workers}，`
    + `受理 ${b.accepted_lines} 行，拒绝 ${b.rejected_total} 行（${esc(JSON.stringify(b.rejected_by_reason))}）`
    + '<table style="margin-top:6px"><tr><th>批次</th><th>配额</th><th>模型核销</th><th>余量</th><th>纸账核销</th><th>纸账余量</th><th>对账</th></tr>'
    + b.batches.map(x => `<tr><td>${x.batch_id}</td><td>${x.quota}</td><td>${x.issued}</td><td><b>${x.remaining}</b></td><td>${x.paper_issued}</td><td>${x.paper_remaining}</td>`
      + `<td>${x.paper_match?'<span class="ok">✓</span>':'<span class="bad">✗</span>'}</td></tr>`).join('')
    + '</table></div>';
}
loadState();
</script>
</body>
</html>"""


class RedemptionWorkbench:
    """Web 层编排：持有 30 单场景服务与 8 万流水缓存。"""

    def __init__(self) -> None:
        self.bundle = build_scenario(30)
        self.service = RedemptionService(paper=self.bundle.paper)
        self._flows = None
        self._flow_paper = None
        self._flow_batches = None

    # ----- 状态总览 -------------------------------------------------------

    def overview(self) -> dict:
        for receipt in self.bundle.receipts:
            if receipt.receipt_id not in self.service.classifications:
                self.service.classify(receipt)
        receipts = []
        for rc in self.bundle.receipts:
            cls = self.service.classifications[rc.receipt_id]
            cls_by_row = {c.row_id: c for c in cls.rows}
            rows_payload = []
            for row in rc.rows:
                row_payload = row.to_dict()
                row_payload["classification"] = cls_by_row[row.row_id].to_dict()
                rows_payload.append(row_payload)
            receipts.append({
                "receipt_id": rc.receipt_id,
                "title": rc.title,
                "biz_date": rc.biz_date,
                "classification_digest": cls.digest(),
                "classification": cls.to_dict(),
                "rows": rows_payload,
            })
        return {
            "receipts": receipts,
            "board": self.service.quota_board(self.bundle.paper),
            "orders": [o.to_dict() for o in self.service.orders.values()],
            "returns": [r.to_dict() for r in self.service.returns.values()],
            # 状态面板只展示服务内部四方勾稽；纸账是否平账看 board 的 paper_match 进度
            "reconcile": self.service.reconcile(include_paper=False).to_dict(),
            "injected": {
                "void_row_ids": self.bundle.void_row_ids,
                "manual_row_ids": self.bundle.manual_row_ids,
                "unknown_row_ids": self.bundle.unknown_row_ids,
                "expected_gift_count": len(self.bundle.expected_gifts),
            },
        }

    # ----- 多进程边界 -----------------------------------------------------

    def boundary(self) -> dict:
        report = verify_tail_swap(self.bundle.receipts)
        return report.summary()

    # ----- 签领 / 退回 / 追溯 --------------------------------------------

    def redeem_receipt(self, receipt_id: str, picks: Optional[list[dict]] = None) -> dict:
        receipt = self.bundle.receipt_by_id(receipt_id)
        cls = self.service.classifications.get(receipt_id) or self.service.classify(receipt)
        if picks:
            teller_picks = [
                TellerPick(
                    row_id=p["row_id"], batch_id=p["batch_id"], sku=p.get("sku"),
                    qty=p.get("qty"), teller=p.get("teller", "柜员-王芳"),
                )
                for p in picks
            ]
        else:
            teller_picks = self.service.auto_picks(receipt, cls)
        order = self.service.redeem(receipt, cls, teller_picks)
        return {"order": order.to_dict(),
                "reconcile": self.service.reconcile(self.bundle.paper).to_dict()}

    def auto_redeem_all(self) -> dict:
        count = 0
        total_lines = 0
        total_qty = 0
        for receipt in self.bundle.receipts:
            cls = self.service.classify(receipt)
            picks = self.service.auto_picks(receipt, cls)
            if picks:
                order = self.service.redeem(receipt, cls, picks)
                count += 1
                total_lines += len(order.lines)
                total_qty += order.total_qty
        report = self.service.reconcile(self.bundle.paper)
        return {"orders": count, "total_lines": total_lines, "total_qty": total_qty,
                "reconcile": report.to_dict(),
                "board": self.service.quota_board(self.bundle.paper)}

    def register_return(self, order_no: str, row_id: str, qty: int, reason: str = "赠品退回") -> dict:
        ret = self.service.register_return(order_no, row_id, qty, reason)
        order = self.service.get_order(order_no)
        line = order.line_for_row(row_id)
        self.bundle.paper.returned[line.batch_id] += qty
        return {"return": ret.to_dict(),
                "reconcile": self.service.reconcile(self.bundle.paper).to_dict(),
                "board": self.service.quota_board(self.bundle.paper)}

    def trace(self, query: dict) -> dict:
        return self.service.trace(
            order_no=query.get("order_no"), receipt_id=query.get("receipt_id"),
            row_id=query.get("row_id"),
        )

    # ----- 8 万流水回放 ---------------------------------------------------

    def replay(self, workers: int = 4) -> dict:
        if self._flows is None:
            self._flows = build_flow_records(80_000)
            self._flow_paper = flow_paper_ledger(self._flows)
            self._flow_batches = scaled_batches(self._flow_paper)
        board, report = replay_and_display(
            self._flows, self._flow_batches, self._flow_paper, workers=max(1, int(workers)),
        )
        board["report"] = {
            "elapsed": report.elapsed,
            "chunks": report.chunks,
            "accepted_lines": report.accepted_lines,
            "rejected_by_reason": report.rejected_by_reason,
        }
        return {"board": board}


def redemption_page() -> bytes:
    return _REDEMPTION_PAGE.encode("utf-8")


def dumps_json(payload) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")
