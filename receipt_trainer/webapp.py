"""本地浏览器可视化界面（stdlib http.server，无需 tkinter/numpy）。

颜色约定：
* 琥珀色  —— 票面没打标签的行（UNLABELED，价格缺失）
* 绿色    —— 票面实实在在印了 0 元的赠品行（LABELED，price=0.00）
* 浅蓝色  —— 正常标价行（LABELED，price>0）
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .data import SAMPLE_RECEIPTS, synthetic_unlabeled_rows
from .trainer import Mode, Trainer
from .redemption_web import RedemptionWorkbench, redemption_page

_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>小票部分行标价训练台</title>
<style>
  body { font-family: "PingFang SC", "Microsoft YaHei", sans-serif; margin: 24px; color: #222; }
  h1 { font-size: 20px; }
  .toolbar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin: 14px 0; }
  button { padding: 6px 14px; border: 1px solid #888; border-radius: 6px; background: #f5f5f5; cursor: pointer; }
  button.primary { background: #2563eb; color: #fff; border-color: #2563eb; }
  button.on { background: #16a34a; color: #fff; border-color: #16a34a; }
  input { padding: 5px 8px; border: 1px solid #aaa; border-radius: 6px; width: 90px; }
  .legend { display: flex; gap: 16px; margin: 10px 0 18px; font-size: 13px; align-items: center; }
  .chip { display: inline-block; width: 16px; height: 16px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }
  .seat { border: 1px solid #ccc; border-radius: 10px; padding: 14px; margin-bottom: 18px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { border: 1px solid #ddd; padding: 6px 8px; text-align: left; }
  tr.unlabeled { background: #fff3cd; }            /* 琥珀：没打标签 */
  tr.gift-zero { background: #d9f2d9; }            /* 绿：实印 0 元赠品 */
  tr.labeled    { background: #e8f1fd; }           /* 蓝：正常标价 */
  .tag { font-size: 11px; padding: 1px 7px; border-radius: 10px; }
  .tag.u { background: #b45309; color: #fff; }
  .tag.g { background: #15803d; color: #fff; }
  .tag.l { background: #1d4ed8; color: #fff; }
  .loss { font-size: 12px; color: #555; margin-top: 8px; }
  #msg { color: #b91c1c; font-size: 13px; }
</style>
</head>
<body>
<h1>小票部分行标价 · 半监督训练台</h1>

<div class="toolbar">
  <span>训练模式：</span>
  <button id="btn-single" onclick="setMode('single')">单席</button>
  <button id="btn-dual" onclick="setMode('dual')">双席</button>
  <span style="margin-left:18px">批次：</span>
  <input id="batches" type="number" value="1" min="1" max="1000">
  <button class="primary" onclick="runTrain()">跑更新</button>
  <button onclick="addPool()">混入 60 行未标注数据</button>
  <button onclick="refresh()">刷新</button>
  <a href="/redemption" style="padding:6px 14px;border:1px solid #16a34a;border-radius:6px;background:#16a34a;color:#fff;text-decoration:none;font-size:13px">门店赠品核销工作台 →</a>
  <span id="msg"></span>
</div>

<div class="legend">
  <span><span class="chip" style="background:#fff3cd;border:1px solid #b45309"></span>没打标签的行（UNLABELED，价格缺失）</span>
  <span><span class="chip" style="background:#d9f2d9;border:1px solid #15803d"></span>实印 0 元赠品行（LABELED，price=0.00）</span>
  <span><span class="chip" style="background:#e8f1fd;border:1px solid #1d4ed8"></span>正常标价行</span>
</div>

<div id="root"></div>

<script>
async function api(path, body) {
  const opt = body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {};
  const r = await fetch(path, opt);
  if (!r.ok) { document.getElementById('msg').textContent = '请求失败: ' + r.status; return null; }
  document.getElementById('msg').textContent = '';
  return r.json();
}

function rowClass(r) {
  if (r.status === 'unlabeled') return 'unlabeled';
  if (r.is_gift && r.price === 0) return 'gift-zero';
  return 'labeled';
}
function rowTag(r) {
  if (r.status === 'unlabeled') return '<span class="tag u">未标价</span>';
  if (r.is_gift && r.price === 0) return '<span class="tag g">实印0元</span>';
  return '<span class="tag l">已标价</span>';
}
function priceText(r) {
  return r.price === null ? '—（缺失）' : r.price.toFixed(2);
}

async function refresh() {
  const s = await api('/api/state');
  if (!s) return;
  document.getElementById('btn-single').className = s.mode === 'single' ? 'on' : '';
  document.getElementById('btn-dual').className = s.mode === 'dual' ? 'on' : '';
  const root = document.getElementById('root');
  root.innerHTML = s.seats.map(seat => `
    <div class="seat">
      <h3 style="margin:4px 0">${seat.seat_id}（${seat.rows.length} 行）</h3>
      <table>
        <tr><th>行号</th><th>商品</th><th>数量</th><th>票面价</th><th>状态</th><th>模型得分</th><th>操作</th></tr>
        ${seat.rows.map(r => `
          <tr class="${rowClass(r)}">
            <td>${r.row_id}</td><td>${r.name}</td><td>${r.qty}</td>
            <td>${priceText(r)}</td><td>${rowTag(r)}</td>
            <td>${r.score.toFixed(4)}</td>
            <td>
              <button onclick="annotate('${r.row_id}', null)">改为未标价</button>
              <button onclick="annotate('${r.row_id}', 0)">标为 0 元</button>
            </td>
          </tr>`).join('')}
      </table>
      <div class="loss">
        上一步：监督损失 ${seat.last_loss.labeled_loss?.toFixed(5) ?? '-'}，
        一致性损失 ${seat.last_loss.consistency_loss?.toFixed(5) ?? '-'}
        （有标签 ${seat.last_loss.n_labeled ?? 0} 行 / 未标注 ${seat.last_loss.n_unlabeled ?? 0} 行）
      </div>
    </div>`).join('');
}

async function setMode(m) { await api('/api/mode', {mode: m}); refresh(); }
async function runTrain() {
  const n = parseInt(document.getElementById('batches').value, 10) || 1;
  await api('/api/train', {batches: n}); refresh();
}
async function addPool() { await api('/api/pool', {n: 60}); refresh(); }
async function annotate(id, price) { await api('/api/annotate', {row_id: id, price}); refresh(); }
refresh();
</script>
</body>
</html>"""


def build_trainer() -> Trainer:
    return Trainer(mode=Mode.SINGLE, receipts=SAMPLE_RECEIPTS)


def make_handler(trainer: Trainer, workbench: "RedemptionWorkbench | None" = None):
    workbench = workbench or RedemptionWorkbench()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # 静默默认访问日志
            pass

        def _send(self, code, payload, ctype="application/json; charset=utf-8"):
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(length).decode("utf-8") or "{}")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path in ("/redemption", "/redemption/index.html"):
                self._send(200, redemption_page(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._send(200, trainer.state())
            elif self.path == "/api/redemption/state":
                self._send(200, workbench.overview())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                body = self._read_body()
            except (json.JSONDecodeError, ValueError):
                self._send(400, {"error": "bad json"})
                return
            if self.path == "/api/mode":
                trainer.set_mode(Mode(body.get("mode", "single")))
                self._send(200, trainer.state())
            elif self.path == "/api/train":
                result = trainer.run(max(1, int(body.get("batches", 1))))
                self._send(200, result)
            elif self.path == "/api/annotate":
                ok = trainer.annotate(body["row_id"], body.get("price"))
                self._send(200 if ok else 404, {"ok": ok})
            elif self.path == "/api/pool":
                n = int(body.get("n", 60))
                trainer.add_unlabeled(synthetic_unlabeled_rows(n))
                self._send(200, trainer.state())
            elif self.path == "/api/redemption/boundary":
                self._send(200, workbench.boundary())
            elif self.path == "/api/redemption/redeem":
                try:
                    result = workbench.redeem_receipt(
                        body["receipt_id"], body.get("picks"))
                    self._send(200, result)
                except KeyError as exc:
                    self._send(404, {"error": f"小票不存在: {exc}"})
                except Exception as exc:  # 业务校验失败：422 并带逐行原因
                    reasons = getattr(exc, "reasons", [])
                    self._send(422, {"error": str(exc), "reasons": reasons})
            elif self.path == "/api/redemption/auto-all":
                self._send(200, workbench.auto_redeem_all())
            elif self.path == "/api/redemption/return":
                try:
                    result = workbench.register_return(
                        body["order_no"], body["row_id"], int(body.get("qty", 1)),
                        body.get("reason", "赠品退回"))
                    self._send(200, result)
                except KeyError as exc:
                    self._send(404, {"error": f"签领单不存在: {exc}"})
                except Exception as exc:
                    self._send(422, {"error": str(exc),
                                     "reasons": getattr(exc, "reasons", [])})
            elif self.path == "/api/redemption/trace":
                self._send(200, workbench.trace(body))
            elif self.path == "/api/redemption/replay":
                self._send(200, workbench.replay(int(body.get("workers", 4))))
            else:
                self._send(404, {"error": "not found"})

    return Handler


def run_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    trainer = build_trainer()
    workbench = RedemptionWorkbench()
    server = ThreadingHTTPServer((host, port), make_handler(trainer, workbench))
    return server
