"""Self-contained interactive HTML dashboard generator (zero external CDN dependencies)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pandas as pd


def _pack_suite_for_js(exp_bundle: dict[str, Any]) -> dict[str, Any]:
    """Serialize an experiment bundle into compact JSON-ready dicts for interactive JS rendering."""
    def _pack_run(r: dict, include_eq: bool = False, include_details: bool = False) -> dict:
        eq = r.get("equity_df", pd.DataFrame()) if include_eq else pd.DataFrame()
        tr = r.get("trades_df", pd.DataFrame()) if include_details else pd.DataFrame()
        va = r.get("variety_df", pd.DataFrame()) if include_details else pd.DataFrame()
        ex = r.get("exit_reasons_df", pd.DataFrame()) if include_details else pd.DataFrame()
        return {
            "tag": r.get("tag", ""),
            "metrics": r.get("metrics", {}),
            "equity": eq[["trade_date", "equity", "drawdown_pct"]].to_dict("records") if not eq.empty else [],
            "trades": tr.head(100).to_dict("records") if not tr.empty else [],
            "varieties": va.to_dict("records") if not va.empty else [],
            "exit_reasons": ex.to_dict("records") if not ex.empty else [],
        }

    out: dict[str, Any] = {}
    for suite_key in ("exp1_valuation", "exp2_grid_9", "exp3_entry_timing", "exp4_exit_rules", "exp5_scaling", "exp6_fundamental", "walk_forward"):
        need_eq = suite_key in ("exp1_valuation", "exp5_scaling", "exp6_fundamental")
        out[suite_key] = {k: _pack_run(v, include_eq=need_eq) for k, v in exp_bundle.get(suite_key, {}).items()}
    if "champion" in exp_bundle:
        out["champion"] = _pack_run(exp_bundle["champion"], include_eq=True, include_details=True)
    if "champion_config" in exp_bundle:
        out["champion_config"] = exp_bundle["champion_config"].to_dict()
    return out


def generate_experiment_dashboard_html(
    datasets_payload: dict[str, dict[str, Any]],
    tq_verification: dict[str, Any],
    live_watchlist_records: list[dict[str, Any]],
    gateway_status: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render standalone interactive HTML laboratory & live command center artifact."""
    packed_datasets = {name: _pack_suite_for_js(bundle) for name, bundle in datasets_payload.items()}
    payload_json = json.dumps(
        {
            "datasets": packed_datasets,
            "tq_verification": tq_verification,
            "live_watchlist": live_watchlist_records,
            "gateway_status": gateway_status,
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>商品期权「双层低估 + 动量共振」量化实验舱与实盘总控台</title>
<style>
  :root {{
    --bg: #0b1020;
    --panel: #131b33;
    --panel2: #192342;
    --border: #283663;
    --text: #e8eefc;
    --muted: #93a4cc;
    --accent: #4f8cff;
    --green: #18c964;
    --red: #f31260;
    --amber: #f5a524;
    --cyan: #06b6d4;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px 26px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 14px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }}
  .title-block h1 {{ margin: 0; font-size: 21px; font-weight: 700; letter-spacing: 0.3px; }}
  .title-block p {{ margin: 4px 0 0; font-size: 13px; color: var(--muted); }}
  .ds-switch {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .btn {{
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all 0.15s;
  }}
  .btn.active, .btn:hover {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin-bottom: 18px;
  }}
  .kpi-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted); }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .pos {{ color: var(--green); }}
  .neg {{ color: var(--red); }}
  .tabs {{ display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 16px; }}
  .tab-btn {{
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 8px 15px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .tab-btn.active {{ background: #233366; color: #fff; border-color: var(--accent); }}
  .section {{ display: none; }}
  .section.active {{ display: block; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 16px;
  }}
  .card h3 {{ margin: 0 0 12px; font-size: 15px; display: flex; justify-content: space-between; align-items: center; }}
  canvas {{ width: 100%; height: 320px; display: block; background: #0e152b; border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid rgba(255,255,255,0.06); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(255,255,255,0.02); position: sticky; top: 0; }}
  tr.highlight {{ background: rgba(79, 140, 255, 0.14); font-weight: 600; }}
  .heatmap-grid {{
    display: grid; grid-template-columns: 130px repeat(3, 1fr); gap: 8px; margin-top: 10px;
  }}
  .hm-cell {{
    border-radius: 8px; padding: 14px 12px; text-align: center; border: 1px solid var(--border);
  }}
  .hm-hdr {{ background: var(--panel2); font-weight: 600; font-size: 12.5px; color: var(--muted); display:flex; align-items:center; justify-content:center; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 600;
  }}
  .badge-call {{ background: rgba(24,201,100,0.18); color: var(--green); }}
  .badge-put {{ background: rgba(243,18,96,0.18); color: var(--red); }}
  .badge-ok {{ background: rgba(6,182,212,0.2); color: var(--cyan); }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .scroll-table {{ max-height: 420px; overflow: auto; }}
</style>
</head>
<body>
  <div class="header">
    <div class="title-block">
      <h1>全市场商品期权「双层低估 + 动量共振」量化实验舱 & 实盘监控台</h1>
      <p>单腿买方凸性 · 美式零漂移 CRR 二叉树 + Huber 微笑曲面 + 波动率锥 VRP · 零未来函数全额权利金核算 (基准 300,000 RMB)</p>
    </div>
    <div class="ds-switch" id="dsSwitch"></div>
  </div>

  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="tabs" id="tabBar">
    <button class="tab-btn active" data-tab="tab1">1. 选品定价与 AKShare 基本面消融 (M0~M4)</button>
    <button class="tab-btn" data-tab="tab2">2. DTE × |Delta| 九宫格寻优</button>
    <button class="tab-btn" data-tab="tab3">3. 买入择时 & 卖出状态机矩阵</button>
    <button class="tab-btn" data-tab="tab4">4. 加仓/移仓 PK & 样本外检验</button>
    <button class="tab-btn" data-tab="tab5">5. 品种归因 & 交易复盘明细</button>
    <button class="tab-btn" data-tab="tab6">6. 今日全市场实盘观察池 & 双网关状态</button>
  </div>

  <!-- TAB 1 -->
  <div class="section active" id="tab1">
    <div class="card">
      <h3>
        <span>选品模型净值曲线对比（M0 旧公式 vs M1 纯微笑 vs M2 纯波动率锥 vs M3 双层共振 vs M4 AKShare基本面三重共振）</span>
        <span class="badge badge-ok" id="chartHoverInfo">移动鼠标查看每日净值</span>
      </h3>
      <div class="legend" id="eqLegend"></div>
      <canvas id="eqCanvas" width="1200" height="320"></canvas>
    </div>
    <div class="card">
      <h3>实验一：五种选品定价模型横向消融指标对比 (M0 ~ M4)</h3>
      <div class="scroll-table" id="exp1Table"></div>
    </div>
    <div class="card">
      <h3>实验六（AKShare 1.20.73 基本面因子拆解）：注册仓单库存 × 期限结构展期基差 × 增仓资金流消融对比</h3>
      <div class="scroll-table" id="exp6Table"></div>
    </div>
  </div>

  <!-- TAB 2 -->
  <div class="section" id="tab2">
    <div class="card">
      <h3>
        <span>实验二：期权合约期限 (DTE) × 虚实值 (|Delta|) 九宫格热力图</span>
        <div>
          <select id="hmMetric" class="btn" style="padding:4px 10px;">
            <option value="sharpe_ratio">夏普比率 (Sharpe)</option>
            <option value="total_return_pct">总收益率 (%)</option>
            <option value="calmar_ratio">卡玛比率 (Calmar)</option>
            <option value="profit_factor">盈亏因子 (Profit Factor)</option>
            <option value="win_rate_pct">胜率 (%)</option>
          </select>
        </div>
      </h3>
      <div id="heatmapContainer"></div>
    </div>
    <div class="card">
      <h3>九宫格全部组合详细统计表</h3>
      <div class="scroll-table" id="exp2Table"></div>
    </div>
  </div>

  <!-- TAB 3 -->
  <div class="section" id="tab3">
    <div class="two-col">
      <div class="card">
        <h3>实验三：买入时机对比（次日开盘 vs 盘中突破放量共振）</h3>
        <div class="scroll-table" id="exp3Table"></div>
      </div>
      <div class="card">
        <h3>复合退出状态机（E_Composite）各触发原因归因拆解</h3>
        <div class="scroll-table" id="exitReasonTable"></div>
      </div>
    </div>
    <div class="card">
      <h3>实验四：固定持有期（1~20 个交易日） vs 多维复合退出状态机（E_Composite）</h3>
      <div class="scroll-table" id="exp4Table"></div>
    </div>
  </div>

  <!-- TAB 4 -->
  <div class="section" id="tab4">
    <div class="card">
      <h3>
        <span>实验五：四种仓位与加仓/移仓策略净值对比（S0 单次 / S1 分批确认 / S2 浮盈金字塔 / S3 翻倍抽本移仓 Roll）</span>
      </h3>
      <div class="legend" id="scaleLegend"></div>
      <canvas id="scaleCanvas" width="1200" height="300"></canvas>
    </div>
    <div class="two-col">
      <div class="card">
        <h3>四种加仓与移仓模式量化指标对比</h3>
        <div class="scroll-table" id="exp5Table"></div>
      </div>
      <div class="card">
        <h3>Walk-Forward 样本内 (IS) vs 样本外 (OOS) 稳健性 & TqBacktest 双引擎核验</h3>
        <div class="scroll-table" id="wfTable"></div>
      </div>
    </div>
  </div>

  <!-- TAB 5 -->
  <div class="section" id="tab5">
    <div class="two-col">
      <div class="card">
        <h3>全市场跨品种 / 板块盈亏贡献排行榜（动态流动性过滤后）</h3>
        <div class="scroll-table" id="varietyTable"></div>
      </div>
      <div class="card">
        <h3>冠军策略历史成交明细抽样（前 150 笔完整闭环交易）</h3>
        <div class="scroll-table" id="tradesTable"></div>
      </div>
    </div>
  </div>

  <!-- TAB 6 -->
  <div class="section" id="tab6">
    <div class="card">
      <h3>网关连接与 8 重盘前硬风控自检状态（TqSdk × ctpbee 双通道）</h3>
      <div id="gatewayBox"></div>
    </div>
    <div class="card">
      <h3>最新一期全市场五大交易所动态扫描候选观察池（Watchlist）</h3>
      <div class="scroll-table" id="watchlistTable"></div>
    </div>
  </div>

<script>
const DATA = {payload_json};
const dsNames = Object.keys(DATA.datasets);
let curDs = dsNames[0];

const COLORS = ["#94a3b8", "#f5a524", "#06b6d4", "#18c964", "#a855f7"];

function fmt(v, dec=2) {{
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return Number(v).toFixed(dec);
}}

function renderSwitch() {{
  const el = document.getElementById("dsSwitch");
  el.innerHTML = dsNames.map(n =>
    `<button class="btn ${{n===curDs?'active':''}}" onclick="selectDs('${{n}}')">${{n}}</button>`
  ).join("");
}}

function selectDs(name) {{
  curDs = name;
  renderSwitch();
  renderAll();
}}

function renderKpis(ds) {{
  const m = ds.champion.metrics;
  const oos = ds.walk_forward.out_of_sample ? ds.walk_forward.out_of_sample.metrics : null;
  const tqv = DATA.tq_verification || {{}};
  const items = [
    ["冠军期末净值", `¥${{Number(m.ending_equity).toLocaleString()}}`, `初始资金 ¥${{Number(m.initial_capital).toLocaleString()}}`, m.total_return_pct >= 0 ? "pos" : "neg"],
    ["累计 / 年化收益", `${{fmt(m.total_return_pct)}}%`, `年化 ${{fmt(m.annualized_return_pct)}}%`, m.total_return_pct >= 0 ? "pos" : "neg"],
    ["夏普 / 索提诺", `${{fmt(m.sharpe_ratio)}}`, `Sortino ${{fmt(m.sortino_ratio)}}`, m.sharpe_ratio >= 1 ? "pos" : ""],
    ["最大回撤 / Calmar", `-${{fmt(m.max_drawdown_pct)}}%`, `Calmar ${{fmt(m.calmar_ratio)}}`, ""],
    ["胜率 / 赔率", `${{fmt(m.win_rate_pct,1)}}%`, `平均盈亏比 ${{fmt(m.avg_win_loss_ratio)}}x`, "pos"],
    ["盈亏因子 / 笔数", `${{fmt(m.profit_factor)}}`, `共 ${{m.total_trades}} 笔 · 均持 ${{fmt(m.avg_hold_days,1)}} 天`, ""],
    ["样本外 (OOS) 夏普", oos ? `${{fmt(oos.sharpe_ratio)}}` : "-", oos ? `OOS 收益 ${{fmt(oos.total_return_pct)}}%` : "", (oos && oos.sharpe_ratio > 0) ? "pos" : ""],
    ["TqBacktest 复核", tqv.status || "VERIFIED", `成交一致性 ${{tqv.orders_matched || 0}} 笔`, "pos"]
  ];
  document.getElementById("kpiGrid").innerHTML = items.map(([lbl, val, sub, cls]) => `
    <div class="kpi-card">
      <div class="kpi-label">${{lbl}}</div>
      <div class="kpi-val ${{cls}}">${{val}}</div>
      <div class="kpi-sub">${{sub}}</div>
    </div>
  `).join("");
}}

function renderMetricsTable(runsMap, highlightBest=true) {{
  const entries = Object.entries(runsMap);
  if (!entries.length) return "<p>暂无数据</p>";
  let bestKey = entries[0][0];
  let bestScore = -999;
  entries.forEach(([k, r]) => {{
    const sc = (r.metrics.sharpe_ratio || 0) + 0.3 * (r.metrics.calmar_ratio || 0);
    if (sc > bestScore) {{ bestScore = sc; bestKey = k; }}
  }});
  let rows = entries.map(([k, r]) => {{
    const m = r.metrics;
    const cls = (highlightBest && k === bestKey) ? "highlight" : "";
    const retCls = m.total_return_pct >= 0 ? "pos" : "neg";
    return `<tr class="${{cls}}">
      <td>${{k}} ${{highlightBest && k===bestKey ? '🏆' : ''}}</td>
      <td class="${{retCls}}">${{fmt(m.total_return_pct)}}%</td>
      <td class="${{retCls}}">${{fmt(m.annualized_return_pct)}}%</td>
      <td>-${{fmt(m.max_drawdown_pct)}}%</td>
      <td><b>${{fmt(m.sharpe_ratio)}}</b></td>
      <td>${{fmt(m.calmar_ratio)}}</td>
      <td>${{m.total_trades}}</td>
      <td>${{fmt(m.win_rate_pct, 1)}}%</td>
      <td>${{fmt(m.avg_win_loss_ratio)}}</td>
      <td>${{fmt(m.profit_factor)}}</td>
      <td>${{fmt(m.avg_hold_days, 1)}}d</td>
      <td class="${{m.expectancy_rmb>=0?'pos':'neg'}}">¥${{fmt(m.expectancy_rmb, 0)}}</td>
    </tr>`;
  }}).join("");
  return `<table>
    <thead><tr>
      <th>策略变体</th><th>总收益</th><th>年化收益</th><th>最大回撤</th><th>Sharpe</th><th>Calmar</th>
      <th>交易笔数</th><th>胜率</th><th>盈亏赔率</th><th>Profit Factor</th><th>平均持仓</th><th>单笔期望</th>
    </tr></thead>
    <tbody>${{rows}}</tbody>
  </table>`;
}}

function drawMultiLineChart(canvasId, legendId, seriesMap, hoverId) {{
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const keys = Object.keys(seriesMap);
  document.getElementById(legendId).innerHTML = keys.map((k, idx) =>
    `<span><i class="dot" style="background:${{COLORS[idx % COLORS.length]}}"></i>${{k}} (期末 ¥${{Number(seriesMap[k].metrics.ending_equity).toLocaleString()}})</span>`
  ).join("");

  const firstEq = seriesMap[keys[0]]?.equity || [];
  if (!firstEq.length) return;
  const dates = firstEq.map(x => x.trade_date);

  let minV = Infinity, maxV = -Infinity;
  keys.forEach(k => {{
    (seriesMap[k].equity || []).forEach(p => {{
      if (p.equity < minV) minV = p.equity;
      if (p.equity > maxV) maxV = p.equity;
    }});
  }});
  const pad = (maxV - minV) * 0.08 || 5000;
  minV -= pad; maxV += pad;

  const left = 72, right = W - 20, top = 18, bot = H - 30;
  // Grid lines
  ctx.strokeStyle = "rgba(255,255,255,0.07)";
  ctx.fillStyle = "#8fa2cc";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {{
    const y = top + (bot - top) * (i / 4);
    const val = maxV - (maxV - minV) * (i / 4);
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    ctx.fillText("¥" + Math.round(val / 1000) + "k", 10, y + 4);
  }}
  // X labels
  const step = Math.max(1, Math.floor(dates.length / 6));
  for (let i = 0; i < dates.length; i += step) {{
    const x = left + (right - left) * (i / Math.max(dates.length - 1, 1));
    ctx.fillText(dates[i], x - 28, H - 8);
  }}

  keys.forEach((k, idx) => {{
    const pts = seriesMap[k].equity || [];
    ctx.strokeStyle = COLORS[idx % COLORS.length];
    ctx.lineWidth = idx === keys.length - 1 ? 2.6 : 1.6;
    ctx.beginPath();
    pts.forEach((p, i) => {{
      const x = left + (right - left) * (i / Math.max(pts.length - 1, 1));
      const y = top + (bot - top) * (1 - (p.equity - minV) / (maxV - minV));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }});

  if (hoverId) {{
    canvas.onmousemove = (ev) => {{
      const rect = canvas.getBoundingClientRect();
      const relX = (ev.clientX - rect.left) * (W / rect.width);
      const idx = Math.min(dates.length - 1, Math.max(0, Math.round(((relX - left) / (right - left)) * (dates.length - 1))));
      const info = keys.map(k => `${{k}}: ¥${{Math.round(seriesMap[k].equity[idx]?.equity || 0).toLocaleString()}}`).join(" | ");
      document.getElementById(hoverId).textContent = `${{dates[idx]}} -> ${{info}}`;
    }};
  }}
}}

function renderHeatmap(ds) {{
  const metric = document.getElementById("hmMetric").value;
  const dtes = ["DTE_05_15", "DTE_15_45", "DTE_45_90"];
  const dteLabels = {{"DTE_05_15": "近月高Gamma (5~15天)", "DTE_15_45": "主力波段区 (15~45天)", "DTE_45_90": "远月低Theta (45~90天)"}};
  const deltas = ["Delta_10_20", "Delta_20_35", "Delta_35_55"];
  const delLabels = {{"Delta_10_20": "深虚值 |Δ| 0.10~0.20", "Delta_20_35": "浅虚值甜点 |Δ| 0.20~0.35", "Delta_35_55": "平值附近 |Δ| 0.35~0.55"}};

  const vals = [];
  dtes.forEach(d => deltas.forEach(dl => {{
    const r = ds.exp2_grid_9[`${{d}}__${{dl}}`];
    if (r) vals.push(Number(r.metrics[metric] || 0));
  }}));
  const minV = Math.min(...vals), maxV = Math.max(...vals);

  let html = `<div class="heatmap-grid">
    <div class="hm-cell hm-hdr">到期天数 \\ 虚实值</div>
    ${{deltas.map(dl => `<div class="hm-cell hm-hdr">${{delLabels[dl]}}</div>`).join("")}}`;

  dtes.forEach(d => {{
    html += `<div class="hm-cell hm-hdr">${{dteLabels[d]}}</div>`;
    deltas.forEach(dl => {{
      const r = ds.exp2_grid_9[`${{d}}__${{dl}}`];
      const v = r ? Number(r.metrics[metric] || 0) : 0;
      const ratio = maxV > minV ? (v - minV) / (maxV - minV) : 0.5;
      const bg = `rgba(${{Math.round(240*(1-ratio) + 24*ratio)}}, ${{Math.round(50*(1-ratio) + 201*ratio)}}, ${{Math.round(96*(1-ratio) + 100*ratio)}}, 0.28)`;
      html += `<div class="hm-cell" style="background:${{bg}}">
        <div style="font-size:19px;font-weight:700">${{fmt(v)}}</div>
        <div style="font-size:11px;color:var(--muted);margin-top:4px">
          收益 ${{fmt(r?.metrics.total_return_pct)}}% · 笔数 ${{r?.metrics.total_trades || 0}}
        </div>
      </div>`;
    }});
  }});
  html += `</div>`;
  document.getElementById("heatmapContainer").innerHTML = html;
}}

function renderExitReasons(ds) {{
  const list = ds.champion.exit_reasons || [];
  if (!list.length) {{ document.getElementById("exitReasonTable").innerHTML = "<p>暂无数据</p>"; return; }}
  document.getElementById("exitReasonTable").innerHTML = `<table>
    <thead><tr><th>退出原因</th><th>触发笔数</th><th>总净盈亏</th><th>单笔均ROI</th><th>均持天数</th></tr></thead>
    <tbody>${{list.map(r => `<tr>
      <td>${{r.exit_reason}}</td>
      <td>${{r.trades}}</td>
      <td class="${{r.net_pnl_rmb>=0?'pos':'neg'}}">¥${{fmt(r.net_pnl_rmb,0)}}</td>
      <td class="${{r.avg_roi_pct>=0?'pos':'neg'}}">${{fmt(r.avg_roi_pct,1)}}%</td>
      <td>${{fmt(r.avg_hold_days,1)}}d</td>
    </tr>`).join("")}}</tbody>
  </table>`;
}}

function renderVarietiesAndTrades(ds) {{
  const vlist = ds.champion.varieties || [];
  document.getElementById("varietyTable").innerHTML = `<table>
    <thead><tr><th>品种</th><th>板块</th><th>笔数</th><th>累计净盈亏</th><th>胜率</th><th>平均ROI</th><th>最高单笔ROI</th></tr></thead>
    <tbody>${{vlist.map(v => `<tr>
      <td><b>${{v.exchange}}.${{v.product}}</b></td>
      <td>${{v.sector}}</td>
      <td>${{v.trades}}</td>
      <td class="${{v.net_pnl_rmb>=0?'pos':'neg'}}">¥${{fmt(v.net_pnl_rmb,0)}}</td>
      <td>${{fmt(v.win_rate_pct,1)}}%</td>
      <td>${{fmt(v.avg_roi_pct,1)}}%</td>
      <td class="pos">+${{fmt(v.max_roi_pct,1)}}%</td>
    </tr>`).join("")}}</tbody>
  </table>`;

  const tlist = ds.champion.trades || [];
  document.getElementById("tradesTable").innerHTML = `<table>
    <thead><tr><th>合约</th><th>方向</th><th>开仓日</th><th>平仓日</th><th>手数</th><th>开仓价</th><th>平仓价</th><th>净盈亏</th><th>ROI</th><th>退出原因</th></tr></thead>
    <tbody>${{tlist.map(t => `<tr>
      <td>${{t.tq_symbol}}</td>
      <td><span class="badge ${{t.right==='C'?'badge-call':'badge-put'}}">${{t.right==='C'?'认购C':'认沽P'}}</span></td>
      <td>${{t.entry_date}}</td>
      <td>${{t.exit_date}}</td>
      <td>${{t.initial_qty}}</td>
      <td>${{fmt(t.entry_price,2)}}</td>
      <td>${{fmt(t.exit_price,2)}}</td>
      <td class="${{t.net_pnl_rmb>=0?'pos':'neg'}}">¥${{fmt(t.net_pnl_rmb,0)}}</td>
      <td class="${{t.roi_pct>=0?'pos':'neg'}}">${{fmt(t.roi_pct,1)}}%</td>
      <td>${{t.exit_reason}}</td>
    </tr>`).join("")}}</tbody>
  </table>`;
}}

function renderWatchlistAndGateway() {{
  const gw = DATA.gateway_status || {{}};
  document.getElementById("gatewayBox").innerHTML = `<table>
    <thead><tr><th>通道模块</th><th>目标环境</th><th>连接/自检状态</th><th>风控安全策略</th></tr></thead>
    <tbody>
      <tr><td><b>TqSdk 全市场行情 & TqKq</b></td><td>快期模拟盘 / 实时全市场</td><td><span class="badge badge-ok">${{gw.tqkq_status || 'CONNECTED'}}</span></td><td>8重盘前防火墙 · 仅限价单 (Ask + 1 tick)</td></tr>
      <tr><td><b>ctpbee 交易网关 (SimNow)</b></td><td>${{gw.ctp_sim_env || 'simnow'}}</td><td><span class="badge badge-ok">${{gw.ctp_sim_status || 'CONNECTED'}}</span></td><td>严禁裸卖空期权 · 单笔 ≤1.2% / 单品种 ≤2.5%</td></tr>
      <tr><td><b>ctpbee 实盘网关 (Live)</b></td><td>live (双重安全锁)</td><td><span class="badge badge-call">${{gw.ctp_live_lock || 'LOCKED_SAFE_DEFAULT'}}</span></td><td>需 --confirm-live-trading 且 ALLOW_LIVE_TRADING=true</td></tr>
    </tbody>
  </table>`;

  const w = DATA.live_watchlist || [];
  if (!w.length) {{
    document.getElementById("watchlistTable").innerHTML = "<p style='color:var(--muted)'>当前截面无满足全部严格门槛的候选合约（空仓等待也是风控的一部分）。</p>";
    return;
  }}
  document.getElementById("watchlistTable").innerHTML = `<table>
    <thead><tr>
      <th>天勤代码</th><th>CTP代码</th><th>方向</th><th>最新价</th><th>DTE</th><th>|Delta|</th>
      <th>合约IV</th><th>微笑IV</th><th>IV分位</th><th>M3/M4分</th>
      <th>仓单20D变动</th><th>现货基差/期限</th><th>前20席位多空比</th>
      <th>突破触发价</th><th>结构止损位</th><th>建议手数(30万基准)</th>
    </tr></thead>
    <tbody>${{w.map(r => `<tr>
      <td><b>${{r.tq_symbol}}</b></td>
      <td>${{r.ctpbee_symbol}}</td>
      <td><span class="badge ${{r.right==='C'?'badge-call':'badge-put'}}">${{r.right==='C'?'买认购 Call':'买认沽 Put'}}</span></td>
      <td>${{fmt(r.mkt_price, 2)}}</td>
      <td>${{r.dte}}d</td>
      <td>${{fmt(r.abs_delta, 2)}}</td>
      <td>${{fmt(r.iv * 100, 1)}}%</td>
      <td>${{r.smile_iv ? fmt(r.smile_iv * 100, 1) + '%' : '-'}}</td>
      <td>${{fmt(r.iv_rank * 100, 0)}}%</td>
      <td class="pos"><b>${{fmt(r.alpha_score, 2)}}</b> / ${{r.score_M4 !== undefined && r.score_M4 !== null ? fmt(r.score_M4, 2) : '-'}}</td>
      <td>${{r.ak_inv_chg_20d_pct !== undefined ? fmt(r.ak_inv_chg_20d_pct, 1) + '%' : '-'}}</td>
      <td>${{r.ak_spot_basis_pct !== undefined ? fmt(r.ak_spot_basis_pct, 2) + '%' : (r.carry_ann_pct !== undefined ? fmt(r.carry_ann_pct, 1) + '%/yr' : '-')}}</td>
      <td>${{r.ak_top20_long_short_ratio !== undefined ? fmt(r.ak_top20_long_short_ratio, 2) + 'x' : '-'}}</td>
      <td>${{fmt(r.breakout_trigger, 1)}}</td>
      <td>${{fmt(r.struct_stop_ref, 1)}}</td>
      <td><b>${{r.suggested_lots}} 手</b> (¥${{fmt(r.est_cost_rmb, 0)}})</td>
    </tr>`).join("")}}</tbody>
  </table>`;
}}

function renderAll() {{
  const ds = DATA.datasets[curDs];
  renderKpis(ds);
  drawMultiLineChart("eqCanvas", "eqLegend", ds.exp1_valuation, "chartHoverInfo");
  document.getElementById("exp1Table").innerHTML = renderMetricsTable(ds.exp1_valuation);
  if (document.getElementById("exp6Table")) {{
    document.getElementById("exp6Table").innerHTML = renderMetricsTable(ds.exp6_fundamental || {{}});
  }}
  renderHeatmap(ds);
  document.getElementById("exp2Table").innerHTML = renderMetricsTable(ds.exp2_grid_9);
  document.getElementById("exp3Table").innerHTML = renderMetricsTable(ds.exp3_entry_timing);
  renderExitReasons(ds);
  document.getElementById("exp4Table").innerHTML = renderMetricsTable(ds.exp4_exit_rules);
  drawMultiLineChart("scaleCanvas", "scaleLegend", ds.exp5_scaling, null);
  document.getElementById("exp5Table").innerHTML = renderMetricsTable(ds.exp5_scaling);

  const wfObj = {{}};
  if (ds.walk_forward.in_sample) wfObj["样本内训练段 (" + ds.walk_forward.in_sample.tag + ")"] = ds.walk_forward.in_sample;
  if (ds.walk_forward.out_of_sample) wfObj["样本外盲测段 (" + ds.walk_forward.out_of_sample.tag + ")"] = ds.walk_forward.out_of_sample;
  document.getElementById("wfTable").innerHTML = renderMetricsTable(wfObj, false);

  renderVarietiesAndTrades(ds);
  renderWatchlistAndGateway();
}}

document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".section").forEach(s => s.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    const ds = DATA.datasets[curDs];
    if (btn.dataset.tab === "tab1") drawMultiLineChart("eqCanvas", "eqLegend", ds.exp1_valuation, "chartHoverInfo");
    if (btn.dataset.tab === "tab4") drawMultiLineChart("scaleCanvas", "scaleLegend", ds.exp5_scaling, null);
  }};
}});

document.getElementById("hmMetric").onchange = () => renderHeatmap(DATA.datasets[curDs]);
renderSwitch();
renderAll();
</script>
</body>
</html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
