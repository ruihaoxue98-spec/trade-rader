const STATE = {
  data: null,
  tracks: null,
  activeTrade: null,
  activePosition: null,
  modalChartMode: 'price',
  chartAcc: 'overview',
  posMarket: 'all',
  statsTab: 'strategy_bucket',
  tradeSearch: '',
  tradeMarket: 'all',
  tradeResult: 'all',
};

const SEG_COLORS = ['#0f766e', '#2563eb', '#d97706', '#0284c7', '#4f46e5', '#059669'];

function fmtNum(v, digits = 2) {
  const n = Number(v || 0);
  return n.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
function fmtSigned(v, digits = 2, suffix = '') {
  const n = Number(v || 0);
  const s = n >= 0 ? '+' : '';
  return `${s}${fmtNum(n, digits)}${suffix}`;
}
function fmtPrice(v) {
  const n = Number(v || 0);
  const a = Math.abs(n);
  if (a === 0) return '0.00';
  if (a >= 1000) return n.toFixed(2);
  if (a >= 10) return n.toFixed(3);
  if (a >= 1) return n.toFixed(4);
  if (a >= 0.01) return n.toFixed(5);
  return n.toPrecision(4);
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function clsSign(v) {
  return Number(v) > 0 ? 'num-up' : (Number(v) < 0 ? 'num-down' : '');
}
function shortTimeLabel(ts) {
  const s = String(ts || '');
  return s.length >= 16 ? s.slice(5, 16) : s;
}

function initTheme() {
  const saved = localStorage.getItem('tr-theme');
  const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  const theme = saved || (prefersDark ? 'dark' : 'light');
  document.documentElement.setAttribute('data-theme', theme);
}
document.getElementById('btn-theme').addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  const next = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('tr-theme', next);
  if (STATE.data) renderRiskCharts();
  if (STATE.activeTrade) renderTradeModalChart();
});

function gatePillHtml(gate) {
  const g = gate || {};
  if (!g.available) return '<span class="pill neutral sm">⚪ 离线/待刷新</span>';
  if (g.status === 'bull') return `<span class="pill up sm">🟢 ${esc(g.status_label || '多头开启')}</span>`;
  if (g.status === 'defensive') return `<span class="pill down sm">🔴 ${esc(g.status_label || '空仓防守')}</span>`;
  return `<span class="pill half sm">🟡 ${esc(g.status_label || '震荡整理')}</span>`;
}

function rebalProgressHtml(rebal, fillCls = '') {
  const r = rebal || {};
  const isColdStartWait = r.state === 'cold_start_wait';
  const dateTxt = r.last_date ? `最近 ${r.last_date}` : (isColdStartWait ? '待错峰首次激活' : '尚未首轮调仓');
  const pct = Math.max(0, Math.min(100, Number(r.progress_pct || 0)));
  const cls = r.due_now ? 'due' : fillCls;
  const barWidth = (r.last_date || pct > 0) ? Math.max(4, pct) : 0;
  return `
    <div class="rebal-row">
      <div class="rebal-meta">
        <span><strong>${esc(r.label || '调仓进度')}</strong> <span class="rebal-date">(${esc(dateTxt)})</span></span>
        <span class="${r.due_now ? 'num-down' : ''}">${esc(r.status_text || '—')}</span>
      </div>
      <div class="prog-track"><div class="prog-fill ${cls}" style="width:${barWidth}%"></div></div>
    </div>
  `;
}

function buildFallbackStrategyStatus(d) {
  const pos = d.positions || [];
  const usPos = pos.filter(p => p.market === 'okx_us_stock');
  const usU0Date = d.us_rot_u0_last_rebalance_date || d.us_rot_last_rebalance_date || '';
  const usU1Date = d.us_rot_u1_last_rebalance_date || '';
  const usStaggered = Boolean(usU1Date || usPos.some(p => p.tranche_id === 'U0' || p.tranche_id === 'U1'));
  const satPos = pos.filter(p => p.rotation_type === 'a_sat_stock');
  const satS0Date = d.a_rot_stock_s0_last_rebalance_date || d.a_rot_stock_last_rebalance_date || '';
  const satS1Date = d.a_rot_stock_s1_last_rebalance_date || '';
  const satStaggered = Boolean(satS1Date || satPos.some(p => p.tranche_id === 'S0' || p.tranche_id === 'S1'));
  return {
    us_stock: {
      title: '美股 · 双周动量轮动',
      arch_badge: usStaggered ? '双槽位错峰（50%×2）1x' : '双周轮动 1x',
      subtitle: usStaggered
        ? 'U0/U1 错峰 5 交易日 · 单槽 Top 3 风险调整动量 · 1x 无杠杆 · SPY>EMA60 门控'
        : 'Top 3 风险调整动量 · 1x 无杠杆 · SPY>EMA60 门控',
      top_k: 3,
      staggered_enabled: usStaggered,
      tranche_offset_td: 5,
      open_positions: usPos.length,
      u0_open_positions: usPos.filter(p => (p.tranche_id || 'U0') === 'U0').length,
      u1_open_positions: usPos.filter(p => p.tranche_id === 'U1').length,
      macro_gate: { symbol: 'SPY', rule: 'SPY > EMA60', available: false },
      rebalance: {
        label: '美股双周轮动',
        last_date: d.us_rot_last_rebalance_date || '',
        interval_td: 10,
        progress_pct: 0,
        due_now: !d.us_rot_last_rebalance_date,
        status_text: d.us_rot_last_rebalance_date ? '每 10 交易日调仓' : '尚未首轮调仓',
      },
      rebalance_u0: {
        label: '美股槽位[U0]',
        last_date: usU0Date,
        interval_td: 10,
        progress_pct: 0,
        due_now: !usU0Date,
        status_text: usU0Date ? '每 10 交易日调仓' : '尚未首轮调仓',
      },
      rebalance_u1: {
        label: '美股槽位[U1]',
        last_date: usU1Date,
        interval_td: 10,
        progress_pct: 0,
        due_now: false,
        state: usU1Date ? 'active' : 'cold_start_wait',
        status_text: usU1Date ? '每 10 交易日调仓' : '待U0激活后错峰5交易日启动',
      },
    },
    a_share: {
      title: 'A 股 · 双桶日线轮动',
      arch_badge: satStaggered ? '50% 核心ETF + 卫星双子桶错峰（25%×2）' : '50% 核心ETF + 50% 卫星龙头',
      subtitle: satStaggered
        ? '核心ETF双周Top3 + 卫星双子桶错峰（25%×2，S0/S1各20d错开10d，桶内同行业限1只）'
        : '核心ETF双周Top3 + 卫星龙头月度Top2（同行业限1只）',
      core_top_k: 3,
      sat_top_k: 2,
      sat_max_per_sector: 1,
      sat_staggered_enabled: satStaggered,
      sat_tranche_offset_td: 10,
      open_positions: pos.filter(p => p.market === 'a_share').length,
      core_open_positions: pos.filter(p => p.rotation_type === 'a_core_etf').length,
      sat_open_positions: satPos.length,
      sat_s0_open_positions: satPos.filter(p => (p.tranche_id || 'S0') === 'S0').length,
      sat_s1_open_positions: satPos.filter(p => p.tranche_id === 'S1').length,
      macro_gate: { symbol: '510300', rule: '510300 > EMA60', available: false },
      rebalance_core: {
        label: '核心ETF双周',
        last_date: d.a_rot_etf_last_rebalance_date || '',
        interval_td: 10,
        progress_pct: 0,
        due_now: !d.a_rot_etf_last_rebalance_date,
        status_text: d.a_rot_etf_last_rebalance_date ? '每 10 交易日调仓' : '尚未首轮调仓',
      },
      rebalance_sat: {
        label: satStaggered ? '卫星S0月度 (25%)' : '卫星龙头月度',
        last_date: satS0Date,
        interval_td: 20,
        progress_pct: 0,
        due_now: !satS0Date,
        status_text: satS0Date ? '每 20 交易日调仓' : '尚未首轮调仓',
      },
      rebalance_sat_s0: {
        label: '卫星S0月度 (25%)',
        last_date: satS0Date,
        interval_td: 20,
        progress_pct: 0,
        due_now: !satS0Date,
        status_text: satS0Date ? '每 20 交易日调仓' : '尚未首轮调仓',
      },
      rebalance_sat_s1: {
        label: '卫星S1错峰 (25%)',
        last_date: satS1Date,
        interval_td: 20,
        progress_pct: 0,
        due_now: false,
        state: satS1Date ? 'active' : 'cold_start_wait',
        status_text: satS1Date ? '每 20 交易日调仓' : '待S0激活后错峰10交易日启动',
      },
    },
    crypto: {
      title: '币圈 · 4H/1D 顺排趋势',
      arch_badge: '4H/1D 顺排 · ≤3x',
      subtitle: '4H 信号 + 1D EMA 顺排过滤 · BTC>EMA20 禁逆势空',
      ltf_bar: '4H',
      htf_bar: '1Dutc',
      max_leverage: 3,
      open_positions: pos.filter(p => p.market === 'okx_crypto').length,
      macro_gate: { symbol: 'BTC', rule: '1D EMA10/20/60 顺排', available: false },
    },
  };
}

function renderStrategyStatus() {
  const grid = document.getElementById('strategy-status-grid');
  const d = STATE.data;
  const st = d.strategy_status || buildFallbackStrategyStatus(d);
  const us = st.us_stock;
  const ash = st.a_share;
  const cry = st.crypto;

  const usGate = us.macro_gate || {};
  const aGate = ash.macro_gate || {};
  const bGate = cry.macro_gate || {};
  const isUsStaggered = Boolean(us.staggered_enabled && us.rebalance_u0 && us.rebalance_u1);
  const isSatStaggered = Boolean(ash.sat_staggered_enabled && ash.rebalance_sat_s0 && ash.rebalance_sat_s1);

  const gateNums = (g, emaPrefix) => {
    if (!g.available || g.price === null || g.price === undefined) {
      return '<span>基准行情等待下次同步</span><span>离线平滑降级</span>';
    }
    return `
      <span>现价 <strong>${fmtPrice(g.price)}</strong> vs ${emaPrefix}${g.ema_len || 60} <strong>${fmtPrice(g.ema_val)}</strong> (<span class="${clsSign(g.dev_pct)}">${fmtSigned(g.dev_pct, 2, '%')}</span>)</span>
      <span>${esc(g.as_of || '')}${g.source ? ` · ${esc(g.source)}` : ''}</span>
    `;
  };

  const btcExtra = bGate.available && bGate.ema10
    ? `<span>EMA10/20/60: ${fmtNum(bGate.ema10, 0)} / ${fmtNum(bGate.ema20, 0)} / ${fmtNum(bGate.ema60, 0)}</span><span>${bGate.short_blocked ? '禁逆势做空' : '多空双边开放'}</span>`
    : '<span>1D 趋势顺排 + 4H 信号执行</span><span>离线平滑降级</span>';

  const usRebalHtml = isUsStaggered
    ? `
        ${rebalProgressHtml(us.rebalance_u0, '')}
        ${rebalProgressHtml(us.rebalance_u1, 'accent')}
      `
    : `
        ${rebalProgressHtml(us.rebalance, '')}
      `;

  const usFootLeft = isUsStaggered
    ? `槽位U0 <strong>${us.u0_open_positions || 0}</strong>/${us.top_k || 3} · U1 <strong>${us.u1_open_positions || 0}</strong>/${us.top_k || 3}（共 ${us.open_positions || 0} 笔）`
    : `当前美股在仓：<strong>${us.open_positions || 0}</strong> / Top ${us.top_k || 3}`;

  const aRebalHtml = isSatStaggered
    ? `
        ${rebalProgressHtml(ash.rebalance_core, 'accent')}
        ${rebalProgressHtml(ash.rebalance_sat_s0, 'sat')}
        ${rebalProgressHtml(ash.rebalance_sat_s1, 'sat')}
      `
    : `
        ${rebalProgressHtml(ash.rebalance_core, 'accent')}
        ${rebalProgressHtml(ash.rebalance_sat, 'sat')}
      `;

  const aFootLeft = isSatStaggered
    ? `核心ETF <strong>${ash.core_open_positions || 0}</strong>/${ash.core_top_k || 3} · 卫星S0 <strong>${ash.sat_s0_open_positions || 0}</strong>/${ash.sat_top_k || 2} · S1 <strong>${ash.sat_s1_open_positions || 0}</strong>/${ash.sat_top_k || 2}`
    : `核心ETF <strong>${ash.core_open_positions || 0}</strong>/${ash.core_top_k || 3} · 卫星龙头 <strong>${ash.sat_open_positions || 0}</strong>/${ash.sat_top_k || 2}`;

  grid.innerHTML = `
    <article class="strat-card">
      <div class="strat-head">
        <div>
          <div class="strat-title">${esc(us.title)}</div>
          <div class="strat-sub">${esc(us.subtitle)}</div>
        </div>
        <span class="pill rot">${esc(us.arch_badge)}</span>
      </div>
      <div class="macro-box">
        <div class="macro-top">
          <span class="macro-rule">宏观门控 · ${esc(usGate.rule || 'SPY > EMA60')}</span>
          ${gatePillHtml(usGate)}
        </div>
        <div class="macro-nums">${gateNums(usGate, 'EMA')}</div>
      </div>
      <div class="rebal-list">
        ${usRebalHtml}
      </div>
      <div class="strat-foot">
        <span>${usFootLeft}</span>
        <span>杠杆上限 ${us.leverage || 1}x</span>
      </div>
    </article>

    <article class="strat-card">
      <div class="strat-head">
        <div>
          <div class="strat-title">${esc(ash.title)}</div>
          <div class="strat-sub">${esc(ash.subtitle)}</div>
        </div>
        <span class="pill rot-sat">${esc(ash.arch_badge)}</span>
      </div>
      <div class="macro-box">
        <div class="macro-top">
          <span class="macro-rule">宏观门控 · ${esc(aGate.rule || '510300 > EMA60')}</span>
          ${gatePillHtml(aGate)}
        </div>
        <div class="macro-nums">${gateNums(aGate, 'EMA')}</div>
      </div>
      <div class="rebal-list">
        ${aRebalHtml}
      </div>
      <div class="strat-foot">
        <span>${aFootLeft}</span>
        <span>A股总在仓 ${ash.open_positions || 0} 笔</span>
      </div>
    </article>

    <article class="strat-card">
      <div class="strat-head">
        <div>
          <div class="strat-title">${esc(cry.title)}</div>
          <div class="strat-sub">${esc(cry.subtitle)}</div>
        </div>
        <span class="pill lock">${esc(cry.arch_badge)}</span>
      </div>
      <div class="macro-box">
        <div class="macro-top">
          <span class="macro-rule">大盘风向 · ${esc(bGate.rule || 'BTC 1D 顺排')}</span>
          ${gatePillHtml(bGate)}
        </div>
        <div class="macro-nums">${gateNums(bGate, 'EMA')}</div>
      </div>
      <div class="macro-box" style="background:transparent">
        <div class="macro-nums" style="margin-top:0">${btcExtra}</div>
      </div>
      <div class="strat-foot">
        <span>执行周期：<strong>${esc(cry.ltf_bar || '4H')}</strong> / <strong>${esc(cry.htf_bar || '1Dutc')}</strong></span>
        <span>币圈在仓 <strong>${cry.open_positions || 0}</strong> 笔</span>
      </div>
    </article>
  `;
}

function renderAccountCards() {
  const wrap = document.getElementById('account-cards');
  const d = STATE.data;
  const usStatus = (d.strategy_status && d.strategy_status.us_stock) || {};
  const isUsStaggered = Boolean(usStatus.staggered_enabled || d.us_rot_u1_last_rebalance_date);
  const usU0Date = d.us_rot_u0_last_rebalance_date || d.us_rot_last_rebalance_date || '';
  const usU1Date = d.us_rot_u1_last_rebalance_date || '';
  const aStatus = (d.strategy_status && d.strategy_status.a_share) || {};
  const isSatStaggered = Boolean(aStatus.sat_staggered_enabled || d.a_rot_stock_s1_last_rebalance_date);
  const satS0Date = d.a_rot_stock_s0_last_rebalance_date || d.a_rot_stock_last_rebalance_date || '';
  const satS1Date = d.a_rot_stock_s1_last_rebalance_date || '';
  const configs = [
    { key: 'okx', title: 'OKX 模拟盘（美股 + 币圈）', unit: 'USDT', shortUnit: 'U' },
    { key: 'a_share', title: 'A 股模拟盘（核心ETF + 卫星龙头）', unit: 'CNY', shortUnit: '元' },
  ];

  wrap.innerHTML = configs.map(cfg => {
    const acc = d.accounts[cfg.key];
    const posList = (d.positions || []).filter(p => p.account === cfg.key);
    const pillCls = acc.return_pct >= 0 ? 'up' : 'down';
    const segs = posList.map((p, i) => {
      const color = SEG_COLORS[i % SEG_COLORS.length];
      const dispName = p.tranche_id ? `${p.name}[${p.tranche_id}]` : p.name;
      return { name: dispName, pct: Math.max(0, p.weight_pct), color };
    });
    const totalPosPct = segs.reduce((s, x) => s + x.pct, 0);
    const cashPct = Math.max(0, 100 - totalPosPct);
    const usRotBanner = isUsStaggered
      ? `
          <div class="rot-meta-banner">
            <span>美股双槽位错峰最近调仓（U0 / U1）</span>
            <strong>${esc(usU0Date || '待首次')} / ${esc(usU1Date || '待错峰激活')}</strong>
          </div>
        `
      : `
          <div class="rot-meta-banner">
            <span>美股双周动量轮动最近调仓</span>
            <strong>${esc(d.us_rot_last_rebalance_date || '待首次调仓')}</strong>
          </div>
        `;
    const aRotBanner = isSatStaggered
      ? `
          <div class="rot-meta-banner">
            <span>A股双桶最近调仓（核心ETF / 卫星S0 / S1）</span>
            <strong>${esc(d.a_rot_etf_last_rebalance_date || '待首次')} / ${esc(satS0Date || '待首次')} / ${esc(satS1Date || '待错峰激活')}</strong>
          </div>
        `
      : `
          <div class="rot-meta-banner">
            <span>A股双桶最近调仓（核心ETF / 卫星龙头）</span>
            <strong>${esc(d.a_rot_etf_last_rebalance_date || '待首次')} / ${esc(d.a_rot_stock_last_rebalance_date || '待首次')}</strong>
          </div>
        `;

    return `
      <article class="card">
        <div class="card-head">
          <div>
            <div class="card-label">${esc(cfg.title)}</div>
            <div class="equity-value">${fmtNum(acc.equity)}<span class="equity-unit">${cfg.unit}</span></div>
          </div>
          <span class="pill ${pillCls}">${fmtSigned(acc.return_pct, 2, '%')}</span>
        </div>
        <div class="metrics-row">
          <div class="metric-item">
            <div class="m-k">已实现盈亏</div>
            <div class="m-v ${clsSign(acc.realized_pnl)}">${fmtSigned(acc.realized_pnl, 2)} ${cfg.shortUnit}</div>
          </div>
          <div class="metric-item">
            <div class="m-k">持仓浮盈亏</div>
            <div class="m-v ${clsSign(acc.unrealized_pnl)}">${fmtSigned(acc.unrealized_pnl, 2)} ${cfg.shortUnit}</div>
          </div>
          <div class="metric-item">
            <div class="m-k">最大回撤</div>
            <div class="m-v ${acc.max_drawdown_pct > 6 ? 'num-down' : ''}">-${fmtNum(acc.max_drawdown_pct, 2)}%</div>
          </div>
          <div class="metric-item">
            <div class="m-k">胜率 / PF</div>
            <div class="m-v">${fmtNum(acc.win_rate_pct, 1)}% · ${esc(acc.profit_factor_str)}</div>
          </div>
        </div>
        <div class="alloc-wrap">
          <div class="alloc-meta">
            <span>仓位/保证金占用 ${fmtNum(acc.margin_util_pct, 1)}%（${acc.open_positions} 笔持仓）</span>
            <span>可用现金 ${fmtNum(acc.cash)} ${cfg.shortUnit}</span>
          </div>
          <div class="alloc-bar">
            ${segs.map(s => `<div class="alloc-seg" style="width:${Math.min(100, s.pct)}%;background:${s.color}" title="${esc(s.name)} ${s.pct.toFixed(1)}%"></div>`).join('')}
          </div>
          <div class="alloc-legend">
            ${segs.map(s => `<span><i class="dot" style="background:${s.color}"></i>${esc(s.name)} ${s.pct.toFixed(1)}%</span>`).join('')}
            <span><i class="dot" style="background:var(--border-strong)"></i>现金 ${cashPct.toFixed(1)}%</span>
          </div>
        </div>
        ${cfg.key === 'okx' ? usRotBanner : aRotBanner}
      </article>
    `;
  }).join('');
}

function calcUnderwaterFallback(timestamps, values) {
  if (!values.length) {
    return {
      series: [], max_drawdown_pct: 0, max_drawdown_abs: 0, current_drawdown_pct: 0,
      peak_value: 0, max_dd_peak_idx: null, max_dd_trough_idx: null, max_dd_recovery_idx: null,
      max_dd_peak_time: '', max_dd_trough_time: '', max_dd_recovery_time: '',
      recovered: true, recovery_hours: null, underwater_points: 0, current_underwater_points: 0,
    };
  }
  let peak = values[0], peakIdx = 0;
  let maxDd = 0, maxDdAbs = 0, maxPeakIdx = 0, maxPeakVal = peak, maxTroughIdx = 0;
  let uwPts = 0, curUw = 0;
  const series = values.map((v, i) => {
    if (v >= peak) { peak = v; peakIdx = i; curUw = 0; return 0; }
    const abs = peak - v;
    const pct = peak > 0 ? (abs / peak) * 100 : 0;
    if (pct > 0) { uwPts += 1; curUw += 1; }
    if (pct > maxDd) {
      maxDd = pct; maxDdAbs = abs; maxPeakIdx = peakIdx; maxPeakVal = peak; maxTroughIdx = i;
    }
    return Number((-pct).toFixed(2));
  });
  let recIdx = null;
  if (maxDd > 0) {
    for (let j = maxTroughIdx + 1; j < values.length; j++) {
      if (values[j] >= maxPeakVal - 1e-9) { recIdx = j; break; }
    }
  }
  return {
    series,
    max_drawdown_pct: Number(maxDd.toFixed(2)),
    max_drawdown_abs: Number(maxDdAbs.toFixed(2)),
    current_drawdown_pct: series[series.length - 1],
    peak_value: Number(peak.toFixed(2)),
    max_dd_peak_idx: maxDd > 0 ? maxPeakIdx : null,
    max_dd_trough_idx: maxDd > 0 ? maxTroughIdx : null,
    max_dd_recovery_idx: recIdx,
    max_dd_peak_time: maxDd > 0 ? (timestamps[maxPeakIdx] || '') : '',
    max_dd_trough_time: maxDd > 0 ? (timestamps[maxTroughIdx] || '') : '',
    max_dd_recovery_time: recIdx !== null ? (timestamps[recIdx] || '') : '',
    recovered: maxDd === 0 || recIdx !== null,
    recovery_hours: null,
    underwater_points: uwPts,
    current_underwater_points: curUw,
  };
}

function getDrawdownBundle() {
  const d = STATE.data;
  if (d.drawdown_analytics && d.drawdown_analytics.timestamps) return d.drawdown_analytics;
  const rows = d.equity_history || [];
  const ts = rows.map(r => r.timestamp);
  const aInit = d.accounts.a_share.initial_capital || 0;
  const oInit = d.accounts.okx.initial_capital || 0;
  const aVals = rows.map(r => r.a_share_equity);
  const oVals = rows.map(r => r.okx_equity);
  const aRets = aVals.map(v => aInit > 0 ? Number((((v - aInit) / aInit) * 100).toFixed(2)) : 0);
  const oRets = oVals.map(v => oInit > 0 ? Number((((v - oInit) / oInit) * 100).toFixed(2)) : 0);
  const ovRets = aRets.map((ar, i) => Number((0.5 * ar + 0.5 * oRets[i]).toFixed(2)));
  const ovNav = ovRets.map(r => Number((100 * (1 + r / 100)).toFixed(4)));
  return {
    timestamps: ts,
    overview: { label: '双账户综合净值 (100基点)', unit: '点', nav: ovNav, return_pct: ovRets, a_return_pct: aRets, okx_return_pct: oRets, ...calcUnderwaterFallback(ts, ovNav) },
    a_share: { label: 'A股模拟盘', unit: '元', equity: aVals, return_pct: aRets, ...calcUnderwaterFallback(ts, aVals) },
    okx: { label: 'OKX模拟盘', unit: 'USDT', equity: oVals, return_pct: oRets, ...calcUnderwaterFallback(ts, oVals) },
  };
}

function renderRiskCharts() {
  const bundle = getDrawdownBundle();
  const rows = STATE.data.equity_history || [];
  const tsList = bundle.timestamps || rows.map(r => r.timestamp);
  const eqSvg = document.getElementById('equity-svg');
  const ddSvg = document.getElementById('drawdown-svg');
  const eqTip = document.getElementById('chart-tooltip');
  const ddTip = document.getElementById('dd-tooltip');
  const eqStage = document.getElementById('chart-stage');
  const ddStage = document.getElementById('dd-stage');
  const legendEl = document.getElementById('equity-legend');
  const metaHintEl = document.getElementById('equity-meta-hint');
  const ddKpisEl = document.getElementById('dd-kpis');
  const ddBadgeEl = document.getElementById('dd-scope-badge');

  const scope = STATE.chartAcc;
  const scopeNames = { overview: '总览 · 双账户综合净值', a_share: 'A股 (CNY)', okx: 'OKX (USDT)' };
  ddBadgeEl.textContent = scopeNames[scope] || scope;

  if (!tsList.length) {
    eqSvg.innerHTML = '<text x="560" y="140" text-anchor="middle" fill="var(--muted)" font-size="13">暂无净值历史曲线数据</text>';
    ddSvg.innerHTML = '<text x="560" y="95" text-anchor="middle" fill="var(--muted)" font-size="13">暂无回撤曲线数据</text>';
    legendEl.innerHTML = '';
    metaHintEl.textContent = '';
    ddKpisEl.innerHTML = '';
    return;
  }

  const cs = getComputedStyle(document.documentElement);
  const gridColor = cs.getPropertyValue('--grid').trim();
  const mutedColor = cs.getPropertyValue('--muted').trim();
  const upColor = cs.getPropertyValue('--up').trim();
  const downColor = cs.getPropertyValue('--down').trim();
  const accentColor = cs.getPropertyValue('--accent').trim();
  const blueColor = cs.getPropertyValue('--blue').trim();

  const W = 1120, HE = 280, HD = 190;
  const padL = 78, padR = 24, padT = 20, padB = 32;
  const plotW = W - padL - padR;
  const plotHE = HE - padT - padB;
  const plotHD = HD - padT - padB;
  const xAt = i => tsList.length <= 1 ? padL + plotW / 2 : padL + (i / (tsList.length - 1)) * plotW;

  // ---------- 1. Equity / NAV Chart ----------
  let eqSeries = [];
  let baseline = 100;
  let isOverview = scope === 'overview';
  const scopeData = bundle[scope] || bundle.overview;

  if (isOverview) {
    const navVals = scopeData.nav || [];
    const aNav = (scopeData.a_return_pct || []).map(r => 100 + r);
    const oNav = (scopeData.okx_return_pct || []).map(r => 100 + r);
    eqSeries = [
      { name: '综合净值 (100基点)', vals: navVals, color: accentColor, fill: true, width: 2.5 },
      { name: 'A股 净值', vals: aNav, color: upColor, dash: '4,3', width: 1.6 },
      { name: 'OKX 净值', vals: oNav, color: blueColor, dash: '4,3', width: 1.6 },
    ];
    baseline = 100;
    const lastNav = navVals.length ? navVals[navVals.length - 1] : 100;
    metaHintEl.textContent = `当前综合净值 ${fmtNum(lastNav, 2)} (${fmtSigned(lastNav - 100, 2, '%')}) · 样本 ${tsList.length} 点`;
  } else {
    const isOkx = scope === 'okx';
    const rawVals = scopeData.equity || rows.map(r => isOkx ? r.okx_equity : r.a_share_equity);
    const initCap = isOkx ? STATE.data.accounts.okx.initial_capital : STATE.data.accounts.a_share.initial_capital;
    const unit = isOkx ? 'USDT' : '元';
    const lastVal = rawVals.length ? rawVals[rawVals.length - 1] : initCap;
    const color = lastVal >= initCap ? upColor : downColor;
    let runPk = rawVals.length ? rawVals[0] : initCap;
    const peakSeries = rawVals.map(v => { if (v > runPk) runPk = v; return runPk; });
    eqSeries = [
      { name: isOkx ? 'OKX 总资产' : 'A股 总资产', vals: rawVals, color, fill: true, width: 2.4 },
      { name: '历史峰值水位', vals: peakSeries, color: mutedColor, dash: '3,4', width: 1.2 },
    ];
    baseline = initCap;
    const ret = initCap > 0 ? ((lastVal - initCap) / initCap) * 100 : 0;
    metaHintEl.textContent = `最新 ${fmtNum(lastVal, 2)} ${unit} (${fmtSigned(ret, 2, '%')}) · 初始本金 ${fmtNum(initCap, 0)} ${unit}`;
  }

  legendEl.innerHTML = eqSeries.map(s => `<span><i class="dot" style="background:${s.color}"></i>${esc(s.name)}</span>`).join('');

  const allEqY = eqSeries.flatMap(s => s.vals).concat([baseline]);
  let yMinE = Math.min(...allEqY);
  let yMaxE = Math.max(...allEqY);
  const rawSpanE = yMaxE - yMinE;
  if (rawSpanE < Math.max(Math.abs(baseline) * 0.008, 0.5)) {
    const pad = Math.max(Math.abs(baseline) * 0.01, 0.6);
    yMinE -= pad; yMaxE += pad;
  } else {
    yMinE -= rawSpanE * 0.14; yMaxE += rawSpanE * 0.14;
  }
  const ySpanE = Math.max(yMaxE - yMinE, 1e-9);
  const yAtE = v => padT + ((yMaxE - v) / ySpanE) * plotHE;

  const eqParts = [];
  if (eqSeries[0] && eqSeries[0].fill) {
    eqParts.push(`<defs><linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${eqSeries[0].color}" stop-opacity="0.22"/><stop offset="100%" stop-color="${eqSeries[0].color}" stop-opacity="0.01"/></linearGradient></defs>`);
  }
  for (let k = 0; k <= 4; k++) {
    const f = k / 4;
    const yv = yMaxE - f * ySpanE;
    const yp = padT + f * plotHE;
    const lbl = isOverview ? fmtNum(yv, 2) : (Math.abs(yv) >= 1000 ? fmtNum(yv, 0) : fmtNum(yv, 2));
    eqParts.push(`<line x1="${padL}" y1="${yp.toFixed(1)}" x2="${W - padR}" y2="${yp.toFixed(1)}" stroke="${gridColor}" stroke-width="1"/>`);
    eqParts.push(`<text x="${padL - 10}" y="${(yp + 4).toFixed(1)}" text-anchor="end" fill="${mutedColor}" font-size="11" font-family="ui-monospace,monospace">${lbl}</text>`);
  }
  const byE = yAtE(baseline);
  eqParts.push(`<line x1="${padL}" y1="${byE.toFixed(1)}" x2="${W - padR}" y2="${byE.toFixed(1)}" stroke="${mutedColor}" stroke-width="1.1" stroke-dasharray="5,5" opacity="0.7"/>`);

  eqSeries.forEach(s => {
    const pts = s.vals.map((v, i) => [xAt(i), yAtE(v)]);
    if (!pts.length) return;
    const dPath = pts.length === 1
      ? `M${padL},${pts[0][1].toFixed(1)} L${W - padR},${pts[0][1].toFixed(1)}`
      : pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    if (s.fill && pts.length > 1) {
      eqParts.push(`<path d="${dPath} L${pts[pts.length - 1][0].toFixed(1)},${padT + plotHE} L${pts[0][0].toFixed(1)},${padT + plotHE} Z" fill="url(#eqGrad)"/>`);
    }
    const dashAttr = s.dash ? ` stroke-dasharray="${s.dash}" opacity="0.82"` : '';
    eqParts.push(`<path d="${dPath}" fill="none" stroke="${s.color}" stroke-width="${s.width}" stroke-linejoin="round" stroke-linecap="round"${dashAttr}/>`);
    if (!s.dash) {
      const lp = pts[pts.length - 1];
      eqParts.push(`<circle cx="${lp[0].toFixed(1)}" cy="${lp[1].toFixed(1)}" r="3.8" fill="${s.color}"/>`);
    }
  });

  const tickCount = Math.min(5, tsList.length);
  const tickIdxs = tsList.length === 1
    ? [0]
    : [...new Set(Array.from({ length: tickCount }, (_, t) => Math.round(t * (tsList.length - 1) / (tickCount - 1))))];
  const buildXTicks = (height) => tickIdxs.map((idx, pos, arr) => {
    const shortTs = shortTimeLabel(tsList[idx]);
    const anchor = pos === 0 && arr.length > 1 ? 'start' : (pos === arr.length - 1 && arr.length > 1 ? 'end' : 'middle');
    return `<text x="${xAt(idx).toFixed(1)}" y="${height - 10}" text-anchor="${anchor}" fill="${mutedColor}" font-size="11" font-family="ui-monospace,monospace">${esc(shortTs)}</text>`;
  }).join('');

  eqParts.push(buildXTicks(HE));
  eqParts.push(`<g id="eq-ch-group" style="display:none"><line id="eq-ch-line" x1="0" y1="${padT}" x2="0" y2="${padT + plotHE}" stroke="${mutedColor}" stroke-width="1" stroke-dasharray="3,3"/>${eqSeries.map((s, idx) => `<circle id="eq-ch-dot-${idx}" cx="0" cy="0" r="4.2" fill="${s.color}" stroke="var(--surface)" stroke-width="1.8"/>`).join('')}</g>`);
  eqParts.push(`<rect id="eq-ch-overlay" x="${padL}" y="${padT}" width="${plotW}" height="${plotHE}" fill="transparent" style="cursor:crosshair"/>`);
  eqSvg.innerHTML = eqParts.join('');

  // ---------- 2. Standalone Underwater Drawdown Chart ----------
  const ddSeries = scopeData.series || [];
  const maxDdPct = Number(scopeData.max_drawdown_pct || 0);
  const curDdPct = Number(scopeData.current_drawdown_pct || 0);
  const peakIdx = scopeData.max_dd_peak_idx;
  const troughIdx = scopeData.max_dd_trough_idx;
  const recIdx = scopeData.max_dd_recovery_idx;

  const ddIntervalTxt = maxDdPct > 0
    ? `${shortTimeLabel(scopeData.max_dd_peak_time)} → ${shortTimeLabel(scopeData.max_dd_trough_time)}`
    : '尚无回撤区间';
  let recTxt = '无回撤（创新高）';
  let recCls = 'num-up';
  if (maxDdPct > 0) {
    if (scopeData.recovered) {
      const hrsTxt = scopeData.recovery_hours !== null && scopeData.recovery_hours !== undefined
        ? `（用时 ${fmtNum(scopeData.recovery_hours, 1)}h）`
        : '';
      recTxt = `已修复 · ${shortTimeLabel(scopeData.max_dd_recovery_time)}${hrsTxt}`;
      recCls = 'num-up';
    } else {
      recTxt = `水下修复中（已持续 ${scopeData.current_underwater_points || 0} 采样点）`;
      recCls = 'num-down';
    }
  }

  ddKpisEl.innerHTML = `
    <div class="dd-kpi-box">
      <div class="dk-k">历史最大回撤</div>
      <div class="dk-v ${maxDdPct > 5 ? 'num-down' : ''}">-${fmtNum(maxDdPct, 2)}%</div>
    </div>
    <div class="dd-kpi-box">
      <div class="dk-k">当前水下深度</div>
      <div class="dk-v ${curDdPct < 0 ? 'num-down' : 'num-up'}">${curDdPct === 0 ? '0.00% (新高)' : `${fmtNum(curDdPct, 2)}%`}</div>
    </div>
    <div class="dd-kpi-box">
      <div class="dk-k">最大回撤区间 (峰 → 谷)</div>
      <div class="dk-v">${esc(ddIntervalTxt)}</div>
    </div>
    <div class="dd-kpi-box">
      <div class="dk-k">修复速度 / 状态</div>
      <div class="dk-v ${recCls}">${esc(recTxt)}</div>
    </div>
  `;

  const minDdVal = ddSeries.length ? Math.min(0, ...ddSeries) : 0;
  const yMaxD = 0;
  const yMinD = Math.min(-1.0, minDdVal * 1.18);
  const ySpanD = Math.max(yMaxD - yMinD, 1e-9);
  const yAtD = v => padT + ((yMaxD - v) / ySpanD) * plotHD;
  const y0D = yAtD(0);

  const ddParts = [];
  ddParts.push(`<defs><linearGradient id="ddGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${downColor}" stop-opacity="0.06"/><stop offset="100%" stop-color="${downColor}" stop-opacity="0.34"/></linearGradient></defs>`);

  // Shaded Max Drawdown Window & Recovery Window
  if (maxDdPct > 0 && peakIdx !== null && troughIdx !== null && peakIdx !== undefined && troughIdx !== undefined) {
    const bx1 = xAt(peakIdx);
    const bx2 = xAt(troughIdx);
    ddParts.push(`<rect x="${Math.min(bx1, bx2).toFixed(1)}" y="${padT}" width="${Math.max(4, Math.abs(bx2 - bx1)).toFixed(1)}" height="${plotHD}" fill="${downColor}" opacity="0.11"/>`);
    if (recIdx !== null && recIdx !== undefined && recIdx > troughIdx) {
      const rx2 = xAt(recIdx);
      ddParts.push(`<rect x="${bx2.toFixed(1)}" y="${padT}" width="${Math.max(4, rx2 - bx2).toFixed(1)}" height="${plotHD}" fill="${upColor}" opacity="0.10"/>`);
    }
  }

  // Grid lines (0% at top down to yMinD)
  for (let k = 0; k <= 3; k++) {
    const f = k / 3;
    const yv = yMaxD - f * ySpanD;
    const yp = padT + f * plotHD;
    ddParts.push(`<line x1="${padL}" y1="${yp.toFixed(1)}" x2="${W - padR}" y2="${yp.toFixed(1)}" stroke="${gridColor}" stroke-width="${k === 0 ? 1.3 : 1}"/>`);
    ddParts.push(`<text x="${padL - 10}" y="${(yp + 4).toFixed(1)}" text-anchor="end" fill="${mutedColor}" font-size="11" font-family="ui-monospace,monospace">${yv.toFixed(2)}%</text>`);
  }

  // Underwater area & line
  const ddPts = ddSeries.map((v, i) => [xAt(i), yAtD(v)]);
  if (ddPts.length) {
    const ddPath = ddPts.length === 1
      ? `M${padL},${ddPts[0][1].toFixed(1)} L${W - padR},${ddPts[0][1].toFixed(1)}`
      : ddPts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    if (ddPts.length > 1) {
      ddParts.push(`<path d="${ddPath} L${ddPts[ddPts.length - 1][0].toFixed(1)},${y0D.toFixed(1)} L${ddPts[0][0].toFixed(1)},${y0D.toFixed(1)} Z" fill="url(#ddGrad)"/>`);
    }
    ddParts.push(`<path d="${ddPath}" fill="none" stroke="${downColor}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`);
  }

  // Max drawdown trough marker
  if (maxDdPct > 0 && troughIdx !== null && troughIdx !== undefined && ddPts[troughIdx]) {
    const [tx, ty] = ddPts[troughIdx];
    const anchor = tx > W - 180 ? 'end' : (tx < padL + 120 ? 'start' : 'middle');
    ddParts.push(`<circle cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="4.5" fill="${downColor}" stroke="var(--surface)" stroke-width="1.8"/>`);
    ddParts.push(`<text x="${tx.toFixed(1)}" y="${Math.min(HD - 36, ty + 15).toFixed(1)}" text-anchor="${anchor}" fill="${downColor}" font-size="11" font-weight="700" font-family="ui-monospace,monospace">最大回撤 -${fmtNum(maxDdPct, 2)}%</text>`);
  }

  ddParts.push(buildXTicks(HD));
  ddParts.push(`<g id="dd-ch-group" style="display:none"><line id="dd-ch-line" x1="0" y1="${padT}" x2="0" y2="${padT + plotHD}" stroke="${mutedColor}" stroke-width="1" stroke-dasharray="3,3"/><circle id="dd-ch-dot" cx="0" cy="0" r="4.2" fill="${downColor}" stroke="var(--surface)" stroke-width="1.8"/></g>`);
  ddParts.push(`<rect id="dd-ch-overlay" x="${padL}" y="${padT}" width="${plotW}" height="${plotHD}" fill="transparent" style="cursor:crosshair"/>`);
  ddSvg.innerHTML = ddParts.join('');

  // ---------- 3. Synchronized Crosshair Hover ----------
  const eqOverlay = eqSvg.querySelector('#eq-ch-overlay');
  const eqChGroup = eqSvg.querySelector('#eq-ch-group');
  const eqChLine = eqSvg.querySelector('#eq-ch-line');
  const ddOverlay = ddSvg.querySelector('#dd-ch-overlay');
  const ddChGroup = ddSvg.querySelector('#dd-ch-group');
  const ddChLine = ddSvg.querySelector('#dd-ch-line');
  const ddChDot = ddSvg.querySelector('#dd-ch-dot');

  function syncHover(clientX, sourceSvg) {
    const rect = sourceSvg.getBoundingClientRect();
    if (!rect.width) return;
    const relX = ((clientX - rect.left) / rect.width) * W;
    const clamped = Math.max(padL, Math.min(W - padR, relX));
    const ratio = (clamped - padL) / plotW;
    const idx = tsList.length <= 1 ? 0 : Math.round(ratio * (tsList.length - 1));
    const px = xAt(idx);

    eqChGroup.style.display = 'block';
    eqChLine.setAttribute('x1', px);
    eqChLine.setAttribute('x2', px);
    eqSeries.forEach((s, si) => {
      const dot = eqSvg.querySelector(`#eq-ch-dot-${si}`);
      if (dot && s.vals[idx] !== undefined) {
        dot.setAttribute('cx', px);
        dot.setAttribute('cy', yAtE(s.vals[idx]));
      }
    });

    ddChGroup.style.display = 'block';
    ddChLine.setAttribute('x1', px);
    ddChLine.setAttribute('x2', px);
    if (ddSeries[idx] !== undefined) {
      ddChDot.setAttribute('cx', px);
      ddChDot.setAttribute('cy', yAtD(ddSeries[idx]));
    }

    const r = rows[idx] || { timestamp: tsList[idx] };
    const ddVal = ddSeries[idx] ?? 0;
    let eqBody = `<div class="tt-time">${esc(tsList[idx])} (CST)</div>`;
    if (isOverview) {
      const navV = (scopeData.nav || [])[idx] ?? 100;
      const aRet = (scopeData.a_return_pct || [])[idx] ?? 0;
      const oRet = (scopeData.okx_return_pct || [])[idx] ?? 0;
      eqBody += `<div class="tt-row"><span>综合净值</span><strong>${fmtNum(navV, 2)} (${fmtSigned(navV - 100, 2, '%')})</strong></div>`;
      eqBody += `<div class="tt-row"><span>A股 收益</span><span class="${clsSign(aRet)}">${fmtSigned(aRet, 2, '%')}</span></div>`;
      eqBody += `<div class="tt-row"><span>OKX 收益</span><span class="${clsSign(oRet)}">${fmtSigned(oRet, 2, '%')}</span></div>`;
      eqBody += `<div class="tt-row"><span>水下回撤</span><span class="${ddVal < 0 ? 'num-down' : 'num-up'}">${fmtNum(ddVal, 2)}%</span></div>`;
    } else {
      const isOkx = scope === 'okx';
      const eqVal = (scopeData.equity || [])[idx] ?? (isOkx ? r.okx_equity : r.a_share_equity);
      const retV = (scopeData.return_pct || [])[idx] ?? 0;
      const posCnt = isOkx ? (r.okx_positions ?? 0) : (r.a_share_positions ?? 0);
      const u = isOkx ? 'USDT' : '元';
      eqBody += `<div class="tt-row"><span>总资产</span><strong>${fmtNum(eqVal, 2)} ${u}</strong></div>`;
      eqBody += `<div class="tt-row"><span>累计收益</span><span class="${clsSign(retV)}">${fmtSigned(retV, 2, '%')}</span></div>`;
      eqBody += `<div class="tt-row"><span>水下回撤</span><span class="${ddVal < 0 ? 'num-down' : 'num-up'}">${fmtNum(ddVal, 2)}%</span></div>`;
      eqBody += `<div class="tt-row"><span>在仓笔数</span><span>${posCnt} 笔</span></div>`;
    }

    const placeTip = (tip, stage, htmlStr) => {
      tip.innerHTML = htmlStr;
      tip.style.display = 'block';
      const stRect = stage.getBoundingClientRect();
      const tipW = tip.offsetWidth || 200;
      let left = (clientX - stRect.left) + 14;
      if (left + tipW > stRect.width - 8) left = (clientX - stRect.left) - tipW - 14;
      tip.style.left = `${Math.max(8, left)}px`;
      tip.style.top = '10px';
    };

    if (sourceSvg === eqSvg) {
      placeTip(eqTip, eqStage, eqBody);
      ddTip.style.display = 'none';
    } else {
      const ddBody = `
        <div class="tt-time">${esc(tsList[idx])} (CST)</div>
        <div class="tt-row"><span>水下回撤深度</span><strong class="${ddVal < 0 ? 'num-down' : 'num-up'}">${fmtNum(ddVal, 2)}%</strong></div>
        <div class="tt-row"><span>历史最大回撤</span><span class="num-down">-${fmtNum(maxDdPct, 2)}%</span></div>
      `;
      placeTip(ddTip, ddStage, ddBody);
      eqTip.style.display = 'none';
    }
  }

  function clearHover() {
    eqChGroup.style.display = 'none';
    ddChGroup.style.display = 'none';
    eqTip.style.display = 'none';
    ddTip.style.display = 'none';
  }

  eqOverlay.addEventListener('mousemove', e => syncHover(e.clientX, eqSvg));
  eqOverlay.addEventListener('touchstart', e => { if (e.touches[0]) syncHover(e.touches[0].clientX, eqSvg); }, { passive: true });
  eqOverlay.addEventListener('touchmove', e => { if (e.touches[0]) syncHover(e.touches[0].clientX, eqSvg); }, { passive: true });
  eqOverlay.addEventListener('mouseleave', clearHover);

  ddOverlay.addEventListener('mousemove', e => syncHover(e.clientX, ddSvg));
  ddOverlay.addEventListener('touchstart', e => { if (e.touches[0]) syncHover(e.touches[0].clientX, ddSvg); }, { passive: true });
  ddOverlay.addEventListener('touchmove', e => { if (e.touches[0]) syncHover(e.touches[0].clientX, ddSvg); }, { passive: true });
  ddOverlay.addEventListener('mouseleave', clearHover);
}

function renderSectorDistribution() {
  const wrap = document.getElementById('sector-dist-wrap');
  if (STATE.posMarket !== 'all' && STATE.posMarket !== 'a_share') {
    wrap.innerHTML = '';
    return;
  }
  const sd = STATE.data.sector_distribution;
  if (!sd) {
    wrap.innerHTML = '';
    return;
  }
  const limit = sd.sat_max_per_sector || 1;
  const isStaggered = Boolean(sd.sat_staggered_enabled);
  const totalSlots = sd.sat_total_slots || sd.sat_top_k || 2;
  const satMap = {};
  (sd.sat_sectors || []).forEach(x => { satMap[x.sector] = x; });
  const allSectors = [...new Set([...(sd.pool_sectors || []), ...Object.keys(satMap)])];

  const compliancePill = sd.all_compliant
    ? `<span class="pill up sm">✅ 合规 · ${isStaggered ? `桶内同行业限 ${limit} 只` : `同行业限 ${limit} 只`}</span>`
    : `<span class="pill down sm">⚠️ 同行业超限告警</span>`;

  const chipsHtml = allSectors.map(sec => {
    const info = satMap[sec];
    if (!info) {
      return `<span class="sector-chip">${esc(sec)} <span>0/${limit}</span></span>`;
    }
    const cls = info.compliant ? 'occupied' : 'violated';
    const names = (info.symbols || []).map(s => `${s.name}${s.tranche_id ? `[${s.tranche_id}]` : ''} ${Number(s.weight_pct || 0).toFixed(1)}%`).join('、');
    const countTxt = isStaggered ? `${info.count}笔` : `${info.count}/${limit}`;
    return `<span class="sector-chip ${cls}">${esc(sec)} ${esc(countTxt)} <span class="sc-names">· ${esc(names)}</span></span>`;
  }).join('');

  let refHtml = '';
  if ((sd.sat_positions_count || 0) === 0 && (sd.all_a_share_sectors || []).length > 0) {
    const curTxt = sd.all_a_share_sectors
      .map(x => `${x.sector}(${(x.symbols || []).map(s => s.name).join('、')})`)
      .join(' ｜ ');
    refHtml = `<div class="sector-ref-line">当前尚未进入卫星龙头轮动持仓；现有 A 股持仓行业参考：${esc(curTxt)}</div>`;
  }

  wrap.innerHTML = `
    <div class="sector-panel">
      <div class="sector-panel-head">
        <span>A 股卫星龙头桶${isStaggered ? '（S0+S1 错峰双子桶）' : ''} · 行业标签分布（已占 ${sd.sat_positions_count || 0} / ${totalSlots} 席）</span>
        ${compliancePill}
      </div>
      <div class="sector-chips">${chipsHtml}</div>
      ${refHtml}
    </div>
  `;
}

function fmtCopyPrice(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '0';
  const a = Math.abs(n);
  if (a === 0) return '0';
  if (a >= 1000) return n.toFixed(2);
  if (a >= 10) return n.toFixed(3);
  if (a >= 1) return n.toFixed(4);
  if (a >= 0.01) return n.toFixed(5);
  const digits = Math.min(10, Math.max(5, -Math.floor(Math.log10(a)) + 3));
  return n.toFixed(digits);
}

function copyBtnHtml(rawVal, label = '复制') {
  const val = String(rawVal ?? '').trim();
  if (!val) return '';
  return `<button type="button" class="copy-btn" data-copy="${esc(val)}" title="复制 ${esc(val)}">${esc(label)}</button>`;
}

function copyTextToClipboard(text, btnEl) {
  const finish = () => {
    if (!btnEl) return;
    const orig = btnEl.dataset.origLabel || btnEl.textContent || '复制';
    btnEl.dataset.origLabel = orig;
    btnEl.textContent = '已复制';
    btnEl.classList.add('copied');
    clearTimeout(btnEl._copyTimer);
    btnEl._copyTimer = setTimeout(() => {
      btnEl.textContent = orig;
      btnEl.classList.remove('copied');
    }, 1600);
  };
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    navigator.clipboard.writeText(text).then(finish).catch(() => {
      fallbackCopyText(text);
      finish();
    });
  } else {
    fallbackCopyText(text);
    finish();
  }
}

function fallbackCopyText(text) {
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand('copy'); } catch (_) {}
  document.body.removeChild(ta);
}

function resolveOrderGuide(p) {
  if (p && p.order_guide && typeof p.order_guide === 'object') {
    return p.order_guide;
  }
  const isLong = p.side !== 'short';
  const sign = isLong ? 1 : -1;
  const entry = Number(p.entry_price || 0);
  const last = Number(p.last_price || entry);
  const extreme = Number(p.extreme_price || last);
  const hardStop = Number(p.trail_stop || p.init_stop || 0);
  const initStop = Number(p.init_stop || hardStop);
  const initRisk = Number(p.init_risk || 0) > 0 ? Number(p.init_risk) : Math.abs(entry - initStop);
  const lastAtr = Math.max(Number(p.last_atr || 0), 0);
  const isRot = Boolean(
    p.is_rotation ||
    p.rotation_type ||
    p.source_tag === 'US-D4-MomRot' ||
    p.source_tag === 'A-Core-ETF-Rot' ||
    p.source_tag === 'A-Sat-Stock-Rot'
  );
  const majorSyms = new Set(['BTC-USDT-SWAP', 'ETH-USDT-SWAP']);
  let mode = 'standard';
  if (isRot) mode = 'rotation';
  else if (p.market === 'okx_crypto') mode = majorSyms.has(p.symbol) ? 'crypto_major' : 'crypto_alt';

  const curPct = entry > 0 ? ((last - entry) / entry * 100 * sign) : 0;
  const extPct = entry > 0 ? ((extreme - entry) / entry * 100 * sign) : 0;
  const curR = initRisk > 0 ? ((last - entry) / initRisk * sign) : 0;
  const extR = initRisk > 0 ? ((extreme - entry) / initRisk * sign) : 0;
  const px = v => (entry > 0 ? Math.max(v, 0) : 0);
  const beOffset = entry > 0 ? Math.max(entry * 0.0035, 0.25 * initRisk) : 0;
  const altTrigPct = 15.0;
  const altLockPct = 10.0;
  const altActivated = mode === 'crypto_alt' && extPct >= altTrigPct;
  return {
    mode,
    hard_stop: hardStop,
    init_stop: initStop,
    cur_r: curR,
    ext_r: extR,
    cur_pct: curPct,
    ext_pct: extPct,
    partial_r: 1.2,
    r12_trigger: px(entry + sign * 1.2 * initRisk),
    r12_lock: px(entry + sign * beOffset),
    r20_trigger: px(entry + sign * 2.0 * initRisk),
    r20_lock: px(entry + sign * 1.0 * initRisk),
    r30_trigger: px(entry + sign * 3.0 * initRisk),
    r30_lock: px(entry + sign * 2.0 * initRisk),
    trail_atr_mult: 3.0,
    trail_atr_mult_tight: 2.5,
    trail_atr_3: lastAtr * 3.0,
    trail_atr_25: lastAtr * 2.5,
    alt_trigger_pct: mode === 'crypto_alt' ? altTrigPct : null,
    alt_lock_pct: mode === 'crypto_alt' ? altLockPct : null,
    alt_trigger_price: mode === 'crypto_alt' ? px(entry * (1 + sign * altTrigPct / 100)) : null,
    alt_activated: altActivated,
    alt_current_cap: altActivated ? px(extreme * (1 - sign * altLockPct / 100)) : null,
  };
}

function openOrderGuideModal(pos) {
  STATE.activePosition = pos;
  const modal = document.getElementById('order-guide-modal');
  const og = resolveOrderGuide(pos);
  const isLong = pos.side !== 'short';
  const sideCn = isLong ? '做多' : '做空';
  const sideCls = isLong ? 'up' : 'down';
  const levVal = Math.max(1, Math.round(Number(pos.leverage || 1)));
  const levTxt = pos.account === 'okx' ? `${levVal}x` : '现货 1x';
  const entryP = Number(pos.entry_price || 0);
  const lastP = Number(pos.last_price || entryP);
  const extremeP = Number(pos.extreme_price || lastP);
  const initRisk = Number(pos.init_risk || 0) > 0
    ? Number(pos.init_risk)
    : Math.abs(entryP - Number(og.init_stop || pos.init_stop || 0));
  const lastAtr = Math.max(Number(pos.last_atr || 0), 0);
  const curPct = Number(og.cur_pct || 0);
  const extPct = Number(og.ext_pct || 0);
  const curR = Number(og.cur_r || 0);
  const extR = Number(og.ext_r || 0);
  const modeMeta = {
    crypto_alt: { label: '山寨币 · 比例追踪', cls: 'half' },
    crypto_major: { label: '主流币 · ATR价距', cls: 'lock' },
    rotation: { label: '低频轮动', cls: 'rot' },
    standard: { label: '标准趋势', cls: 'neutral' },
  }[og.mode] || { label: '挂单指引', cls: 'neutral' };

  document.getElementById('og-title').innerHTML = `
    <h3>${esc(pos.name)} <span style="color:var(--muted);font-weight:500;font-size:14px">${esc(pos.symbol)}</span></h3>
    <span class="pill neutral sm">${esc(pos.market_label || pos.market)}</span>
    <span class="pill ${sideCls} sm">${sideCn} ${esc(levTxt)}</span>
    <span class="pill ${modeMeta.cls} sm">${esc(modeMeta.label)}</span>
  `;

  const stopTsTxt = pos.stop_updated_ts
    ? ` ｜ 止损更新 ${new Date(Number(pos.stop_updated_ts)).toLocaleString('zh-CN', { hour12: false, month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' })}`
    : '';
  document.getElementById('og-meta').textContent =
    `建仓 ${pos.entry_time || '—'} ｜ ${pos.entry_tag || '—'} ｜ 仓位 ${fmtNum(pos.margin_used, 0)} ${pos.short_unit || 'U'} (${Number(pos.weight_pct || 0).toFixed(1)}%)${stopTsTxt}`;

  const isRotation = og.mode === 'rotation';
  const isAShare = pos.market === 'a_share' || pos.account === 'a_share';
  const partialR = Number(og.partial_r || 1.2);
  const closeActionCn = isLong ? '卖出平多' : '买入平空';
  const closeDirHint = isLong ? '多单→卖出平多' : '空单→买入平空';

  // Block 1: 当前状态
  const atrBoxVal = lastAtr > 0
    ? `<span>${fmtPrice(lastAtr)}</span>${copyBtnHtml(fmtCopyPrice(lastAtr))}`
    : `<span style="color:var(--muted)">暂缺</span>`;
  const atrBoxSub = lastAtr > 0
    ? `${og.trail_atr_mult || 3}×=${fmtPrice(og.trail_atr_3)} · ${og.trail_atr_mult_tight || 2.5}×=${fmtPrice(og.trail_atr_25)}`
    : '待下轮巡检写入最新 ATR';
  const statusPillHtml = isRotation
    ? '<span class="pill rot sm">🔄 低频轮动持有</span>'
    : `<span class="pill ${pos.be_moved ? 'lock' : 'neutral'} sm">${pos.be_moved ? '🔒 已脱离成本锁盈' : '初始风控阶段'}</span>`;
  const statusExtraBoxesHtml = isRotation
    ? `
        <div class="og-stat-box">
          <div class="k-label">当前浮盈（价格%）</div>
          <div class="k-val ${clsSign(curPct)}">${fmtSigned(curPct, 2, '%')}</div>
          <div class="k-sub">账面 ${fmtSigned(pos.unrealized_pnl, 2)} ${esc(pos.short_unit || '')} (${fmtSigned(pos.return_on_margin_pct, 2, '%')})</div>
        </div>
        <div class="og-stat-box">
          <div class="k-label">历史最大浮盈（ext）</div>
          <div class="k-val ${clsSign(extPct)}">${fmtSigned(extPct, 2, '%')}</div>
          <div class="k-sub">轮动仓位不按 R 倍数机械锁盈</div>
        </div>
        <div class="og-stat-box">
          <div class="k-label">退出机制</div>
          <div class="k-val" style="font-size:13px"><span>${esc(pos.rotation_rule || '定期调仓 + EMA60门控')}</span></div>
          <div class="k-sub">不执行盘中机械止损 / 无移动止盈</div>
        </div>
        <div class="og-stat-box">
          <div class="k-label">交易规则与约束</div>
          <div class="k-val" style="font-size:13px"><span>${isAShare ? 'A股现货 · 严格 T+1' : 'OKX 永续 · 1x 纯多头'}</span></div>
          <div class="k-sub">${isAShare ? '买入当日不可卖出，退出顺延次交易日' : '无杠杆轮动，避免周末薄盘插针扫损'}</div>
        </div>
      `
    : `
        <div class="og-stat-box">
          <div class="k-label">当前浮盈（价格% / R倍数）</div>
          <div class="k-val ${clsSign(curPct)}">${fmtSigned(curPct, 2, '%')} / ${fmtSigned(curR, 2)}R</div>
          <div class="k-sub">账面 ${fmtSigned(pos.unrealized_pnl, 2)} ${esc(pos.short_unit || '')} (${fmtSigned(pos.return_on_margin_pct, 2, '%')})</div>
        </div>
        <div class="og-stat-box">
          <div class="k-label">历史最大浮盈（ext）</div>
          <div class="k-val ${clsSign(extPct)}">${fmtSigned(extPct, 2, '%')} / ${fmtSigned(extR, 2)}R</div>
          <div class="k-sub">阶段锁盈档位：${Number(pos.step_lock_level || 0) > 0 ? `${pos.step_lock_level}R 阶梯` : (pos.be_moved ? '已保本' : '未触发')}</div>
        </div>
        <div class="og-stat-box">
          <div class="k-label">1R 风险距</div>
          <div class="k-val"><span>${fmtPrice(initRisk)}</span>${initRisk > 0 ? copyBtnHtml(fmtCopyPrice(initRisk)) : ''}</div>
          <div class="k-sub">初始止损 ${fmtPrice(og.init_stop)}</div>
        </div>
        <div class="og-stat-box">
          <div class="k-label">最新 ATR（4H/LTF）</div>
          <div class="k-val">${atrBoxVal}</div>
          <div class="k-sub">${esc(atrBoxSub)}</div>
        </div>
      `;
  const statusHtml = `
    <div class="og-section">
      <div class="og-section-head">
        <div class="og-section-title"><span class="og-step-num">1</span>当前状态</div>
        ${statusPillHtml}
      </div>
      <div class="og-status-grid">
        <div class="og-stat-box">
          <div class="k-label">入场价 → 现价</div>
          <div class="k-val"><span>${fmtPrice(entryP)} → ${fmtPrice(lastP)}</span></div>
          <div class="k-sub">${sideCn} · ${esc(levTxt)} · 名义 ${fmtNum(pos.notional, 0)} ${esc(pos.short_unit || '')}</div>
        </div>
        <div class="og-stat-box">
          <div class="k-label">持仓极值价（${isLong ? '最高' : '最低'}）</div>
          <div class="k-val"><span>${fmtPrice(extremeP)}</span>${copyBtnHtml(fmtCopyPrice(extremeP))}</div>
          <div class="k-sub">${isRotation ? '持仓期间极值参考价' : '用于计算最大浮盈与移动止盈线'}</div>
        </div>
        ${statusExtraBoxesHtml}
      </div>
    </div>
  `;

  // Block 2: 分市场实盘操作步骤 / 轮动退出说明
  const hardStopStr = fmtCopyPrice(og.hard_stop);
  const cryptoSafetyBannerHtml = `
    <div class="og-warn-banner" style="margin-top:0">
      <span>🛡️ 币圈实盘挂单防呆必检：<strong>逐仓模式</strong> ｜ 平仓方向选 <strong>${closeDirHint}</strong>（${closeActionCn}）｜ 必须勾选 <strong>只减仓（Reduce-Only）</strong>；第 1 单与第 2 单两张保护单同时存在时，任一触发后需及时撤销另一单。</span>
    </div>
  `;
  const cryptoOrderGuardNote = `逐仓模式 · 方向选「${closeActionCn}」（${closeDirHint}）· 必须勾选「只减仓（Reduce-Only）」`;

  let stepsSectionTitle = 'OKX 实盘挂单操作步骤';
  if (isAShare) {
    stepsSectionTitle = isRotation ? 'A 股现货轮动管理与退出说明' : 'A 股现货实盘风控参考';
  } else if (isRotation) {
    stepsSectionTitle = 'OKX 美股永续轮动管理与退出说明';
  }

  let stepsContentHtml = '';
  if (og.mode === 'crypto_alt') {
    const trigPct = Number(og.alt_trigger_pct ?? 15);
    const lockPct = Number(og.alt_lock_pct ?? 10);
    const trigPxStr = fmtCopyPrice(og.alt_trigger_price);
    const protectPx = og.alt_current_cap || og.hard_stop;
    const protectPxStr = fmtCopyPrice(protectPx);
    const actBanner = og.alt_activated
      ? `
        <div class="og-highlight-banner">
          <span>✅ 已激活山寨峰顶锁盈（历史最大浮盈 +${fmtNum(extPct, 2)}% ≥ ${trigPct}%），当前追踪保护线：</span>
          <span class="og-inline-val"><strong>${fmtPrice(protectPx)}</strong>${copyBtnHtml(protectPxStr)}</span>
        </div>
        <div class="og-warn-banner">
          <span>⚠️ OKX 原生移动单不回看激活前历史高点，补挂请直接将当前保护线设为普通止损单（${closeActionCn} · 只减仓 Reduce-Only）：</span>
          <span class="og-inline-val"><strong>${fmtPrice(protectPx)}</strong>${copyBtnHtml(protectPxStr)}</span>
        </div>
      `
      : `<div class="og-sub-note">当前历史最大浮盈 ${fmtSigned(extPct, 2, '%')}，未达 ${trigPct}% 激活线；提前挂好第 2 单即可自动等待激活。两张保护单同时存在时，任一触发后需及时撤销另一单。</div>`;
    stepsContentHtml = `
      <div class="og-order-list">
        ${cryptoSafetyBannerHtml}
        <div class="og-order-card">
          <div class="og-order-head">
            <span>第 1 单 · 普通止损单（逐仓 · ${closeActionCn} · 100% 仓位）</span>
            <span class="pill ${pos.be_moved ? 'lock' : 'down'} sm">${pos.be_moved ? '兜底防暴跌 / 已锁盈' : '兜底防暴跌 / 锁盈'}</span>
          </div>
          <div class="og-param-grid">
            <div class="og-param-item">
              <div class="og-param-label">触发价格（止损价）</div>
              <div class="og-val-row"><span>${fmtPrice(og.hard_stop)}</span>${copyBtnHtml(hardStopStr)}</div>
              <div class="og-param-note">委托类型选「市价」，数量 100% 全平；${cryptoOrderGuardNote}</div>
            </div>
            <div class="og-param-item">
              <div class="og-param-label">风控演进与阶梯同步</div>
              <div class="og-val-row" style="font-size:13px;font-weight:600"><span>${pos.be_moved ? '当前已上移锁盈止损' : '初始硬止损兜底'}</span></div>
              <div class="og-param-note">初始止损 ${fmtPrice(og.init_stop)} → 当前生效 ${fmtPrice(og.hard_stop)}（触及下方 R 阶梯或峰顶锁盈后同步上移）</div>
            </div>
          </div>
          <div class="og-step-ref-grid">
            <div class="og-param-item">
              <div class="og-param-label">${partialR}R 保本（触发 → 锁盈）</div>
              <div class="og-val-row" style="font-size:12.5px"><span>${fmtPrice(og.r12_trigger)} → ${fmtPrice(og.r12_lock)}</span>${copyBtnHtml(fmtCopyPrice(og.r12_lock), '复制锁位')}</div>
            </div>
            <div class="og-param-item">
              <div class="og-param-label">2R 锁 1R（触发 → 锁盈）</div>
              <div class="og-val-row" style="font-size:12.5px"><span>${fmtPrice(og.r20_trigger)} → ${fmtPrice(og.r20_lock)}</span>${copyBtnHtml(fmtCopyPrice(og.r20_lock), '复制锁位')}</div>
            </div>
            <div class="og-param-item">
              <div class="og-param-label">3R 锁 2R（触发 → 锁盈）</div>
              <div class="og-val-row" style="font-size:12.5px"><span>${fmtPrice(og.r30_trigger)} → ${fmtPrice(og.r30_lock)}</span>${copyBtnHtml(fmtCopyPrice(og.r30_lock), '复制锁位')}</div>
            </div>
          </div>
        </div>

        <div class="og-order-card">
          <div class="og-order-head">
            <span>第 2 单 · 移动止盈止损（逐仓 · ${closeActionCn} · 选【比例】· 100% 仓位）</span>
            <span class="pill half sm">山寨币专用 · 比例回调</span>
          </div>
          <div class="og-param-grid">
            <div class="og-param-item">
              <div class="og-param-label">激活价格（${isLong ? '+' : '-'}${trigPct}% 激活）</div>
              <div class="og-val-row"><span>${fmtPrice(og.alt_trigger_price)}</span>${copyBtnHtml(trigPxStr)}</div>
              <div class="og-param-note">价格触达后开始跟踪极值并动态移动止盈；${cryptoOrderGuardNote}</div>
            </div>
            <div class="og-param-item">
              <div class="og-param-label">回调幅度（比例）</div>
              <div class="og-val-row"><span>${lockPct}%</span>${copyBtnHtml(String(lockPct))}</div>
              <div class="og-param-note">OKX 移动止盈选择「比例」模式填入 ${lockPct}；两张保护单同时存在时，任一触发后需及时撤销另一单</div>
            </div>
          </div>
          ${actBanner}
        </div>
      </div>
    `;
  } else if (og.mode === 'crypto_major') {
    const r12Str = fmtCopyPrice(og.r12_trigger);
    const multBase = Number(og.trail_atr_mult || 3.0);
    const multTight = Number(og.trail_atr_mult_tight || 2.5);
    const isTight = extR >= 3.0;
    const activeGap = isTight ? Number(og.trail_atr_25 || 0) : Number(og.trail_atr_3 || 0);
    const activeGapStr = fmtCopyPrice(activeGap);
    const gapBoxHtml = lastAtr > 0
      ? `
        <div class="og-param-item">
          <div class="og-param-label">回调价距（${isTight ? `已收紧 ${multTight}×ATR` : `常规 ${multBase}×ATR`}）</div>
          <div class="og-val-row"><span>${fmtPrice(activeGap)}</span>${copyBtnHtml(activeGapStr)}</div>
          <div class="og-param-note">${isTight
            ? `常规 ${multBase}×ATR 为 ${fmtPrice(og.trail_atr_3)}`
            : `达到 3.0R 后收紧为 ${multTight}×ATR = ${fmtPrice(og.trail_atr_25)}`}；两张保护单任一触发后需及时撤销另一单</div>
        </div>
      `
      : `
        <div class="og-param-item">
          <div class="og-param-label">回调价距（ATR 价距）</div>
          <div class="og-val-row" style="font-size:13px;color:var(--warn)"><span>暂缺 ATR</span></div>
          <div class="og-param-note">暂缺 ATR，待下轮巡检更新后自动给出 ${multBase}×/${multTight}×ATR 价距</div>
        </div>
      `;
    let extraBanner = '';
    if (lastAtr > 0 && isTight) {
      extraBanner = `
        <div class="og-warn-banner">
          <span>⚡ 历史最大浮盈已达 ${fmtNum(extR, 2)}R (≥ 3.0R)，请将回调价距收紧为 ${multTight}×ATR：</span>
          <span class="og-inline-val"><strong>${fmtPrice(og.trail_atr_25)}</strong>${copyBtnHtml(fmtCopyPrice(og.trail_atr_25))}</span>
        </div>
      `;
    } else if (lastAtr > 0) {
      extraBanner = `
        <div class="og-sub-note">
          3.0R 收紧档备用价距（${multTight}×ATR）：
          <span class="og-inline-val"><strong>${fmtPrice(og.trail_atr_25)}</strong>${copyBtnHtml(fmtCopyPrice(og.trail_atr_25))}</span>
        </div>
      `;
    } else {
      extraBanner = `<div class="og-warn-banner"><span>⚠️ 暂缺最新 ATR 数据（旧仓位首次升级），待下轮巡检自动补齐 ATR 后即可直接复制价距。</span></div>`;
    }
    stepsContentHtml = `
      <div class="og-order-list">
        ${cryptoSafetyBannerHtml}
        <div class="og-order-card">
          <div class="og-order-head">
            <span>第 1 单 · 普通止损单（逐仓 · ${closeActionCn} · 100% 仓位）</span>
            <span class="pill ${pos.be_moved ? 'lock' : 'down'} sm">${pos.be_moved ? '兜底防暴跌 / 已锁盈' : '兜底防暴跌 / 锁盈'}</span>
          </div>
          <div class="og-param-grid">
            <div class="og-param-item">
              <div class="og-param-label">触发价格（止损价）</div>
              <div class="og-val-row"><span>${fmtPrice(og.hard_stop)}</span>${copyBtnHtml(hardStopStr)}</div>
              <div class="og-param-note">委托类型选「市价」，数量 100% 全平；${cryptoOrderGuardNote}</div>
            </div>
            <div class="og-param-item">
              <div class="og-param-label">止损演进</div>
              <div class="og-val-row" style="font-size:13px;font-weight:600"><span>${fmtPrice(og.init_stop)} → ${fmtPrice(og.hard_stop)}</span></div>
              <div class="og-param-note">突破 ${partialR}R/2R/3R 阶梯后同步抬高第 1 单止损价</div>
            </div>
          </div>
        </div>

        <div class="og-order-card">
          <div class="og-order-head">
            <span>第 2 单 · 移动止盈止损（逐仓 · ${closeActionCn} · 选【价距】· 100% 仓位）</span>
            <span class="pill lock sm">主流币专用 · ATR 价距</span>
          </div>
          <div class="og-param-grid">
            <div class="og-param-item">
              <div class="og-param-label">激活价格（${partialR}R 激活）</div>
              <div class="og-val-row"><span>${fmtPrice(og.r12_trigger)}</span>${copyBtnHtml(r12Str)}</div>
              <div class="og-param-note">价格触达 ${partialR}R 后开启吊灯移动追踪；${cryptoOrderGuardNote}</div>
            </div>
            ${gapBoxHtml}
          </div>
          ${extraBanner}
        </div>
      </div>
    `;
  } else if (isRotation) {
    const ruleTxt = pos.rotation_rule || '双周/月度动量轮动';
    const rotDetailNote = isAShare
      ? 'A 股现货严格 T+1（买入当日不可卖出，触发调仓或 510300 跌破 EMA60 防守退出时自动顺延至次交易日执行），无需挂盘中机械止损单。'
      : '请勿挂盘中机械止损单或移动止盈单，避免美股永续周末/盘外薄盘插针扫损；仅在美股常规盘按双周调仓或 SPY 连续 2 日跌破 EMA60 提前防守信号执行平仓。';
    const pendTxt = pos.pending_rot_exit ? `<div class="og-warn-banner" style="margin-top:10px"><span>⏳ 待 T+1 平仓原因：${esc(pos.pending_rot_exit)}</span></div>` : '';
    stepsContentHtml = `
      <div class="og-info-banner">
        <strong>策略主循环不对美股/A股轮动仓执行盘中 -15% 机械止损，仅靠定期调仓 + 大盘 EMA60 门控退出（美股含 SPY 连续 2 日跌破 EMA60 提前防守；A 股现货严格 T+1）。</strong>
        <div style="margin-top:6px;font-size:12px;color:var(--ink-soft)">
          ${esc(rotDetailNote)}
        </div>
        <div style="margin-top:6px;font-size:12px;color:var(--ink-soft)">
          当前退出机制：<code>${esc(ruleTxt)}</code>${pos.tranche_id ? ` ｜ 子桶：<code>${esc(pos.tranche_id)}</code>` : ''}${pos.sector ? ` ｜ 行业标签：<code>${esc(pos.sector)}</code>` : ''}
        </div>
      </div>
      ${pendTxt}
    `;
  } else {
    const r12Str = fmtCopyPrice(og.r12_trigger);
    stepsContentHtml = `
      <div class="og-order-list">
        <div class="og-order-card">
          <div class="og-order-head">
            <span>止损与追踪参考</span>
            <span class="pill neutral sm">标准趋势仓位</span>
          </div>
          <div class="og-param-grid">
            <div class="og-param-item">
              <div class="og-param-label">当前生效止损价</div>
              <div class="og-val-row"><span>${fmtPrice(og.hard_stop)}</span>${copyBtnHtml(hardStopStr)}</div>
              <div class="og-param-note">初始硬止损 ${fmtPrice(og.init_stop)}</div>
            </div>
            <div class="og-param-item">
              <div class="og-param-label">${partialR}R 保本激活价</div>
              <div class="og-val-row"><span>${fmtPrice(og.r12_trigger)}</span>${copyBtnHtml(r12Str)}</div>
              <div class="og-param-note">${lastAtr > 0 ? `3×ATR 价距 ${fmtPrice(og.trail_atr_3)}` : '暂缺 ATR 待下轮巡检更新'}</div>
            </div>
          </div>
        </div>
      </div>
    `;
  }

  const stepsHtml = `
    <div class="og-section">
      <div class="og-section-head">
        <div class="og-section-title"><span class="og-step-num">2</span>${esc(stepsSectionTitle)}</div>
        <span class="pill ${modeMeta.cls} sm">${esc(modeMeta.label)}</span>
      </div>
      ${stepsContentHtml}
    </div>
  `;

  // Block 3: R 倍数阶梯参考表（仅趋势策略显示；轮动仓位不按 R 倍数机械止损，避免误导）
  let ladderHtml = '';
  if (!isRotation) {
    const r12Reached = extR >= partialR || Boolean(pos.be_moved);
    const r20Reached = extR >= 2.0 || Number(pos.step_lock_level || 0) >= 2;
    const r30Reached = extR >= 3.0 || Number(pos.step_lock_level || 0) >= 3;
    const ladderRows = [
      {
        label: `${partialR}R 保本`,
        desc: '脱离成本 + 手续费缓冲',
        trig: og.r12_trigger,
        lock: og.r12_lock,
        reached: r12Reached,
      },
      {
        label: '2.0R 锁 1R',
        desc: '阶梯上移锁定 1R 利润',
        trig: og.r20_trigger,
        lock: og.r20_lock,
        reached: r20Reached,
      },
      {
        label: '3.0R 锁 2R',
        desc: '锁 2R + 吊灯收紧至 2.5×ATR',
        trig: og.r30_trigger,
        lock: og.r30_lock,
        reached: r30Reached,
      },
    ];
    ladderHtml = `
      <div class="og-section">
        <div class="og-section-head">
          <div class="og-section-title"><span class="og-step-num">3</span>R 倍数阶梯参考表</div>
          <span class="pill neutral sm">1R = ${fmtPrice(initRisk)}</span>
        </div>
        <div class="table-wrap">
          <table class="og-ladder-table">
            <thead>
              <tr>
                <th>阶梯档位</th>
                <th class="num">触发价格</th>
                <th class="num">对应锁盈止损价</th>
                <th class="num">达成状态</th>
              </tr>
            </thead>
            <tbody>
              ${ladderRows.map(row => `
                <tr>
                  <td><strong>${esc(row.label)}</strong><span class="exc-sub">${esc(row.desc)}</span></td>
                  <td class="num"><span class="og-inline-val">${fmtPrice(row.trig)}${copyBtnHtml(fmtCopyPrice(row.trig))}</span></td>
                  <td class="num"><span class="og-inline-val">${fmtPrice(row.lock)}${copyBtnHtml(fmtCopyPrice(row.lock))}</span></td>
                  <td class="num"><span class="pill ${row.reached ? 'up' : 'neutral'} sm">${row.reached ? '✓ 已达成' : '未达成'}</span></td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  document.getElementById('og-body').innerHTML = statusHtml + stepsHtml + ladderHtml;
  modal.classList.add('open');
}

function closeOrderGuideModal() {
  STATE.activePosition = null;
  document.getElementById('order-guide-modal').classList.remove('open');
}

function renderPositions() {
  renderSectorDistribution();
  const all = STATE.data.positions || [];
  const list = STATE.posMarket === 'all' ? all : all.filter(p => p.market === STATE.posMarket);
  document.getElementById('positions-heading').textContent = `当前持仓明细（${list.length} 笔 · 点击行查看挂单指引）`;
  const wrap = document.getElementById('positions-wrap');
  if (!list.length) {
    wrap.innerHTML = '<div class="empty-state">当前筛选条件下暂无持仓</div>';
    return;
  }
  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>市场</th>
          <th>标的 / 方向 / 行业</th>
          <th>买点 / 策略桶</th>
          <th>建仓时间</th>
          <th class="num">成本 → 现价</th>
          <th class="num">止损 / 退出机制</th>
          <th class="num">占用资金 (占比)</th>
          <th class="num">浮盈亏 (收益%)</th>
          <th class="num">操作</th>
        </tr>
      </thead>
      <tbody>
        ${list.map((p, idx) => {
          const sideCn = p.side === 'long' ? '多' : '空';
          const sideCls = p.side === 'long' ? 'up' : 'down';
          const isACore = p.rotation_type === 'a_core_etf' || p.source_tag === 'A-Core-ETF-Rot' || String(p.entry_tag || '').includes('核心ETF双周轮动');
          const isASat = p.rotation_type === 'a_sat_stock' || p.source_tag === 'A-Sat-Stock-Rot' || String(p.entry_tag || '').includes('卫星龙头月度轮动');
          const isUsRot = p.rotation_type === 'us_mom_rot' || p.source_tag === 'US-D4-MomRot' || (!isACore && !isASat && String(p.entry_tag || '').includes('动量轮动'));
          const isRot = Boolean(p.is_rotation || isACore || isASat || isUsRot);
          const lev = isUsRot
            ? `${Math.max(1, Math.round(Number(p.leverage || 1)))}x`
            : ((p.account === 'okx' && p.leverage > 1) ? `${Math.round(p.leverage)}x` : '');
          const shortSym = p.account === 'a_share' ? p.symbol : '';
          const shortTime = shortTimeLabel(p.entry_time || '');
          const secBadge = p.sector ? `<span class="pill neutral sm" style="margin-left:4px">${esc(p.sector)}</span>` : '';
          let statusPill = '';
          let stopCell = '';
          if (isACore) {
            statusPill = `<span class="pill rot" style="margin-left:4px">核心ETF双周</span>${secBadge}`;
            const pendTxt = p.pending_rot_exit ? ' · 待T+1平仓' : '';
            stopCell = `<span class="pill rot">核心ETF双周 · 510300门控${pendTxt}</span>`;
          } else if (isASat) {
            const trancheLabel = p.tranche_id ? `[${esc(p.tranche_id)}]` : '';
            statusPill = `<span class="pill rot-sat" style="margin-left:4px">卫星龙头月度${trancheLabel}</span>${secBadge}`;
            const pendTxt = p.pending_rot_exit ? ' · 待T+1平仓' : '';
            stopCell = `<span class="pill rot-sat">卫星龙头月度${trancheLabel} · 510300门控${pendTxt}</span>`;
          } else if (isRot) {
            const trancheLabel = p.tranche_id ? `[${esc(p.tranche_id)}]` : '';
            const usRotLbl = p.tranche_id ? `双周错峰${trancheLabel}` : '双周轮动';
            statusPill = `<span class="pill rot" style="margin-left:4px">${usRotLbl}</span>`;
            stopCell = `<span class="pill rot">${usRotLbl} · SPY门控</span>`;
          } else {
            statusPill = (p.partial_tp_done ? '<span class="pill half" style="margin-left:4px">余半</span>' : '') + secBadge;
            stopCell = `${fmtPrice(p.trail_stop)} ${p.be_moved ? '<span class="pill lock">锁盈</span>' : ''}`;
          }
          return `
            <tr class="clickable-row" data-pos-idx="${idx}" title="点击查看 ${esc(p.name)} 实盘挂单操作指引">
              <td><span class="pill neutral sm">${esc(p.market_label)}</span></td>
              <td>
                <span class="sym-main">${esc(p.name)}</span>
                ${shortSym ? `<span class="sym-sub">${esc(shortSym)}</span>` : ''}
                <span class="pill ${sideCls} sm" style="margin-left:4px">${sideCn}${lev}</span>
                ${statusPill}
              </td>
              <td>${esc(p.entry_tag)}</td>
              <td class="mono" style="color:var(--muted)">${esc(shortTime)}</td>
              <td class="num">${fmtPrice(p.entry_price)} → <strong>${fmtPrice(p.last_price)}</strong></td>
              <td class="num">${stopCell}</td>
              <td class="num">${fmtNum(p.margin_used, 0)} ${p.short_unit} <span style="color:var(--muted)">(${Number(p.weight_pct || 0).toFixed(1)}%)</span></td>
              <td class="num ${clsSign(p.unrealized_pnl)}"><strong>${fmtSigned(p.unrealized_pnl, 2)} ${p.short_unit}</strong> (${fmtSigned(p.return_on_margin_pct, 2, '%')})</td>
              <td class="num"><span class="chart-link-pill">挂单指引</span></td>
            </tr>
          `;
        }).join('')}
      </tbody>
    </table>
  `;

  wrap.querySelectorAll('tbody tr.clickable-row').forEach(tr => {
    tr.addEventListener('click', () => {
      const idx = Number(tr.dataset.posIdx);
      if (Number.isInteger(idx) && list[idx]) {
        openOrderGuideModal(list[idx]);
      }
    });
  });
}

function formatBucketPnlCell(r) {
  if (r.has_mixed_currency) {
    return `
      <span class="${clsSign(r.net_pnl_cny)}"><strong>${fmtSigned(r.net_pnl_cny, 2)} 元</strong></span>
      <span class="exc-sub ${clsSign(r.net_pnl_usdt)}">${fmtSigned(r.net_pnl_usdt, 2)} USDT</span>
    `;
  }
  if (r.count === 0) return '<span style="color:var(--muted)">0.00</span>';
  return `<strong class="${clsSign(r.net_pnl)}">${fmtSigned(r.net_pnl, 2)} ${esc(r.unit || '')}</strong>`;
}

function renderStats() {
  const wrap = document.getElementById('stats-wrap');
  const st = STATE.data.stats || {};
  let rows = [];
  let labelCol = '分类';

  if (STATE.statsTab === 'strategy_bucket') {
    labelCol = '策略桶';
    rows = (st.by_strategy_bucket || []).map(x => ({
      name: x.label,
      desc: x.desc || '',
      ...x,
    }));
  } else if (STATE.statsTab === 'market') {
    labelCol = '市场';
    rows = ['a_share', 'okx_us_stock', 'okx_crypto']
      .filter(k => st.by_market && st.by_market[k])
      .map(k => ({
        name: `${st.by_market[k].label} (${k})`,
        desc: '',
        unit: st.by_market[k].unit,
        ...st.by_market[k],
      }));
  } else if (STATE.statsTab === 'entry_tag') {
    labelCol = '买点类型';
    rows = (st.by_entry_tag || []).map(x => ({ name: x.tag, desc: '', unit: '', ...x }));
  } else {
    labelCol = '离场分类';
    rows = (st.by_exit_category || []).map(x => ({ name: x.category, desc: '', unit: '', ...x }));
  }

  if (!rows.length) {
    wrap.innerHTML = '<div class="empty-state">暂无平仓统计数据</div>';
    return;
  }

  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>${labelCol}</th>
          <th class="num">笔数 (胜/负)</th>
          <th class="num">胜率</th>
          <th class="num">均收益(保证金)</th>
          <th class="num">盈亏比 (PF)</th>
          <th class="num">已实现净盈亏</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(r => `
          <tr>
            <td>
              <strong>${esc(r.name)}</strong>
              ${r.desc ? `<span class="bucket-desc">${esc(r.desc)}</span>` : ''}
            </td>
            <td class="num">${r.count} <span style="color:var(--muted)">(${r.wins}/${r.losses})</span></td>
            <td class="num">
              <div class="wr-bar-wrap">
                <div class="wr-track"><div class="wr-fill" style="width:${Math.min(100, r.win_rate_pct || 0)}%"></div></div>
                <span>${fmtNum(r.win_rate_pct, 1)}%</span>
              </div>
            </td>
            <td class="num ${clsSign(r.avg_ret_pct)}">${r.count ? fmtSigned(r.avg_ret_pct, 2, '%') : '—'}</td>
            <td class="num"><strong>${esc(r.profit_factor_str || '—')}</strong></td>
            <td class="num">${formatBucketPnlCell(r)}</td>
          </tr>
        `).join('')}
      </tbody>
    </table>
  `;
}

function renderTrades() {
  const all = STATE.data.trades || [];
  const q = STATE.tradeSearch.trim().toLowerCase();
  const list = all.filter(t => {
    if (STATE.tradeMarket !== 'all' && t.market !== STATE.tradeMarket) return false;
    if (STATE.tradeResult === 'win' && t.net_pnl <= 0) return false;
    if (STATE.tradeResult === 'loss' && t.net_pnl >= 0) return false;
    if (q) {
      const hay = `${t.symbol} ${t.name} ${t.entry_tag} ${t.exit_reason} ${t.exit_category}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  document.getElementById('trades-heading').textContent = `历史已平仓记录（${list.length} / ${all.length} 笔 · 点击行查看走势）`;
  const wrap = document.getElementById('trades-wrap');
  if (!list.length) {
    wrap.innerHTML = '<div class="empty-state">无匹配的已平仓记录</div>';
    return;
  }
  const mktMap = { a_share: 'A股', okx_us_stock: 'OKX美股', okx_crypto: 'OKX币圈' };
  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>平仓时间</th>
          <th>标的</th>
          <th>方向 / 杠杆</th>
          <th>买点 / 离场</th>
          <th class="num">入场 → 结算</th>
          <th class="num">最高浮盈 / 最大浮亏</th>
          <th class="num">持仓最大回撤</th>
          <th class="num">净盈亏 (收益%)</th>
          <th class="num">走势</th>
        </tr>
      </thead>
      <tbody>
        ${list.map(t => {
          const unit = t.market === 'a_share' ? '元' : 'U';
          const sideCn = t.side === 'long' ? '多' : '空';
          const levTxt = `${Math.max(1, Math.round(Number(t.leverage || 1)))}x`;
          const shortClose = shortTimeLabel(t.close_time || '');
          const hasMfe = t.mfe_pnl !== undefined && t.mfe_pnl !== null;
          const mfeHtml = hasMfe
            ? `<span class="num-up">${fmtSigned(t.mfe_pnl, 1)}</span> / <span class="num-down">${fmtNum(t.mae_pnl, 1)}</span> ${unit}<span class="exc-sub">${fmtSigned(t.mfe_pct, 1, '%')} / ${fmtNum(t.mae_pct, 1)}%</span>`
            : '—';
          const ddHtml = (t.max_dd_pnl !== undefined && t.max_dd_pnl !== null)
            ? `<span class="${t.max_dd_pct >= 10 ? 'num-down' : ''}">-${fmtNum(t.max_dd_pnl, 1)} ${unit}</span><span class="exc-sub">-${fmtNum(t.max_dd_pct, 1)}%</span>`
            : '—';
          return `
            <tr class="clickable-row" data-tid="${esc(t.trade_id)}" title="点击查看 ${esc(t.name)} 开仓到平仓走势图">
              <td class="mono" style="color:var(--muted)">${esc(shortClose)}<span class="exc-sub">${fmtNum(t.hold_hours, 1)}h</span></td>
              <td><strong>${esc(t.name)}</strong><span class="exc-sub">${esc(mktMap[t.market] || t.market)}</span></td>
              <td>
                <span class="pill ${t.side === 'long' ? 'up' : 'down'} sm">${sideCn}</span>
                <span class="pill neutral sm" style="margin-left:3px">${levTxt}</span>
              </td>
              <td>${esc(t.entry_tag)}<span class="exc-sub">${esc(t.exit_reason)}</span></td>
              <td class="num">${fmtPrice(t.entry_price)} → ${fmtPrice(t.exit_price)}</td>
              <td class="num exc-cell">${mfeHtml}</td>
              <td class="num exc-cell">${ddHtml}</td>
              <td class="num ${clsSign(t.net_pnl)}"><strong>${fmtSigned(t.net_pnl, 2)} ${unit}</strong><span class="exc-sub">${fmtSigned(t.return_on_margin_pct, 2, '%')}</span></td>
              <td class="num"><span class="chart-link-pill">走势</span></td>
            </tr>
          `;
        }).join('')}
      </tbody>
    </table>
  `;

  wrap.querySelectorAll('tbody tr.clickable-row').forEach(tr => {
    tr.addEventListener('click', () => {
      const tid = tr.dataset.tid;
      const trade = all.find(x => x.trade_id === tid);
      if (trade) openTradeModal(trade);
    });
  });
}

async function fetchJsonWithFallback(relPath) {
  const ts = Date.now();
  const isGithubPages = location.hostname.endsWith('.github.io');
  const candidates = isGithubPages
    ? [
        `https://raw.githubusercontent.com/ruihaoxue98-spec/trade-rader/main/docs/${relPath}?t=${ts}`,
        `./${relPath}?t=${ts}`,
      ]
    : [`./${relPath}?t=${ts}`];
  let lastErr = null;
  for (const url of candidates) {
    try {
      const resp = await fetch(url, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return await resp.json();
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error(`无法加载 ${relPath}`);
}

async function ensureTradeTracks() {
  if (STATE.tracks) return STATE.tracks;
  try {
    STATE.tracks = await fetchJsonWithFallback('trade_tracks.json');
  } catch (e) {
    STATE.tracks = {};
  }
  return STATE.tracks;
}

function parseTsMs(str) {
  if (!str) return NaN;
  return Date.parse(str.replace(' ', 'T') + '+08:00');
}

async function openTradeModal(trade) {
  STATE.activeTrade = trade;
  const modal = document.getElementById('trade-modal');
  const mktMap = { a_share: 'A股', okx_us_stock: 'OKX美股', okx_crypto: 'OKX币圈' };
  const unit = trade.market === 'a_share' ? '元' : 'USDT';
  const shortUnit = trade.market === 'a_share' ? '元' : 'U';
  const sideCn = trade.side === 'long' ? '做多' : '做空';
  const levTxt = `${Math.max(1, Math.round(Number(trade.leverage || 1)))}x`;

  const exitPillCls = trade.exit_category === '动量轮动换仓' ? 'rot' : 'half';
  document.getElementById('modal-title').innerHTML = `
    <h3>${esc(trade.name)} <span style="color:var(--muted);font-weight:500;font-size:14px">${esc(trade.symbol)}</span></h3>
    <span class="pill neutral sm">${esc(mktMap[trade.market] || trade.market)}</span>
    <span class="pill ${trade.side === 'long' ? 'up' : 'down'} sm">${sideCn} ${levTxt}</span>
    <span class="pill neutral sm">${esc(trade.entry_tag)}</span>
    <span class="pill ${exitPillCls}">${esc(trade.exit_reason)}</span>
  `;
  document.getElementById('modal-meta').textContent =
    `开仓 ${trade.entry_time} (${fmtPrice(trade.entry_price)}) → 平仓 ${trade.close_time} (${fmtPrice(trade.exit_price)}) ｜ 持仓 ${fmtNum(trade.hold_hours, 1)} 小时`;

  const mfePnl = trade.mfe_pnl ?? 0;
  const mfePct = trade.mfe_pct ?? 0;
  const maePnl = trade.mae_pnl ?? 0;
  const maePct = trade.mae_pct ?? 0;
  const ddPnl = trade.max_dd_pnl ?? 0;
  const ddPct = trade.max_dd_pct ?? 0;

  document.getElementById('modal-kpis').innerHTML = `
    <div class="kpi-box">
      <div class="k-label">结算净盈亏</div>
      <div class="k-val ${clsSign(trade.net_pnl)}">${fmtSigned(trade.net_pnl, 2)} ${shortUnit}</div>
      <div class="k-sub">保证金收益 ${fmtSigned(trade.return_on_margin_pct, 2, '%')}</div>
    </div>
    <div class="kpi-box">
      <div class="k-label">持仓最大浮盈 (MFE)</div>
      <div class="k-val num-up">${fmtSigned(mfePnl, 2)} ${shortUnit}</div>
      <div class="k-sub">${fmtSigned(mfePct, 2, '%')} · 极值价 ${fmtPrice(trade.mfe_price ?? trade.entry_price)}</div>
    </div>
    <div class="kpi-box">
      <div class="k-label">持仓最大浮亏 (MAE)</div>
      <div class="k-val ${maePnl < 0 ? 'num-down' : ''}">${fmtNum(maePnl, 2)} ${shortUnit}</div>
      <div class="k-sub">${fmtNum(maePct, 2)}% · 极值价 ${fmtPrice(trade.mae_price ?? trade.entry_price)}</div>
    </div>
    <div class="kpi-box">
      <div class="k-label">持仓最大回撤</div>
      <div class="k-val ${ddPct >= 10 ? 'num-down' : ''}">-${fmtNum(ddPnl, 2)} ${shortUnit}</div>
      <div class="k-sub">峰值回落 -${fmtNum(ddPct, 2)}% (占保证金)</div>
    </div>
    <div class="kpi-box">
      <div class="k-label">杠杆与仓位</div>
      <div class="k-val">${levTxt} · ${fmtNum(trade.margin_used, 0)} ${shortUnit}</div>
      <div class="k-sub">名义 ${fmtNum(trade.notional, 0)} ${shortUnit} · 费 ${fmtNum(trade.fee, 2)} ${unit}</div>
    </div>
  `;

  modal.classList.add('open');
  document.getElementById('modal-svg').innerHTML =
    '<text x="460" y="150" text-anchor="middle" fill="var(--muted)" font-size="13">正在加载单笔走势 K 线...</text>';

  await ensureTradeTracks();
  if (STATE.activeTrade && STATE.activeTrade.trade_id === trade.trade_id) {
    renderTradeModalChart();
  }
}

function closeTradeModal() {
  STATE.activeTrade = null;
  document.getElementById('trade-modal').classList.remove('open');
  document.getElementById('modal-tooltip').style.display = 'none';
}

function renderTradeModalChart() {
  const trade = STATE.activeTrade;
  if (!trade) return;
  const svg = document.getElementById('modal-svg');
  const tooltip = document.getElementById('modal-tooltip');
  const stage = document.getElementById('modal-chart-stage');
  const legendEl = document.getElementById('modal-legend');
  const track = (STATE.tracks || {})[trade.trade_id];
  const bars = (track && Array.isArray(track.bars)) ? track.bars : [];

  if (!bars.length) {
    legendEl.innerHTML = '';
    svg.innerHTML = `<text x="460" y="150" text-anchor="middle" fill="var(--muted)" font-size="13">暂无该笔交易的盘中 K 线轨迹（入场 ${fmtPrice(trade.entry_price)} → 结算 ${fmtPrice(trade.exit_price)}）</text>`;
    return;
  }

  const W = 920, H = 300;
  const padL = 72, padR = 24, padT = 24, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const cs = getComputedStyle(document.documentElement);
  const gridColor = cs.getPropertyValue('--grid').trim();
  const mutedColor = cs.getPropertyValue('--muted').trim();
  const upColor = cs.getPropertyValue('--up').trim();
  const downColor = cs.getPropertyValue('--down').trim();
  const accentColor = cs.getPropertyValue('--accent').trim();

  const entryMs = parseTsMs(trade.entry_time);
  const closeMs = parseTsMs(trade.close_time);
  const entryP = Number(trade.entry_price);
  const exitP = Number(trade.exit_price);
  const notional = Number(trade.notional || 0);
  const margin = Math.max(Number(trade.margin_used || 1), 1e-9);
  const isLong = trade.side === 'long';
  const shortUnit = trade.market === 'a_share' ? '元' : 'U';

  const barMsList = bars.map(b => parseTsMs(b[0]));
  function nearestIdx(targetMs) {
    let best = 0, bestDiff = Infinity;
    for (let i = 0; i < barMsList.length; i++) {
      const d = Math.abs(barMsList[i] - targetMs);
      if (d < bestDiff) { bestDiff = d; best = i; }
    }
    return best;
  }
  const entryIdx = nearestIdx(entryMs);
  const exitIdx = Math.max(entryIdx, nearestIdx(closeMs));
  const mfeIdx = trade.mfe_time ? nearestIdx(parseTsMs(trade.mfe_time)) : entryIdx;
  const maeIdx = trade.mae_time ? nearestIdx(parseTsMs(trade.mae_time)) : entryIdx;

  const xAt = i => bars.length <= 1 ? padL + plotW / 2 : padL + ((i + 0.5) / bars.length) * plotW;
  const pnlAtPrice = p => {
    if (entryP <= 0) return 0;
    const ratio = isLong ? (p - entryP) / entryP : (entryP - p) / entryP;
    return notional * ratio;
  };

  const parts = [];
  const bandX1 = xAt(entryIdx);
  const bandX2 = xAt(exitIdx);
  const bandW = Math.max(6, bandX2 - bandX1);
  parts.push(`<rect x="${bandX1.toFixed(1)}" y="${padT}" width="${bandW.toFixed(1)}" height="${plotH}" fill="${accentColor}" opacity="0.07"/>`);

  if (STATE.modalChartMode === 'price') {
    legendEl.innerHTML = `
      <span><i class="dot" style="background:#2563eb"></i>开仓点</span>
      <span><i class="dot" style="background:#d97706"></i>平仓点</span>
      <span><i class="dot" style="background:${upColor}"></i>最高浮盈</span>
      <span><i class="dot" style="background:${downColor}"></i>最大浮亏</span>
      <span>周期 ${esc(track.bar || '')}</span>
    `;

    let yMin = Math.min(entryP, exitP, ...bars.map(b => Number(b[3])));
    let yMax = Math.max(entryP, exitP, ...bars.map(b => Number(b[2])));
    const sp = Math.max(yMax - yMin, entryP * 0.005);
    yMin -= sp * 0.14;
    yMax += sp * 0.14;
    const ySpan = Math.max(yMax - yMin, 1e-9);
    const yAt = v => padT + ((yMax - v) / ySpan) * plotH;

    for (let k = 0; k <= 4; k++) {
      const f = k / 4;
      const yv = yMax - f * ySpan;
      const yp = padT + f * plotH;
      parts.push(`<line x1="${padL}" y1="${yp.toFixed(1)}" x2="${W - padR}" y2="${yp.toFixed(1)}" stroke="${gridColor}" stroke-width="1"/>`);
      parts.push(`<text x="${padL - 8}" y="${(yp + 4).toFixed(1)}" text-anchor="end" fill="${mutedColor}" font-size="11" font-family="ui-monospace,monospace">${fmtPrice(yv)}</text>`);
    }

    const ey = yAt(entryP);
    parts.push(`<line x1="${padL}" y1="${ey.toFixed(1)}" x2="${W - padR}" y2="${ey.toFixed(1)}" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.75"/>`);

    const candleW = Math.max(2.5, Math.min(10, (plotW / bars.length) * 0.62));
    bars.forEach((b, i) => {
      const [, o, h, l, c] = b;
      const cx = xAt(i);
      const isUp = c >= o;
      const inHold = i >= entryIdx && i <= exitIdx;
      const col = isUp ? upColor : downColor;
      const op = inHold ? 0.95 : 0.35;
      const yH = yAt(h), yL = yAt(l), yO = yAt(o), yC = yAt(c);
      const bodyTop = Math.min(yO, yC);
      const bodyH = Math.max(1.4, Math.abs(yC - yO));
      parts.push(`<line x1="${cx.toFixed(1)}" y1="${yH.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yL.toFixed(1)}" stroke="${col}" stroke-width="1.2" opacity="${op}"/>`);
      parts.push(`<rect x="${(cx - candleW / 2).toFixed(1)}" y="${bodyTop.toFixed(1)}" width="${candleW.toFixed(1)}" height="${bodyH.toFixed(1)}" fill="${col}" opacity="${op}" rx="1"/>`);
    });

    const exX = xAt(entryIdx), exY = yAt(entryP);
    const clX = xAt(exitIdx), clY = yAt(exitP);
    parts.push(`<circle cx="${exX.toFixed(1)}" cy="${exY.toFixed(1)}" r="5" fill="#2563eb" stroke="var(--surface)" stroke-width="1.8"/>`);
    parts.push(`<text x="${exX.toFixed(1)}" y="${Math.max(14, exY - 9).toFixed(1)}" text-anchor="middle" fill="#2563eb" font-size="11" font-weight="700">开</text>`);
    parts.push(`<circle cx="${clX.toFixed(1)}" cy="${clY.toFixed(1)}" r="5" fill="#d97706" stroke="var(--surface)" stroke-width="1.8"/>`);
    parts.push(`<text x="${clX.toFixed(1)}" y="${Math.min(H - 38, clY + 17).toFixed(1)}" text-anchor="middle" fill="#d97706" font-size="11" font-weight="700">平</text>`);

    if (trade.mfe_pnl > 0 && trade.mfe_price) {
      const mx = xAt(mfeIdx), my = yAt(Number(trade.mfe_price));
      parts.push(`<circle cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="4.2" fill="${upColor}" stroke="var(--surface)" stroke-width="1.5"/>`);
    }
    if (trade.mae_pnl < 0 && trade.mae_price) {
      const ax = xAt(maeIdx), ay = yAt(Number(trade.mae_price));
      parts.push(`<circle cx="${ax.toFixed(1)}" cy="${ay.toFixed(1)}" r="4.2" fill="${downColor}" stroke="var(--surface)" stroke-width="1.5"/>`);
    }

    renderModalXAxisAndHover(svg, stage, tooltip, parts, bars, xAt, yAt, b => Number(b[4]), entryIdx, exitIdx, pnlAtPrice, margin, shortUnit, W, H, padL, padR, padT, plotW, plotH, mutedColor, accentColor);
  } else {
    legendEl.innerHTML = `
      <span><i class="dot" style="background:${upColor}"></i>浮盈区</span>
      <span><i class="dot" style="background:${downColor}"></i>浮亏区</span>
      <span>周期 ${esc(track.bar || '')}</span>
    `;

    const pnlVals = bars.map((b, i) => {
      if (i === entryIdx) return 0;
      if (i === exitIdx) return pnlAtPrice(exitP);
      return pnlAtPrice(Number(b[4]));
    });
    const mfeV = Number(trade.mfe_pnl || 0);
    const maeV = Number(trade.mae_pnl || 0);
    let yMin = Math.min(0, maeV, ...pnlVals);
    let yMax = Math.max(0, mfeV, ...pnlVals);
    const sp = Math.max(yMax - yMin, margin * 0.02);
    yMin -= sp * 0.16;
    yMax += sp * 0.16;
    const ySpan = Math.max(yMax - yMin, 1e-9);
    const yAt = v => padT + ((yMax - v) / ySpan) * plotH;

    for (let k = 0; k <= 4; k++) {
      const f = k / 4;
      const yv = yMax - f * ySpan;
      const yp = padT + f * plotH;
      parts.push(`<line x1="${padL}" y1="${yp.toFixed(1)}" x2="${W - padR}" y2="${yp.toFixed(1)}" stroke="${gridColor}" stroke-width="1"/>`);
      parts.push(`<text x="${padL - 8}" y="${(yp + 4).toFixed(1)}" text-anchor="end" fill="${mutedColor}" font-size="11" font-family="ui-monospace,monospace">${fmtSigned(yv, 0)}</text>`);
    }

    const y0 = yAt(0);
    parts.push(`<line x1="${padL}" y1="${y0.toFixed(1)}" x2="${W - padR}" y2="${y0.toFixed(1)}" stroke="${mutedColor}" stroke-width="1.2" stroke-dasharray="5,4"/>`);

    const allD = pnlVals.map((v, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
    parts.push(`<path d="${allD}" fill="none" stroke="${mutedColor}" stroke-width="1.4" opacity="0.35"/>`);

    const holdPts = [];
    for (let i = entryIdx; i <= exitIdx; i++) holdPts.push([xAt(i), yAt(pnlVals[i])]);
    if (holdPts.length >= 2) {
      const holdColor = Number(trade.net_pnl) >= 0 ? upColor : downColor;
      const holdD = holdPts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
      const holdArea = `${holdD} L${holdPts[holdPts.length - 1][0].toFixed(1)},${y0.toFixed(1)} L${holdPts[0][0].toFixed(1)},${y0.toFixed(1)} Z`;
      parts.push(`<path d="${holdArea}" fill="${holdColor}" opacity="0.16"/>`);
      parts.push(`<path d="${holdD}" fill="none" stroke="${holdColor}" stroke-width="2.4" stroke-linejoin="round"/>`);
    }

    parts.push(`<circle cx="${xAt(entryIdx).toFixed(1)}" cy="${y0.toFixed(1)}" r="4.5" fill="#2563eb" stroke="var(--surface)" stroke-width="1.6"/>`);
    parts.push(`<circle cx="${xAt(exitIdx).toFixed(1)}" cy="${yAt(pnlAtPrice(exitP)).toFixed(1)}" r="4.5" fill="#d97706" stroke="var(--surface)" stroke-width="1.6"/>`);
    if (mfeV > 0) {
      parts.push(`<circle cx="${xAt(mfeIdx).toFixed(1)}" cy="${yAt(mfeV).toFixed(1)}" r="4.5" fill="${upColor}" stroke="var(--surface)" stroke-width="1.6"/>`);
    }
    if (maeV < 0) {
      parts.push(`<circle cx="${xAt(maeIdx).toFixed(1)}" cy="${yAt(maeV).toFixed(1)}" r="4.5" fill="${downColor}" stroke="var(--surface)" stroke-width="1.6"/>`);
    }

    renderModalXAxisAndHover(svg, stage, tooltip, parts, bars, xAt, yAt, (_, i) => pnlVals[i], entryIdx, exitIdx, pnlAtPrice, margin, shortUnit, W, H, padL, padR, padT, plotW, plotH, mutedColor, accentColor);
  }
}

function renderModalXAxisAndHover(svg, stage, tooltip, parts, bars, xAt, yAt, dotValFn, entryIdx, exitIdx, pnlAtPrice, margin, shortUnit, W, H, padL, padR, padT, plotW, plotH, mutedColor, accentColor) {
  const tickCount = Math.min(5, bars.length);
  const idxs = bars.length === 1 ? [0] : [...new Set(Array.from({ length: tickCount }, (_, t) => Math.round(t * (bars.length - 1) / (tickCount - 1))))];
  idxs.forEach((idx, pos, arr) => {
    const shortTs = shortTimeLabel(bars[idx][0]);
    const anchor = pos === 0 && arr.length > 1 ? 'start' : (pos === arr.length - 1 && arr.length > 1 ? 'end' : 'middle');
    parts.push(`<text x="${xAt(idx).toFixed(1)}" y="${H - 10}" text-anchor="${anchor}" fill="${mutedColor}" font-size="11" font-family="ui-monospace,monospace">${esc(shortTs)}</text>`);
  });

  parts.push(`<g id="mch-group" style="display:none"><line id="mch-line" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="${mutedColor}" stroke-width="1" stroke-dasharray="3,3"/><circle id="mch-dot" cx="0" cy="0" r="4.5" fill="${accentColor}" stroke="var(--surface)" stroke-width="2"/></g>`);
  parts.push(`<rect id="mch-overlay" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>`);
  svg.innerHTML = parts.join('');

  const overlay = svg.querySelector('#mch-overlay');
  const chGroup = svg.querySelector('#mch-group');
  const chLine = svg.querySelector('#mch-line');
  const chDot = svg.querySelector('#mch-dot');

  function onHover(clientX) {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const relX = ((clientX - rect.left) / rect.width) * W;
    const clamped = Math.max(padL, Math.min(W - padR, relX));
    const ratio = (clamped - padL) / plotW;
    const idx = Math.max(0, Math.min(bars.length - 1, Math.floor(ratio * bars.length)));
    const b = bars[idx];
    const px = xAt(idx);
    const py = yAt(dotValFn(b, idx));
    chGroup.style.display = 'block';
    chLine.setAttribute('x1', px);
    chLine.setAttribute('x2', px);
    chDot.setAttribute('cx', px);
    chDot.setAttribute('cy', py);

    const barPnl = pnlAtPrice(Number(b[4]));
    const barRet = barPnl / margin * 100;
    const phase = idx < entryIdx ? '开仓前' : (idx > exitIdx ? '平仓后' : '持仓中');
    tooltip.innerHTML = `
      <div class="tt-time">${esc(b[0])} · ${phase}</div>
      <div class="tt-row"><span>开 / 收</span><span>${fmtPrice(b[1])} / <strong>${fmtPrice(b[4])}</strong></span></div>
      <div class="tt-row"><span>高 / 低</span><span>${fmtPrice(b[2])} / ${fmtPrice(b[3])}</span></div>
      <div class="tt-row"><span>收盘浮盈亏</span><span class="${clsSign(barPnl)}">${fmtSigned(barPnl, 2)} ${shortUnit} (${fmtSigned(barRet, 2, '%')})</span></div>
    `;
    tooltip.style.display = 'block';
    const stageRect = stage.getBoundingClientRect();
    const tipW = tooltip.offsetWidth || 210;
    let left = (clientX - stageRect.left) + 14;
    if (left + tipW > stageRect.width - 8) left = (clientX - stageRect.left) - tipW - 14;
    tooltip.style.left = `${Math.max(8, left)}px`;
    tooltip.style.top = '12px';
  }

  overlay.addEventListener('mousemove', e => onHover(e.clientX));
  overlay.addEventListener('touchmove', e => { if (e.touches[0]) onHover(e.touches[0].clientX); }, { passive: true });
  overlay.addEventListener('mouseleave', () => {
    chGroup.style.display = 'none';
    tooltip.style.display = 'none';
  });
}

function bindControls() {
  document.querySelectorAll('#chart-account-tabs button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#chart-account-tabs button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      STATE.chartAcc = btn.dataset.acc;
      if (STATE.data) renderRiskCharts();
    });
  });
  document.querySelectorAll('#pos-filter-tabs button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#pos-filter-tabs button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      STATE.posMarket = btn.dataset.mkt;
      if (STATE.data) renderPositions();
    });
  });
  document.querySelectorAll('#stats-tabs button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#stats-tabs button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      STATE.statsTab = btn.dataset.tab;
      if (STATE.data) renderStats();
    });
  });
  document.querySelectorAll('#modal-chart-tabs button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#modal-chart-tabs button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      STATE.modalChartMode = btn.dataset.mode;
      renderTradeModalChart();
    });
  });
  document.getElementById('modal-close-btn').addEventListener('click', closeTradeModal);
  document.getElementById('trade-modal').addEventListener('click', e => {
    if (e.target.id === 'trade-modal') closeTradeModal();
  });
  document.getElementById('og-close-btn').addEventListener('click', closeOrderGuideModal);
  document.getElementById('order-guide-modal').addEventListener('click', e => {
    if (e.target.id === 'order-guide-modal') closeOrderGuideModal();
  });
  document.getElementById('og-body').addEventListener('click', e => {
    const btn = e.target.closest('.copy-btn');
    if (btn && btn.dataset.copy !== undefined) {
      e.stopPropagation();
      copyTextToClipboard(btn.dataset.copy, btn);
    }
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      if (STATE.activePosition) closeOrderGuideModal();
      else if (STATE.activeTrade) closeTradeModal();
    }
  });
  document.getElementById('trade-search').addEventListener('input', e => {
    STATE.tradeSearch = e.target.value;
    if (STATE.data) renderTrades();
  });
  document.getElementById('trade-market-filter').addEventListener('change', e => {
    STATE.tradeMarket = e.target.value;
    if (STATE.data) renderTrades();
  });
  document.getElementById('trade-result-filter').addEventListener('change', e => {
    STATE.tradeResult = e.target.value;
    if (STATE.data) renderTrades();
  });
  document.getElementById('btn-refresh').addEventListener('click', () => {
    STATE.tracks = null;
    loadDashboard();
    loadHotRadar();
  });
}

function hrMoodPillClass(label) {
  const s = String(label || '');
  if (s.includes('高潮')) return 'down';
  if (s.includes('活跃')) return 'up';
  if (s.includes('回暖')) return 'half';
  return 'neutral';
}

function hrStylePillClass(style) {
  const s = String(style || '');
  if (s.includes('情绪') || s.includes('连板')) return 'down';
  if (s.includes('产业') || s.includes('趋势')) return 'rot';
  return 'half';
}

function hrSustainPillClass(sustain) {
  const s = String(sustain || '');
  if (s.includes('产业') || s.includes('政策')) return 'up';
  if (s.includes('一日游')) return 'down';
  return 'rot-sat';
}

function hrTradabilityPillClass(trad) {
  const s = String(trad || '');
  if (s.includes('一字') || s.includes('难买')) return 'down';
  if (s.includes('弹性') || s.includes('未封')) return 'rot';
  return 'up';
}

function renderHrStreakBadge(streakDays) {
  const days = Number(streakDays || 0);
  if (!Number.isFinite(days) || days < 2) return '';
  return `<span class="hr-streak-badge">${esc(`连榜 ${Math.floor(days)} 天`)}</span>`;
}

function renderHotRadarEmpty(message) {
  const contentEl = document.getElementById('hot-radar-content');
  const moodEl = document.getElementById('hot-radar-mood-pill');
  const modeEl = document.getElementById('hot-radar-mode-pill');
  const closedEl = document.getElementById('hot-radar-closed-pill');
  const updatedEl = document.getElementById('hot-radar-updated');
  if (moodEl) {
    moodEl.className = 'pill neutral sm';
    moodEl.textContent = '待生成';
  }
  if (modeEl) {
    modeEl.className = 'pill neutral sm';
    modeEl.textContent = '独立沙盒';
  }
  if (closedEl) {
    closedEl.style.display = 'none';
  }
  if (updatedEl) {
    updatedEl.textContent = '尚未检测到 hot_radar.json';
  }
  if (contentEl) {
    contentEl.innerHTML = `<div class="empty-state">${esc(message || '热点雷达尚未生成数据，请先在 Actions 中手动触发一次')}</div>`;
  }
}

function renderHotRadar(hr) {
  const contentEl = document.getElementById('hot-radar-content');
  const moodEl = document.getElementById('hot-radar-mood-pill');
  const modeEl = document.getElementById('hot-radar-mode-pill');
  const closedEl = document.getElementById('hot-radar-closed-pill');
  const updatedEl = document.getElementById('hot-radar-updated');
  if (!contentEl) return;

  const sent = hr.sentiment || {};
  const moodLabel = sent.mood_label || '冰点防守';
  const aiEnabled = Boolean(hr.ai_enabled);
  const isNonTradingDay = Boolean(hr.is_non_trading_day);
  const slotLabel = hr.slot_label ? ` · ${hr.slot_label}` : '';
  const marketDate = hr.market_date || '—';
  const updatedAt = hr.updated_at || '—';

  if (moodEl) {
    moodEl.className = `pill ${hrMoodPillClass(moodLabel)} sm`;
    moodEl.textContent = moodLabel;
  }
  if (modeEl) {
    modeEl.className = `pill ${aiEnabled ? 'lock' : 'half'} sm`;
    modeEl.textContent = aiEnabled ? 'DeepSeek AI' : '规则降级';
  }
  if (closedEl) {
    if (isNonTradingDay) {
      closedEl.textContent = '休市 · 展示上个交易日数据';
      closedEl.style.display = 'inline-flex';
    } else {
      closedEl.style.display = 'none';
    }
  }
  if (updatedEl) {
    updatedEl.textContent = `更新 ${updatedAt}${slotLabel} ｜ 数据日 ${marketDate}`;
  }

  const sealRate = Number(sent.seal_rate_pct || 0);
  const sealCls = sealRate >= 70 ? 'num-up' : (sealRate > 0 && sealRate < 55 ? 'num-down' : '');

  const sentimentHtml = `
    <div class="hr-sentiment-row">
      <div class="hr-metric-box">
        <div class="hk">当日涨停数</div>
        <div class="hv num-up">${Number(sent.zt_count || 0)} 家</div>
        <div class="hs">数据日 ${esc(marketDate)}</div>
      </div>
      <div class="hr-metric-box">
        <div class="hk">当日炸板数</div>
        <div class="hv ${Number(sent.zb_count || 0) >= 25 ? 'num-down' : ''}">${Number(sent.zb_count || 0)} 家</div>
        <div class="hs">炸板分歧压力</div>
      </div>
      <div class="hr-metric-box">
        <div class="hk">封板率</div>
        <div class="hv ${sealCls}">${fmtNum(sealRate, 1)}%</div>
        <div class="hs">zt / (zt + zb)</div>
      </div>
      <div class="hr-metric-box">
        <div class="hk">最高连板高度</div>
        <div class="hv">${Number(sent.max_lbc || 0)} 板</div>
        <div class="hs">情绪定调：${esc(moodLabel)}</div>
      </div>
      <div class="hr-metric-box">
        <div class="hk">更新时间 / 时段</div>
        <div class="hv" style="font-size:13px">${esc(shortTimeLabel(updatedAt))}${esc(slotLabel)}</div>
        <div class="hs">${esc(updatedAt)}</div>
      </div>
    </div>
  `;

  const summaryHtml = `
    <div class="hr-ai-summary">
      <div class="hr-ai-summary-head">
        <span><strong>${aiEnabled ? 'DeepSeek AI 市场主线研判' : '市场主线汇总（规则引擎降级）'}</strong></span>
        <span>仅作 1.5 万手瘾观察参考，不接入自动下单与模拟盘账本</span>
      </div>
      <div>${esc(hr.market_summary || '暂无主线总结')}</div>
    </div>
  `;

  const themes = Array.isArray(hr.themes) ? hr.themes : [];
  const themesHtml = themes.length
    ? `
      <div class="hr-themes-grid">
        ${themes.map(t => {
          const leaders = Array.isArray(t.leaders) ? t.leaders : [];
          const leadersHtml = leaders.length
            ? leaders.map(ld => `
                <div class="hr-leader-row">
                  <span class="hr-leader-main">
                    <span>${esc(ld.name || '—')}</span>
                    <span class="hr-leader-code">${esc(ld.code || '')}</span>
                  </span>
                  <span class="hr-leader-badges">
                    <span class="pill neutral sm">${esc(ld.role || '核心标的')}</span>
                    <span class="pill ${hrTradabilityPillClass(ld.tradability)} sm">${esc(ld.tradability || '换手可观察')}</span>
                  </span>
                </div>
              `).join('')
            : '<div class="hr-leader-row"><span class="hr-leader-code">暂无细分核心标的</span></div>';
          return `
            <article class="hr-theme-card">
              <div class="hr-theme-head">
                <div class="hr-theme-name">${esc(t.name || '未命名题材')}${renderHrStreakBadge(t.streak_days)}</div>
                <div class="hr-theme-tags">
                  <span class="pill ${hrStylePillClass(t.style)} sm">${esc(t.style || '消息驱动')}</span>
                  <span class="pill ${hrSustainPillClass(t.sustainability)} sm">${esc(t.sustainability || '短期波段')}</span>
                </div>
              </div>
              <div class="hr-catalyst"><strong>催化逻辑：</strong>${esc(t.catalyst || '—')}</div>
              <div class="hr-leaders-list">${leadersHtml}</div>
              <div class="hr-risk-note">⚠️ <strong>风险提示：</strong>${esc(t.risk_note || '谨防追高接力，严守纪律止损。')}</div>
            </article>
          `;
        }).join('')}
      </div>
    `
    : '<div class="empty-state" style="padding:18px 12px">当前暂无显著共振热点题材卡片</div>';

  const concepts = Array.isArray(hr.top_concepts) ? hr.top_concepts.slice(0, 8) : [];
  const conceptsHtml = concepts.length
    ? `
      <div class="hr-concepts-strip">
        <span style="color:var(--muted);font-weight:600">概念涨幅前排：</span>
        ${concepts.map(c => `
          <span class="hr-concept-chip">
            <span>${esc(c.name)}</span>
            <span class="${clsSign(c.change_pct)}">${fmtSigned(c.change_pct, 2, '%')}</span>
            ${renderHrStreakBadge(c.streak_days)}
          </span>
        `).join('')}
      </div>
    `
    : '';

  const news = Array.isArray(hr.latest_news) ? hr.latest_news.slice(0, 10) : [];
  const newsHtml = `
    <details class="hr-news-details">
      <summary>最新财经快讯 Top ${news.length || 10}（点击展开速览）</summary>
      ${news.length
        ? `<ul class="hr-news-list">${news.map(n => {
            const tags = Array.isArray(n.tags) && n.tags.length
              ? n.tags.slice(0, 2).map(tg => `<span class="pill neutral sm" style="margin-right:4px">${esc(tg)}</span>`).join('')
              : '';
            return `<li class="hr-news-item"><span class="hr-news-time">${esc(n.time || '')}</span>${tags}${esc(n.text || '')}</li>`;
          }).join('')}</ul>`
        : '<div class="empty-state" style="padding:12px">暂无最新财经快讯</div>'
      }
    </details>
  `;

  contentEl.innerHTML = sentimentHtml + summaryHtml + themesHtml + conceptsHtml + newsHtml;
}

async function loadHotRadar() {
  try {
    const resp = await fetch('./hot_radar.json?t=' + Date.now(), { cache: 'no-store' });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const payload = await resp.json();
    if (!payload || typeof payload !== 'object' || !payload.sentiment) {
      throw new Error('Invalid hot_radar payload');
    }
    renderHotRadar(payload);
  } catch (err) {
    renderHotRadarEmpty('热点雷达尚未生成数据，请先在 Actions 中手动触发一次');
  }
}

async function loadDashboard() {
  const statusEl = document.getElementById('sync-status');
  statusEl.textContent = '正在同步最新数据...';
  try {
    STATE.data = await fetchJsonWithFallback('dashboard_data.json');
    const rotParts = [];
    if (
      STATE.data.us_rot_last_rebalance_date ||
      STATE.data.us_rot_u0_last_rebalance_date ||
      STATE.data.us_rot_u1_last_rebalance_date
    ) {
      const u0Date = STATE.data.us_rot_u0_last_rebalance_date || STATE.data.us_rot_last_rebalance_date || '—';
      const u1Date = STATE.data.us_rot_u1_last_rebalance_date || '';
      const usSt = (STATE.data.strategy_status && STATE.data.strategy_status.us_stock) || {};
      if (u1Date || usSt.staggered_enabled) {
        rotParts.push(`美股U0/U1 ${u0Date}/${u1Date || '待错峰'}`);
      } else {
        rotParts.push(`美股轮动 ${u0Date}`);
      }
    }
    if (
      STATE.data.a_rot_etf_last_rebalance_date ||
      STATE.data.a_rot_stock_last_rebalance_date ||
      STATE.data.a_rot_stock_s1_last_rebalance_date
    ) {
      const s0Date = STATE.data.a_rot_stock_s0_last_rebalance_date || STATE.data.a_rot_stock_last_rebalance_date || '—';
      const s1Date = STATE.data.a_rot_stock_s1_last_rebalance_date || '';
      const aSt = (STATE.data.strategy_status && STATE.data.strategy_status.a_share) || {};
      if (s1Date || aSt.sat_staggered_enabled) {
        rotParts.push(`A股核心/S0/S1 ${STATE.data.a_rot_etf_last_rebalance_date || '—'}/${s0Date}/${s1Date || '待错峰'}`);
      } else {
        rotParts.push(`A股核心/卫星 ${STATE.data.a_rot_etf_last_rebalance_date || '—'}/${s0Date}`);
      }
    }
    const rotTxt = rotParts.length ? ` ｜ ${rotParts.join(' ｜ ')}` : '';
    statusEl.textContent = `最后同步：${STATE.data.updated_at} ｜ 累计平仓 ${STATE.data.overall.count} 笔 ｜ 在仓 ${STATE.data.positions.length} 笔${rotTxt}`;
    renderStrategyStatus();
    renderAccountCards();
    renderRiskCharts();
    renderPositions();
    renderStats();
    renderTrades();
  } catch (err) {
    statusEl.textContent = `数据加载失败：${err.message}`;
  }
}

initTheme();
bindControls();
loadDashboard();
loadHotRadar();
