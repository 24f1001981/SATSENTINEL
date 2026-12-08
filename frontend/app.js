// SATSENTINEL dashboard - plain JavaScript + Chart.js. Data comes from the FastAPI backend (/api/...). Nothing is hard-coded.
let SYSTEMS = [];                       // [{key, name, color}] : nasa, v1, v2, v3
const TRUTH = '#16a34a';
const charts = {};
const api = async (path, ms = 30000) => {
  const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), ms);
  try { const r = await fetch(path, { signal: ctl.signal, cache: 'no-store' }); if (!r.ok) throw new Error(path + ' -> ' + r.status); return await r.json(); }
  catch (e) { throw new Error(e.name === 'AbortError' ? path + ' timed out after ' + ms / 1000 + 's' : e.message); }
  finally { clearTimeout(t); }
};
// show any uncaught error on the page instead of leaving "Loading..." forever
const showFatal = (msg) => { const v = document.getElementById('verdict'); if (v && /^Loading/.test(v.textContent.trim())) v.innerHTML = `<p class="err">Dashboard error: ${msg}</p>`; };
window.addEventListener('error', (e) => showFatal(e.message));
window.addEventListener('unhandledrejection', (e) => showFatal((e.reason && e.reason.message) || e.reason));
const $ = (id) => document.getElementById(id);
const sys = (k) => SYSTEMS.find(s => s.key === k);
const SHORT = { nasa: 'NASA', v1: 'v1 (LSTM)', v2: 'v2 (GRU)', v3: 'Final v3 (TCN)' };
const f = (m, v) => m.unit === '0-1' ? v.toFixed(3) : m.unit === 'count' ? v.toFixed(1) : v.toFixed(0);
const fPm = (m, v, sd) => `${f(m, v)} ± ${f(m, sd)}`;
const signed = (m, v) => (v >= 0 ? '+' : '') + (m.unit === '0-1' ? v.toFixed(3) : v.toFixed(1));

function makeChart(id, config) { if (charts[id]) charts[id].destroy(); charts[id] = new Chart($(id), config); return charts[id]; }

// draws true / predicted intervals as coloured bands inside the channel chart
const bandsPlugin = {
  id: 'bands',
  beforeDatasetsDraw(chart, args, opts) {
    if (!opts || !opts.lanes) return;
    const { ctx, chartArea: { top, bottom, left, right }, scales: { x } } = chart;
    const h = bottom - top, laneH = h * 0.055;
    ctx.save();
    (opts.tint || []).forEach(([s, e]) => {
      const x0 = Math.max(left, x.getPixelForValue(s)), x1 = Math.min(right, x.getPixelForValue(e + 1));
      ctx.fillStyle = 'rgba(22,163,74,0.12)'; ctx.fillRect(x0, top, Math.max(2, x1 - x0), h);
    });
    opts.lanes.forEach((lane, i) => lane.intervals.forEach(([s, e]) => {
      const x0 = Math.max(left, x.getPixelForValue(s)), x1 = Math.min(right, x.getPixelForValue(e + 1));
      ctx.fillStyle = lane.color; ctx.fillRect(x0, top + i * (laneH + 3) + 2, Math.max(3, x1 - x0), laneH);
    }));
    ctx.restore();
  }
};
if (typeof Chart !== 'undefined') Chart.register(bandsPlugin); else showFatal('Chart.js failed to load (frontend/vendor/chart.umd.js missing or blocked).');

const by = (summary) => Object.fromEntries(summary.metrics.map(m => [m.key, m]));

function renderHero(summary, st) {
  const b = by(summary), chip = (v, l) => `<div class="chip"><div class="v">${v}</div><div class="l">${l}</div></div>`;
  const nasa = b.false_alarms.values.nasa.mean, v3 = b.false_alarms.values.v3.mean;
  $('hero-stats').innerHTML =
    chip(`${st.v3_false_alarm_reduction_pct.toFixed(0)}% fewer`, `false alarms than NASA (${nasa.toFixed(0)} &rarr; ${v3.toFixed(0)}) with the final v3`) +
    chip(b.precision.values.v3.mean.toFixed(2), `precision of the final v3 (NASA ${b.precision.values.nasa.mean.toFixed(2)})`) +
    chip(b['F0.5'].values.v3.mean.toFixed(2), `F0.5 of the final v3 (NASA ${b['F0.5'].values.nasa.mean.toFixed(2)})`) +
    chip(`${summary.n_test_channels} channels`, `held-out test set, ${summary.n_test_events} true anomalies`);
}

function renderVerdict(summary) {
  const b = by(summary), groups = { better: [], worse: [], none: [] };
  summary.metrics.forEach(m => groups[m.v3_vs_nasa.kind].push(m.label.replace(' (primary)', '')));
  const f05 = b['F0.5'], line = (kind, title) => groups[kind].length ? `<p><span class="badge ${kind}">${title}</span> ${groups[kind].join(', ')}</p>` : '';
  const row = (k) => `${sys(k).name} ${f05.values[k].mean.toFixed(3)}`;
  $('verdict').innerHTML =
    `<p>On the same <b>${summary.n_test_channels} test channels</b> (${summary.n_test_events} true anomalies), the final SATSENTINEL (v3, TCN) compared with NASA Telemanom is a <b>trade-off</b>, not a win on every metric.</p>` +
    line('better', 'Significantly better') + line('worse', 'Significantly worse') + line('none', 'No clear difference') +
    `<p>Primary metric F0.5: ${row('nasa')}; ${row('v1')}; ${row('v2')}; <b>${row('v3')}</b>. Final v3 vs NASA: change ${signed(f05, f05.v3_vs_nasa.delta)}, 95% interval ${signed(f05, f05.v3_vs_nasa.ci_low)} to ${signed(f05, f05.v3_vs_nasa.ci_high)}. ` +
    `${f05.v3_vs_nasa.kind === 'none' ? 'This is not statistically proven.' : ''}</p>`;
}

function renderTable(summary) {
  $('table-note').textContent = `NASA = original Telemanom code (one deterministic run). SATSENTINEL v1, v2 and final v3 = mean ± std over ${summary.n_seeds} training seeds, same data, same evaluation. The last two columns compare the final v3 with NASA (paired bootstrap over test channels). The test channels were inspected in earlier iterations, and v3's lead over v1 is narrow.`;
  let html = '<tr><th>Metric</th>' + SYSTEMS.map(s => `<th style="color:${s.color}">${SHORT[s.key]}</th>`).join('') + '<th>v3 vs NASA [95% interval]</th><th>Verdict</th></tr>';
  summary.metrics.forEach(m => {
    html += `<tr><td>${m.label}${m.higher_is_better ? '' : ' <span class="note">(lower is better)</span>'}</td>` +
      SYSTEMS.map(s => `<td class="num">${s.key === 'nasa' ? f(m, m.values.nasa.mean) : fPm(m, m.values[s.key].mean, m.values[s.key].std)}</td>`).join('') +
      `<td class="num">${signed(m, m.v3_vs_nasa.delta)} [${signed(m, m.v3_vs_nasa.ci_low)}, ${signed(m, m.v3_vs_nasa.ci_high)}]</td>` +
      `<td><span class="badge ${m.v3_vs_nasa.kind}">${m.v3_vs_nasa.label}</span></td></tr>`;
  });
  $('metric-table').innerHTML = html;
}

function renderStrengths(summary, st) {
  const b = by(summary), tile = (big, small) => `<div class="tile"><div class="big">${big}</div><div class="small">${small}</div></div>`;
  const v = (k, key) => b[key].values[k].mean, vd = (key) => b[key].v3_vs_nasa;
  const lab = (key) => vd(key).label.toLowerCase();
  const n = st.systems.nasa, s3 = st.systems.v3;
  $('strengths').innerHTML =
    tile(`${st.v3_false_alarm_reduction_pct.toFixed(0)}% fewer false alarms`, `${n.false_alarms.toFixed(0)} (NASA) &rarr; ${s3.false_alarms.toFixed(0)} (final v3, avg of ${summary.n_seeds} seeds) across ${st.n_test_channels} test channels: ${lab('false_alarms')}.`) +
    tile(`${v('nasa', 'precision').toFixed(2)} &rarr; ${v('v3', 'precision').toFixed(2)} precision`, `When the final v3 raises an alert it is correct more often. Change ${signed(b.precision, vd('precision').delta)}, 95% interval ${signed(b.precision, vd('precision').ci_low)} to ${signed(b.precision, vd('precision').ci_high)}: ${lab('precision')}.`) +
    tile(`${n.channels_with_false_alarm.toFixed(0)} &rarr; ${s3.channels_with_false_alarm.toFixed(0)} channels`, `Test channels (of ${st.n_test_channels}) that get at least one false alarm, NASA vs final v3 (avg of seeds).`) +
    tile(`${v('nasa', 'strict_F0.5_iou0.5').toFixed(2)} &rarr; ${v('v3', 'strict_F0.5_iou0.5').toFixed(2)} strict F0.5`, `Whole-interval accuracy (IoU &ge; 0.5): ${lab('strict_F0.5_iou0.5')}. Primary F0.5 ${v('nasa', 'F0.5').toFixed(3)} &rarr; ${v('v3', 'F0.5').toFixed(3)}: ${lab('F0.5')}.`);
  $('strengths-note').textContent = `Price of this precision: recall ${v('nasa', 'recall').toFixed(2)} (NASA) vs ${v('v3', 'recall').toFixed(2)} (final v3): ${lab('recall')}.`;
}

function renderCharts(summary, seeds, st) {
  const b = by(summary), q = ['precision', 'recall', 'F0.5', 'strict_F0.5_iou0.5', 'mean_iou'];
  makeChart('chart-quality', { type: 'bar',
    data: { labels: q.map(k => b[k].label.replace(' (primary)', '').replace(' (IoU >= 0.5)', '')),
      datasets: SYSTEMS.map(s => ({ label: s.name, data: q.map(k => b[k].values[s.key].mean), backgroundColor: s.color })) },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } }, plugins: { legend: { position: 'bottom', labels: { font: { size: 10 } } } } } });
  const short = SYSTEMS.map(s => s.key === 'nasa' ? 'NASA' : s.key);
  makeChart('chart-fa', { type: 'bar',
    data: { labels: short, datasets: [{ data: SYSTEMS.map(s => st.systems[s.key].false_alarms), backgroundColor: SYSTEMS.map(s => s.color) }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } } });
  makeChart('chart-fach', { type: 'bar',
    data: { labels: short, datasets: [{ data: SYSTEMS.map(s => st.systems[s.key].channels_with_false_alarm), backgroundColor: SYSTEMS.map(s => s.color) }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, title: { display: true, text: `of ${st.n_test_channels} test channels` } } } } });
  const shades = ['#d1d5db', '#9ca3af', '#4b5563'], ks = ['v1', 'v2', 'v3'];
  makeChart('chart-seeds', { type: 'bar',
    data: { labels: ks.map(k => k + ' (' + sys(k).name.match(/\((.*)\)/)[1] + ')'), datasets: [0, 1, 2].map(i => ({ label: 'seed ' + i, data: ks.map(k => seeds.find(r => r.system === k && r.seed === i)['F0.5']), backgroundColor: shades[i] })) },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } }, plugins: { legend: { position: 'bottom' } } } });
}

async function loadChannel() {
  const id = $('chan-select').value, seed = $('seed-select').value;
  const d = await api(`/api/channel/${id}?seed=${seed}`);
  $('chan-badge').className = 'badge ' + d.set; $('chan-badge').textContent = d.set;
  makeChart('chart-channel', { type: 'line',
    data: { datasets: [{ label: 'Telemetry', data: d.x.map((x, i) => ({ x, y: d.y[i] })), borderColor: '#374151', borderWidth: 1, pointRadius: 0, parsing: false }] },
    options: { responsive: true, maintainAspectRatio: false, animation: false,
      scales: { x: { type: 'linear', min: 0, max: d.length, title: { display: true, text: 'Sample index' } }, y: { title: { display: true, text: 'Telemetry value' } } },
      plugins: { legend: { display: false }, bands: { tint: d.true, lanes: [{ intervals: d.true, color: TRUTH }].concat(SYSTEMS.map(s => ({ intervals: d.lanes[s.key], color: s.color }))) } } } });
  $('chan-summary').innerHTML = SYSTEMS.map(s => { const m = d.summaries[s.key];
    return `<div><b style="color:${s.color}">${s.name}:</b> found ${m.found} of ${d.true.length} true anomalies, missed ${m.missed}, ${m.false_alarms} false alarm(s), ${m.n_pred} predicted interval(s)</div>`; }).join('');
  const cell = (r) => r.found ? `${r.start}-${r.end} <span class="note">(IoU ${r.iou.toFixed(2)})</span>` : '<span class="err">missed</span>';
  let html = '<tr><th>True interval</th>' + SYSTEMS.map(s => `<th style="color:${s.color}">${s.name}</th>`).join('') + '</tr>';
  d.table.forEach(r => { html += `<tr><td>${r.true_start}-${r.true_end}</td>` + SYSTEMS.map(s => `<td>${cell(r[s.key])}</td>`).join('') + '</tr>'; });
  $('chan-table').innerHTML = html;
}

async function init() {
  if (location.protocol === 'file:') { $('verdict').innerHTML = '<p class="err">This page was opened as a file. Start the backend (<code>python -m uvicorn backend.main:app --port 8000</code>) and open <b>http://127.0.0.1:8000</b> instead.</p>'; return; }
  if (typeof Chart === 'undefined') return;
  try {
    const [summary, seeds, strengths, channels, health] = await Promise.all([api('/api/summary'), api('/api/seeds'), api('/api/strengths'), api('/api/channels'), api('/api/health')]);
    SYSTEMS = health.systems;
    $('legend').innerHTML = `<span><i style="background:${TRUTH}"></i>True anomaly</span>` + SYSTEMS.map(s => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join('');
    renderHero(summary, strengths); renderVerdict(summary); renderTable(summary); renderStrengths(summary, strengths); renderCharts(summary, seeds, strengths);
    const sel = $('chan-select');
    const og = (title, items) => `<optgroup label="${title}">` + items.map(c => `<option value="${c.chan_id}">${c.chan_id} (${c.spacecraft}, ${c.n_true} anomal${c.n_true === 1 ? 'y' : 'ies'})</option>`).join('') + '</optgroup>';
    sel.innerHTML = og('Test channels (never used for tuning)', channels.filter(c => c.set === 'test')) + og('Validation channels (used for tuning)', channels.filter(c => c.set === 'validation'));
    $('seed-select').innerHTML = health.seeds.map(s => `<option value="${s}">${s}</option>`).join('');
    sel.addEventListener('change', loadChannel); $('seed-select').addEventListener('change', loadChannel);
    sel.value = health.demo_channel;
    await loadChannel();
  } catch (e) {
    $('verdict').innerHTML = `<p class="err">Could not load data: ${e.message}. Is the backend running (python -m uvicorn backend.main:app --port 8000) and are you on http://127.0.0.1:8000 ?</p>`;
    console.error(e);
  }
}
init();
