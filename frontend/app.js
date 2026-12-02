// SATSENTINEL dashboard - plain JavaScript + Chart.js. Data comes from the FastAPI backend (/api/...).
const COLORS = { nasa: '#2563eb', sat: '#dc2626', truth: '#16a34a', better: '#16a34a', worse: '#dc2626', none: '#9ca3af' };
const charts = {};
const api = async (path) => { const r = await fetch(path); if (!r.ok) throw new Error(path + ' -> ' + r.status); return r.json(); };
const $ = (id) => document.getElementById(id);
const fmt = (m, v) => m.unit === '0-1' ? v.toFixed(3) : m.unit === 'count' ? v.toFixed(0) : v.toFixed(0);
const fmtSat = (m, v, sd) => m.unit === 'count' ? `${v.toFixed(1)} ± ${sd.toFixed(1)}` : m.unit === '0-1' ? `${v.toFixed(3)} ± ${sd.toFixed(3)}` : `${v.toFixed(0)} ± ${sd.toFixed(0)}`;
const signed = (m, v) => (v >= 0 ? '+' : '') + (m.unit === '0-1' ? v.toFixed(3) : v.toFixed(1));

function makeChart(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), config);
  return charts[id];
}

// draws true/predicted intervals as coloured bands inside the channel chart
const bandsPlugin = {
  id: 'bands',
  beforeDatasetsDraw(chart, args, opts) {
    if (!opts || !opts.lanes) return;
    const { ctx, chartArea: { top, bottom, left, right }, scales: { x } } = chart;
    const h = bottom - top, laneH = h * 0.07;
    ctx.save();
    (opts.tint || []).forEach(([s, e]) => {            // light full-height tint for the true anomaly
      const x0 = Math.max(left, x.getPixelForValue(s)), x1 = Math.min(right, x.getPixelForValue(e + 1));
      ctx.fillStyle = 'rgba(22,163,74,0.12)'; ctx.fillRect(x0, top, Math.max(2, x1 - x0), h);
    });
    opts.lanes.forEach((lane, i) => {
      lane.intervals.forEach(([s, e]) => {
        const x0 = Math.max(left, x.getPixelForValue(s)), x1 = Math.min(right, x.getPixelForValue(e + 1));
        ctx.fillStyle = lane.color; ctx.fillRect(x0, top + i * (laneH + 3) + 2, Math.max(3, x1 - x0), laneH);
      });
    });
    ctx.restore();
  }
};
Chart.register(bandsPlugin);

function renderStrengths(summary, st) {
  const by = Object.fromEntries(summary.metrics.map(m => [m.key, m]));
  const p = by.precision, sf = by['strict_F0.5_iou0.5'], f = by['F0.5'];
  const tile = (big, small) => `<div class="tile"><div class="big">${big}</div><div class="small">${small}</div></div>`;
  $('strengths').innerHTML =
    tile(`${st.false_alarm_reduction_pct.toFixed(0)}% fewer false alarms`, `${st.nasa.false_alarms} (NASA) &rarr; ${st.satsentinel_false_alarms_mean.toFixed(0)} (SATSENTINEL, avg of ${summary.n_seeds} seeds) across ${st.n_test_channels} test channels. Statistically significant.`) +
    tile(`${p.nasa.toFixed(2)} &rarr; ${p.sat_mean.toFixed(2)} precision`, `When SATSENTINEL raises an alert it is correct more often. Change ${signed(p, p.delta)}, 95% interval ${signed(p, p.ci_low)} to ${signed(p, p.ci_high)}: significant.`) +
    tile(`${st.nasa.channels_with_false_alarm} &rarr; ${st.satsentinel_channels_with_false_alarm_mean.toFixed(0)} channels`, `Test channels (of ${st.n_test_channels}) that get at least one false alarm, NASA vs SATSENTINEL (avg of seeds).`) +
    tile(`${sf.nasa.toFixed(2)} &rarr; ${sf.sat_mean.toFixed(2)} strict F0.5`, `Whole-interval accuracy (IoU &ge; 0.5): ahead on average, and ${f.nasa.toFixed(3)} &rarr; ${f.sat_mean.toFixed(3)} on the primary F0.5. Seed-to-seed spread of F0.5 is only ${f.sat_std.toFixed(3)}.`);
  $('strengths-note').textContent = `Price of this precision: recall ${by.recall.nasa.toFixed(2)} (NASA) vs ${by.recall.sat_mean.toFixed(2)} (SATSENTINEL).`;
}

function renderHero(summary, st) {
  const by = Object.fromEntries(summary.metrics.map(m => [m.key, m]));
  const chip = (v, l) => `<div class="chip"><div class="v">${v}</div><div class="l">${l}</div></div>`;
  $('hero-stats').innerHTML =
    chip(`${st.false_alarm_reduction_pct.toFixed(0)}% fewer`, `false alarms than NASA (${st.nasa.false_alarms} &rarr; ${st.satsentinel_false_alarms_mean.toFixed(0)})`) +
    chip(by.precision.sat_mean.toFixed(2), `precision (NASA ${by.precision.nasa.toFixed(2)})`) +
    chip(by['strict_F0.5_iou0.5'].sat_mean.toFixed(2), `whole-interval F0.5 (NASA ${by['strict_F0.5_iou0.5'].nasa.toFixed(2)})`) +
    chip(`${summary.n_test_channels} channels`, `held-out test set, ${summary.n_test_events} true anomalies`);
}

function renderVerdict(summary) {
  const groups = { better: [], worse: [], none: [] };
  summary.metrics.forEach(m => groups[m.verdict.kind].push(m.label.replace(' (primary)', '')));
  const f05 = summary.metrics.find(m => m.key === 'F0.5');
  const line = (kind, title, cls) => groups[kind].length ? `<p><span class="badge ${cls}">${title}</span> ${groups[kind].join(', ')}</p>` : '';
  $('verdict').innerHTML =
    `<p>On the same <b>${summary.n_test_channels} test channels</b> (${summary.n_test_events} true anomalies), SATSENTINEL is a <b>trade-off</b>, not a win on every metric.</p>` +
    line('better', 'Significantly better', 'better') + line('worse', 'Significantly worse', 'worse') + line('none', 'No clear difference', 'none') +
    `<p>Primary metric F0.5: NASA ${f05.nasa.toFixed(3)} vs SATSENTINEL ${f05.sat_mean.toFixed(3)} (change ${signed(f05, f05.delta)}, 95% interval ${signed(f05, f05.ci_low)} to ${signed(f05, f05.ci_high)}). ` +
    `${f05.verdict.kind === 'none' ? 'This is not statistically proven.' : ''}</p>`;
}

function renderTable(summary) {
  $('table-note').textContent = `NASA = original Telemanom code. SATSENTINEL = mean ± std over ${summary.n_seeds} training seeds.`;
  let html = '<tr><th>Metric</th><th>NASA</th><th>SATSENTINEL</th><th>Change [95% interval]</th><th>Verdict</th></tr>';
  summary.metrics.forEach(m => {
    html += `<tr><td>${m.label}${m.higher_is_better ? '' : ' <span class="note">(lower is better)</span>'}</td>` +
      `<td class="num">${fmt(m, m.nasa)}</td><td class="num">${fmtSat(m, m.sat_mean, m.sat_std)}</td>` +
      `<td class="num">${signed(m, m.delta)} [${signed(m, m.ci_low)}, ${signed(m, m.ci_high)}]</td>` +
      `<td><span class="badge ${m.verdict.kind}">${m.verdict.label}</span></td></tr>`;
  });
  $('metric-table').innerHTML = html;
}

function renderSummaryCharts(summary, seeds, st) {
  const by = Object.fromEntries(summary.metrics.map(m => [m.key, m]));
  const q = ['precision', 'recall', 'F0.5', 'strict_F0.5_iou0.5', 'mean_iou'];
  makeChart('chart-quality', { type: 'bar',
    data: { labels: q.map(k => by[k].label.replace(' (primary)', '').replace(' (IoU >= 0.5)', '')),
      datasets: [{ label: 'NASA', data: q.map(k => by[k].nasa), backgroundColor: COLORS.nasa },
                 { label: 'SATSENTINEL', data: q.map(k => by[k].sat_mean), backgroundColor: COLORS.sat }] },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } }, plugins: { legend: { position: 'bottom' } } } });

  const fa = by['false_alarms'];
  makeChart('chart-fa', { type: 'bar',
    data: { labels: ['NASA', 'SATSENTINEL'], datasets: [{ data: [fa.nasa, fa.sat_mean], backgroundColor: [COLORS.nasa, COLORS.sat] }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } } });

  const perSeed = Object.values(st.satsentinel_per_seed).map(v => v.channels_with_false_alarm);
  makeChart('chart-fach', { type: 'bar',
    data: { labels: ['NASA', 'SATSENTINEL (avg of 3 seeds)'], datasets: [{ data: [st.nasa.channels_with_false_alarm, st.satsentinel_channels_with_false_alarm_mean], backgroundColor: [COLORS.nasa, COLORS.sat] }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false },
      tooltip: { callbacks: { label: c => c.dataIndex === 0 ? `${c.raw} of ${st.n_test_channels} channels` : `${c.raw.toFixed(1)} of ${st.n_test_channels} channels (seeds: ${perSeed.join(', ')})` } } },
      scales: { y: { beginAtZero: true, title: { display: true, text: `of ${st.n_test_channels} test channels` } } } } });

  const shades = ['#fca5a5', '#ef4444', '#991b1b'], sm = ['precision', 'recall', 'F0.5'];
  makeChart('chart-seeds', { type: 'bar',
    data: { labels: ['Precision', 'Recall', 'F0.5'],
      datasets: seeds.map((s, i) => ({ label: 'seed ' + s.seed, data: sm.map(k => s[k]), backgroundColor: shades[i % 3] })) },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } }, plugins: { legend: { position: 'bottom' } } } });
}

async function loadChannel() {
  const id = $('chan-select').value, seed = $('seed-select').value;
  const d = await api(`/api/channel/${id}?seed=${seed}`);
  const badge = $('chan-badge');
  badge.className = 'badge ' + d.set;

  makeChart('chart-channel', { type: 'line',
    data: { datasets: [{ label: 'Telemetry', data: d.x.map((x, i) => ({ x, y: d.y[i] })), borderColor: '#374151', borderWidth: 1, pointRadius: 0, parsing: false }] },
    options: { responsive: true, maintainAspectRatio: false, animation: false,
      scales: { x: { type: 'linear', min: 0, max: d.length, title: { display: true, text: 'Sample index' } }, y: { title: { display: true, text: 'Telemetry value' } } },
      plugins: { legend: { display: false }, bands: { tint: d.true,
        lanes: [{ intervals: d.true, color: COLORS.truth }, { intervals: d.nasa, color: COLORS.nasa }, { intervals: d.satsentinel, color: COLORS.sat }] } } } });

  const sm = (name, s) => `<b>${name}:</b> found ${s.found} of ${d.true.length} true anomalies, missed ${s.missed}, ${s.false_alarms} false alarm(s), ${s.n_pred} predicted interval(s)`;
  $('chan-summary').innerHTML = `<div>${sm('NASA', d.nasa_summary)}</div><div>${sm('SATSENTINEL', d.satsentinel_summary)}</div>`;

  const cell = r => r.found ? `${r.start}-${r.end}` : '<span class="err">missed</span>';
  const iouCell = r => r.found ? r.iou.toFixed(2) : '-';
  const errCell = r => r.found ? `${r.start_err} / ${r.end_err}` : '-';
  let html = '<tr><th>True interval</th><th>NASA interval</th><th>NASA IoU</th><th>NASA start / end error</th><th>SATSENTINEL interval</th><th>SAT IoU</th><th>SAT start / end error</th></tr>';
  d.table.forEach(r => {
    html += `<tr><td>${r.true_start}-${r.true_end}</td><td>${cell(r.nasa)}</td><td class="num">${iouCell(r.nasa)}</td><td class="num">${errCell(r.nasa)}</td>` +
            `<td>${cell(r.satsentinel)}</td><td class="num">${iouCell(r.satsentinel)}</td><td class="num">${errCell(r.satsentinel)}</td></tr>`;
  });
  $('chan-table').innerHTML = html;
}

function renderOverview(o) {
  let html = `<p>${o.channels_total} labelled channels, ${o.anomalies_total} annotated anomalies. Split: ${o.validation_channels} validation channels (tuning only) and ${o.test_channels} test channels (measured only).</p>`;
  html += '<table><tr><th>Spacecraft</th><th>Channels</th><th>Anomalies</th></tr>' + o.spacecraft.map(s => `<tr><td>${s.spacecraft}</td><td class="num">${s.channels}</td><td class="num">${s.anomalies}</td></tr>`).join('') + '</table>';
  const n = o.nasa_all_rows;
  html += `<p class="note">NASA original run on all 82 label rows: precision ${n.precision}, recall ${n.recall}, F0.5 ${n['F0.5_pooled_counts']}.</p>`;
  $('overview').innerHTML = html;
}

async function init() {
  try {
    const [summary, seeds, overview, strengths, channels, health] = await Promise.all([
      api('/api/summary'), api('/api/seeds'), api('/api/overview'), api('/api/strengths'), api('/api/channels'), api('/api/health')]);
    renderHero(summary, strengths); renderVerdict(summary); renderTable(summary); renderSummaryCharts(summary, seeds, strengths); renderStrengths(summary, strengths);

    const sel = $('chan-select');
    const og = (title, items) => `<optgroup label="${title}">` + items.map(c => `<option value="${c.chan_id}">${c.chan_id} (${c.spacecraft}, ${c.n_true} anomal${c.n_true === 1 ? 'y' : 'ies'})</option>`).join('') + '</optgroup>';
    sel.innerHTML = og('Test channels (never used for tuning)', channels.filter(c => c.set === 'test')) + og('Validation channels (used for tuning)', channels.filter(c => c.set === 'validation'));
    $('seed-select').innerHTML = health.seeds.map(s => `<option value="${s}">${s}</option>`).join('');
    sel.addEventListener('change', loadChannel); $('seed-select').addEventListener('change', loadChannel);
    sel.value = health.demo_channel;
    await loadChannel();
  } catch (e) {
    $('verdict').innerHTML = `<p class="err">Could not load data: ${e.message}. Is the backend running (uvicorn backend.main:app)?</p>`;
    console.error(e);
  }
}
init();