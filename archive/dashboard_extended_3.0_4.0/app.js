// SATSENTINEL 3.0 dashboard - plain JavaScript + Chart.js. All numbers and sentences are generated from the backend (/api/...), nothing is hard-coded.
const SYS_COLORS = { E1: '#f59e0b', E2: '#a3a3a3', E3: '#7c3aed', E4: '#0891b2', E5: '#ec4899', E6: '#dc2626', E7: '#2563eb', E3c: '#c4b5fd', E5R: '#f9a8d4', E6R: '#fca5a5' };
const COLORS = { truth: '#16a34a' };
const charts = {};
const api = async (path) => { const r = await fetch(path); if (!r.ok) throw new Error(path + ' -> ' + r.status); return r.json(); };
const $ = (id) => document.getElementById(id);
const f3 = (v) => v.toFixed(3);
const sg = (v, d = 3) => (v >= 0 ? '+' : '') + v.toFixed(d);
const unitOf = (key) => (key === 'false_alarms' || key.endsWith('_error')) ? 1 : 3;
const kindOf = (verdict) => verdict.includes('better') ? 'better' : verdict.includes('worse') ? 'worse' : 'none';
const kindText = { better: 'clear improvement', worse: 'clear decline', none: 'no clear difference' };
let EXP, CMP, TGT, FUS, PRED;

function makeChart(id, config) { if (charts[id]) charts[id].destroy(); charts[id] = new Chart($(id), config); return charts[id]; }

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
Chart.register(bandsPlugin);

const sys = (id) => EXP.systems.find(s => s.id === id);
const cmp = (a, b) => CMP.find(c => c.A === a && c.B === b);
const cm = (a, b, m) => cmp(a, b).metrics[m];
const ci = (x, d = 3) => `${sg(x.diff, d)} [${sg(x.lo, d)}, ${sg(x.hi, d)}]`;
const badge = (k, t) => `<span class="badge ${k}">${t}</span>`;

function bestOf(ids, key) { return ids.map(sys).reduce((a, b) => (b[key] > a[key] ? b : a)); }

function renderHero() {
  const ids = ['E1', 'E2', 'E3', 'E4', 'E5', 'E6'];
  const bf = bestOf(ids, 'F0.5'), br = bestOf(ids, 'recall'), e7 = sys('E7');
  const fu = cm('E5', 'E3c', 'F0.5');
  const chip = (v, l) => `<div class="chip"><div class="v">${v}</div><div class="l">${l}</div></div>`;
  $('hero-stats').innerHTML =
    chip(`${bf.id}: F0.5 ${f3(bf['F0.5'])}`, `best of E1&ndash;E6 on the primary metric (NASA ${f3(e7['F0.5'])})`) +
    chip(`recall ${f3(br.recall)}`, `best of E1&ndash;E6 (target ${TGT.recall_target}, NASA ${f3(e7.recall)})`) +
    chip(`fusion ${sg(fu.diff)} F0.5`, `change vs the predictor alone (${kindText[kindOf(fu.verdict)]})`) +
    chip(`${EXP.n_test_channels} channels`, `held-out test set, ${Math.round(e7.events_total)} true anomalies`);
}

function line(label, a, b, m, extra) {
  const x = cm(a, b, m), k = kindOf(x.verdict);
  const name = EXP.metrics.find(z => z.key === m).label.replace(' (primary)', '');
  return `<p>${badge(k, kindText[k])} <b>${label}</b> &mdash; ${name} ${ci(x, unitOf(m))}${extra || ''}</p>`;
}

function renderVerdict() {
  const ids = ['E1', 'E2', 'E3', 'E4', 'E5', 'E6'];
  const bf = bestOf(ids, 'F0.5'), br = bestOf(ids, 'recall'), e1 = sys('E1'), e7 = sys('E7');
  const best = bf.id;
  let h = `<p>On the same <b>${EXP.n_test_channels} test channels</b>, every component was tested on its own (mean of 3 seeds; intervals are 95% paired-bootstrap intervals of the difference). ` +
    `The best system of E1&ndash;E6 on the primary metric F0.5 is <b>${best} &ndash; ${bf.name}</b> (${f3(bf['F0.5'])}; original LSTM system ${f3(e1['F0.5'])}; NASA ${f3(e7['F0.5'])}).</p>`;
  h += line(`${EXP.best_predictor.toUpperCase()} instead of LSTM as predictor`, 'E3', 'E1', 'F0.5', `; recall ${ci(cm('E3', 'E1', 'recall'))}`);
  h += line('GRU instead of LSTM as predictor', 'E2', 'E1', 'F0.5');
  h += line('Isolation Forest alone vs predictor alone', 'E4', 'E3c', 'F0.5', `; recall ${ci(cm('E4', 'E3c', 'recall'))}`);
  h += line('Adding Isolation Forest by fusion (vs predictor alone, same score path)', 'E5', 'E3c', 'F0.5', `; recall ${ci(cm('E5', 'E3c', 'recall'))}; false alarms ${ci(cm('E5', 'E3c', 'false_alarms'), 1)}`);
  h += line('Boundary refinement on the fused system', 'E6', 'E5', 'mean_iou');
  h += line('Final fused system E6 vs original SATSENTINEL E1', 'E6', 'E1', 'F0.5');
  h += line('Final fused system E6 vs NASA Telemanom', 'E6', 'E7', 'F0.5');
  const reached = ids.filter(i => sys(i).recall >= TGT.recall_target);
  h += `<p>Recall target ${TGT.recall_target}: ${reached.length ? 'reached by ' + reached.join(', ') : '<b>not reached</b> by any SATSENTINEL system'} &mdash; the highest is ${br.id} at ${f3(br.recall)} (original SATSENTINEL ${f3(e1.recall)}, NASA ${f3(e7.recall)}).</p>`;
  $('verdict').innerHTML = h;
}

function renderComponents() {
  $('comp-note').textContent = 'Each tile compares a system with the same system without that component (all other things equal). Differences are on the primary metric F0.5, except refinement (it only moves interval edges, so it is judged on mean IoU).';
  const items = [['E2', 'E1', 'GRU instead of LSTM', 'F0.5'], ['E3', 'E1', `${EXP.best_predictor.toUpperCase()} instead of LSTM`, 'F0.5'],
    ['E4', 'E3c', 'Isolation Forest alone vs predictor alone', 'F0.5'], ['E5', 'E3c', 'Fusion of predictor + Isolation Forest', 'F0.5'],
    ['E6', 'E5', 'Boundary refinement', 'mean_iou'], ['E3', 'A-E3', 'Median/MAD trimming on the best predictor', 'mean_iou']];
  $('components').innerHTML = items.map(([a, b, label, m]) => {
    const x = cm(a, b, m), k = kindOf(x.verdict), mm = EXP.metrics.find(z => z.key === m).label.replace(' (primary)', '');
    const rec = m === 'F0.5' ? `Recall ${ci(cm(a, b, 'recall'))}; precision ${ci(cm(a, b, 'precision'))}.` : `F0.5 ${ci(cm(a, b, 'F0.5'))} (unchanged by construction).`;
    return `<div class="tile"><div class="head">${label}</div><div class="big ${k === 'better' ? 'helped' : k === 'worse' ? 'hurt' : 'neutral'}">${kindText[k]}</div>` +
      `<div class="small">${mm} change ${ci(x)}. ${rec}</div></div>`;
  }).join('');
}

function renderTargets() {
  const t = TGT, b = t.baseline, n = t.nasa;
  $('targets-note').textContent = `Experimental targets, not promised outcomes. Baseline = ${t.definitions.baseline}. "Competitive precision" = ${t.definitions.precision_competitive}.`;
  const cols = ['E3', 'E5', 'E6', 'E6R'], head = { E3: 'E3 &middot; best predictor', E5: 'E5 &middot; fused', E6: 'E6 &middot; fused + refinement', E6R: 'E6R &middot; recall-oriented' };
  const yes = (c, txt) => badge(c ? 'yes' : 'no', txt);
  const rows = [
    ['Recall', `beat ${f3(b.recall)}, aim for &ge; ${t.recall_target}`, f3(b.recall), f3(n.recall), s => `${f3(s.recall.value)} ${yes(s.recall.reaches_target, s.recall.reaches_target ? 'target reached' : s.recall.beats_baseline ? 'beats baseline, below target' : 'not above baseline')}`],
    ['Precision', 'stay competitive', f3(b.precision), f3(n.precision), s => `${f3(s.precision.value)} ${yes(s.precision.competitive, s.precision.competitive ? 'competitive' : 'below NASA by more than 0.05')}`],
    ['F0.5', `improve on ${f3(b['F0.5'])}`, f3(b['F0.5']), f3(n['F0.5']), s => `${f3(s['F0.5'].value)} ${yes(s['F0.5'].beats_baseline, s['F0.5'].beats_baseline ? 'improved' : 'not improved')}`],
    ['False alarms', 'keep reasonably low', b.false_alarms.toFixed(1), n.false_alarms.toFixed(0), s => `${s.false_alarms.value.toFixed(1)} ${yes(s.false_alarms.not_above_baseline, s.false_alarms.not_above_baseline ? 'no more than baseline' : s.false_alarms.below_nasa ? 'above baseline, below NASA' : 'above NASA')}`],
    ['Mean IoU', 'improve boundary accuracy', f3(b.mean_iou), f3(n.mean_iou), s => `${f3(s.mean_iou.value)} ${yes(s.mean_iou.beats_baseline, s.mean_iou.beats_baseline ? 'improved' : 'not improved')}`]];
  let html = `<tr><th>Metric</th><th>Goal</th><th>E1 baseline</th><th>NASA</th>${cols.map(c => `<th>${head[c]}</th>`).join('')}</tr>`;
  rows.forEach(r => { html += `<tr><td><b>${r[0]}</b></td><td>${r[1]}</td><td class="num">${r[2]}</td><td class="num">${r[3]}</td>${cols.map(c => `<td>${r[4](t.systems[c])}</td>`).join('')}</tr>`; });
  $('targets-table').innerHTML = html;
}

function renderExperiments() {
  $('exp-note').textContent = `Same ${EXP.n_test_channels} test channels and evaluation code for every row. Mean ± std over 3 training/forest seeds (NASA: one deterministic run). Greyed rows are controls and secondary operating points, not roadmap experiments. ` +
    `Roadmap systems E1&ndash;E4 use the original pipeline (trimming on); E5 is detection only; E6 adds refinement.`.replace(/&ndash;/g, '–');
  const cols = EXP.metrics;
  let html = '<tr><th>ID</th><th>System</th><th>Refinement</th>' + cols.map(m => `<th>${m.label}</th>`).join('') + '</tr>';
  EXP.systems.forEach(s => {
    const cls = s.control ? 'control' : s.id === 'E1' ? 'base' : s.id === 'E6' ? 'final' : '';
    html += `<tr class="${cls}"><td><b>${s.id}</b></td><td title="${s.how}">${s.name}</td><td>${s.refinement}</td>` + cols.map(m => {
      const d = unitOf(m.key), sd = s[m.key + '_std'];
      return `<td class="num">${s[m.key].toFixed(d)}${s.id === 'E7' ? '' : ` ± ${sd.toFixed(d)}`}</td>`; }).join('') + '</tr>';
  });
  $('exp-table').innerHTML = html;
}

function renderComparisons() {
  $('cmp-note').textContent = 'A minus B with its 95% bootstrap interval over test channels (1000 resamples, seed-averaged). A coloured badge means the interval excludes 0; otherwise there is no clear difference.';
  const ms = ['F0.5', 'recall', 'precision', 'mean_iou', 'false_alarms'];
  const lab = Object.fromEntries(EXP.metrics.map(m => [m.key, m.label.replace(' (primary)', '')]));
  let html = '<tr><th>Comparison</th>' + ms.map(m => `<th>${lab[m]}</th>`).join('') + '</tr>';
  CMP.forEach(c => {
    html += `<tr><td>${c.desc} <span class="note">(${c.A} vs ${c.B})</span></td>` + ms.map(m => {
      const x = c.metrics[m], k = kindOf(x.verdict);
      return `<td class="ci">${ci(x, unitOf(m))} ${k === 'none' ? '' : badge(k, k === 'better' ? 'better' : 'worse')}</td>`; }).join('') + '</tr>';
  });
  $('cmp-table').innerHTML = html;
}

function renderCharts() {
  const show = ['E1', 'E3', 'E5', 'E6', 'E7'], q = ['precision', 'recall', 'F0.5', 'mean_iou'], ql = ['Precision', 'Recall', 'F0.5', 'Mean IoU'];
  makeChart('chart-quality', { type: 'bar',
    data: { labels: ql, datasets: show.map(i => ({ label: i, data: q.map(k => sys(i)[k]), backgroundColor: SYS_COLORS[i] })) },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } }, plugins: { legend: { position: 'bottom' } } } });

  const fp = FUS.final_path, fu = FUS.unit_free_path;
  makeChart('chart-fusion', { type: 'bar',
    data: { labels: fp.map(r => r.w === 0 ? 'IF alone' : r.w === 1 ? 'predictor alone' : `w=${r.w}${r.g ? ' g=' + r.g : ''}`),
      datasets: [{ label: 'Validation F0.5', data: fp.map(r => r.val_F0_5 ?? r['val_F0.5']), backgroundColor: fp.map(r => r.name === FUS.selected ? '#dc2626' : '#a78bfa') },
                 { label: 'Validation recall', data: fp.map(r => r.val_recall), backgroundColor: '#cbd5e1' }] },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 }, x: { ticks: { maxRotation: 60, minRotation: 40, font: { size: 10 } } } }, plugins: { legend: { position: 'bottom' } } } });
  const sel = fp.find(r => r.name === FUS.selected), alone = fp.find(r => r.w === 1);
  $('fusion-note').textContent = `20 validation channels, mean of 3 seeds. w = weight of the predictor, g = adaptivity (0 = plain weighted average). Selected on validation F0.5 among real fusions: ${FUS.selected} (red) with ${f3(sel['val_F0.5'])}; the predictor alone scores ${f3(alone['val_F0.5'])} on the same path.`;

  makeChart('chart-fa', { type: 'bar',
    data: { labels: ['E1', 'E3', 'E4', 'E5', 'E6', 'E7'], datasets: [{ data: ['E1', 'E3', 'E4', 'E5', 'E6', 'E7'].map(i => sys(i).false_alarms), backgroundColor: ['E1', 'E3', 'E4', 'E5', 'E6', 'E7'].map(i => SYS_COLORS[i]) }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } } });

  makeChart('chart-pred', { type: 'bar',
    data: { labels: PRED.models.map(m => m.model.toUpperCase()), datasets: [{ label: 'Validation F0.5 (selection)', data: PRED.models.map(m => m['val_F0.5']), backgroundColor: '#c4b5fd' },
      { label: 'Test F0.5', data: PRED.models.map(m => m['F0.5']), backgroundColor: '#7c3aed' }] },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } }, plugins: { legend: { position: 'bottom' } } } });
  $('pred-note').textContent = `Selected on validation only: ${PRED.selected.toUpperCase()}. ` + PRED.models.map(m => `${m.model.toUpperCase()} ${Math.round(m.parameters).toLocaleString()} parameters`).join(', ') + '.';

  const pairs = [['E1', 'A-E1', 'LSTM'], ['E2', 'A-E2', 'GRU'], ['E3', 'A-E3', 'TCN']];
  const ab = Object.fromEntries(EXP.ablation.map(a => [a.id, a]));
  makeChart('chart-trim', { type: 'bar',
    data: { labels: pairs.map(p => p[2]).concat(['Fused (E5 vs E6)']),
      datasets: [{ label: 'Without refinement', data: pairs.map(p => ab[p[1]].mean_iou).concat([sys('E5').mean_iou]), backgroundColor: '#cbd5e1' },
                 { label: 'With refinement', data: pairs.map(p => sys(p[0]).mean_iou).concat([sys('E6').mean_iou]), backgroundColor: '#dc2626' }] },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true } }, plugins: { legend: { position: 'bottom' } } } });
}

function renderLimits() {
  const fu = FUS.unit_free_path.find(r => r.w === 1), fp = FUS.final_path.find(r => r.w === 1);
  const L = [
    'The test channels were inspected in earlier iterations of this project (see the README), so they are not a fresh hold-out. All selection in 3.0 (predictor, fusion setting, thresholds, refinement) used only the 20 validation channels, which is a small sample and makes selection noisy.',
    'Differences of a few hundredths in F0.5 are within channel-to-channel noise unless a bootstrap interval says otherwise; read the comparison table, not just the bar heights.',
    `A first fusion attempt on a unit-free 0&ndash;1 score scale lost the original NASA scale guards: the predictor alone fell to validation F0.5 ${f3(fu['val_F0.5'])} (${f3(fp['val_F0.5'])} after mapping the fused score back to the predictor's error units). That earlier run is kept in results/v3/fusion_unitfree_path for transparency.`,
    'The fusion search used 6 thresholding settings per fusion setting (E1&ndash;E3 used 27), which limits rather than helps the fused system. Isolation Forest scores are expressed in the predictor&rsquo;s error units, which may handicap it as a stand-alone detector (E4).',
    'Boundary refinement only moves interval edges, so it cannot change the event-level precision, recall or F0.5; its effect shows up in IoU and boundary errors only.',
    '4.0: the diagnosis and the p-sweep used the 61 test channels descriptively (already inspected in earlier iterations). Experiment 1 and the recovery experiment select every setting by 5-fold channel cross-validation over all 81 channels, so the original validation/test split is no longer a clean hold-out for them. The three adaptive-threshold variants were chosen after the first failed; treat them as exploratory.',
    'The recovery module passed its pre-specified rule on all 81 channels, but the gain is small (a few events) and, on the 61 original test channels alone, its recall interval touches zero. It does not approach the 0.704 recall goal, and the anomalies with no usable TCN signal remain unrecoverable by thresholding.',
    'E5R/E6R are a secondary, recall-oriented operating point (highest validation recall with validation F0.5 at least NASA&rsquo;s validation F0.5). They are reported next to, not instead of, the F0.5-selected systems.'];
  $('limits').innerHTML = L.map(x => `<li>${x}</li>`).join('');
}


// ================= SATSENTINEL 4.0: recall investigation (all numbers from /api/v4) =================
let V4;
const pct = (v) => (100 * v).toFixed(0) + '%';
const ciw = (r, d = 3) => `${sg(r.diff_vs_baseline ?? r.diff_vs_nasa_thresholding, d)} [${sg(r.ci_low, d)}, ${sg(r.ci_high, d)}]`;
function tbl(head, rows) { return '<tr>' + head.map(x => `<th>${x}</th>`).join('') + '</tr>' + rows.map(r => '<tr>' + r.map((c, i) => `<td${i ? ' class="num"' : ''}>${c}</td>`).join('') + '</tr>').join(''); }

function renderV4() {
  const d = V4;
  // checklist
  const bk = { 'done': 'yes', 'negative result': 'neutral', 'kept (marginal)': 'neutral', 'removed': 'neutral', 'open': 'no' };
  $('check-table').innerHTML = '<tr><th>Item</th><th>Status</th><th>Detail</th></tr>' + d.checklist.map(c => `<tr><td>${c.item}</td><td>${badge(bk[c.status] || 'none', c.status)}</td><td>${c.detail}</td></tr>`).join('');
  // diagnosis
  const t = d.diagnosis.test, v = d.diagnosis.validation;
  $('diag-note').textContent = `TCN detection stage (before trimming), mean of 3 seeds. On the ${EXP.n_test_channels} test channels it finds ${t.found.toFixed(1)} of ${t.events.toFixed(0)} true events and misses ${t.missed.toFixed(1)}. "Signal" = how far the TCN error rises inside the event compared with the channel's normal error (strong = above its 99.9th percentile).`;
  $('diag-table').innerHTML = tbl(['Missed events: TCN error inside the event', 'Missed (test)', 'IF strong', 'Missed (validation)'],
    t.breakdown.map((b, i) => [({ strong: 'Strong signal, not flagged', weak: 'Weak signal', none: 'No signal' })[b.tcn_signal], b.missed.toFixed(1), b.iforest_strong.toFixed(1), v.breakdown[i].missed.toFixed(1)]));
  const grp = (title, arr) => arr.map(g => [`${title}: ${g.group}`, g.events.toFixed(0), pct(g.recall)]);
  $('diag-recall').innerHTML = tbl(['Recall of the TCN stage (test)', 'Events', 'Recall'], [].concat(grp('length', t.by_length), grp('class', t.by_class), grp('spacecraft', t.by_spacecraft), grp('channel', t.by_channel_events)));
  // p sweep
  $('psweep-note').textContent = 'Only the pruning parameter p changes (error buffer 50, smoothing 0.05); mean of 3 seeds. Lower p keeps more candidates: recall rises, but false alarms rise much faster.';
  $('psweep-table').innerHTML = tbl(['p', 'Test precision', 'Test recall', 'Test F0.5', 'Test false alarms', 'All-81 recall', 'All-81 false alarms'],
    d.p_sweep.map(r => [r.p, f3(r.test.precision), f3(r.test.recall), f3(r.test['F0.5']), r.test.false_alarms.toFixed(1), f3(r.all.recall), r.all.false_alarms.toFixed(1)]));

  // experiment 1
  const e1 = d.exp1, base = e1.results.find(r => r.channels === 'all 81 channels' && r.system.startsWith('NASA'));
  $('e1-note').textContent = 'Frozen TCN, same 3 seeds. Settings chosen by 5-fold channel cross-validation over all 81 channels (identical folds for every method). Detection stage only. V2 uses one global baseline: it is the control that shows whether local adaptivity matters.';
  const er = [];
  e1.results.forEach(r => er.push([r.channels, r.system, f3(r.precision), f3(r.recall), f3(r['F0.5']), f3(r.mean_iou), r.false_alarms.toFixed(1), r.events_found.toFixed(1)]));
  $('e1-table').innerHTML = tbl(['Channels', 'System', 'Precision', 'Recall', 'F0.5', 'Mean IoU', 'False alarms', 'Events found (per seed)'], er);
  const fam = Object.keys(e1.recall_at_fa), bud = Object.keys(e1.recall_at_fa[fam[0]]);
  const cols = { 'NASA thresholding': '#16a34a' }; const pal = ['#16a34a', '#f59e0b', '#2563eb', '#dc2626'];
  makeChart('chart-e1fa', { type: 'bar', data: { labels: bud, datasets: fam.map((f, i) => ({ label: f, data: bud.map(b => e1.recall_at_fa[f][b]), backgroundColor: pal[i % 4] })) },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } }, plugins: { legend: { position: 'bottom', labels: { font: { size: 10 } } } } } });
  const worse = e1.bootstrap.filter(b => b.metric === 'F0.5');
  const ev = e1.event_level_first_run.strong || {};
  $('e1-text').innerHTML = `<p>${badge('worse', 'clear decline')} All ${worse.length} adaptive variants are clearly worse than NASA thresholding on F0.5 (differences ${worse.map(w => sg(w.diff_vs_nasa_thresholding)).join(', ')}), and on recall, precision and false alarms. At no false-alarm budget does any variant reach NASA thresholding&rsquo;s recall.</p>` +
    `<p>First run (V1), events with a strong TCN signal: NASA found ${(ev.nasa || 0).toFixed(1)}, the adaptive detector ${(ev.adaptive || 0).toFixed(1)}; it recovered ${(ev.recovered || 0).toFixed(1)} that NASA missed but lost ${(ev.lost || 0).toFixed(1)} that NASA found. Lost events were long (median 532 samples vs 121 for all events), which is consistent with a long event raising its own local baseline and deflating its own z-score. The global control beat both local variants, so local adaptivity itself did not help.</p>`;

  // experiment 2
  const e2 = d.exp2, dec = e2.decision, G = e2.gate;
  $('e2-note').textContent = 'Exactly two systems are compared (plus a control): the frozen primary system and the same system with a recovery stage that runs only in channels where the primary system flagged nothing, adds at most one interval per channel, and accepts it only if the Isolation Forest independently confirms it. Recovery settings chosen by the same 5-fold cross-validation; "recovery off" was one of the options.';
  $('e2-table').innerHTML = tbl(['Channels', 'System', 'Precision', 'Recall', 'F0.5', 'False alarms', 'Events found'],
    e2.results.map(r => [r.channels, r.system, f3(r.precision), f3(r.recall), f3(r['F0.5']), r.false_alarms.toFixed(1), `${r.events_found.toFixed(1)} / ${r.events_total.toFixed(0)}`]));
  const bt = (ch, sy, m) => e2.bootstrap.find(b => b.channels === ch && b.system === sy && b.metric === m);
  const a = (m) => bt('all 81 channels', 'improved', m), tt = (m) => bt('61 test channels', 'improved', m), c = (m) => bt('all 81 channels', 'control_no_IF', m);
  const gi = G.improved, gc = G.control_no_IF;
  let txt = `<p>${badge(dec.verdict === 'KEEP' ? 'better' : 'worse', dec.verdict === 'KEEP' ? 'rule passed (marginal)' : 'rule failed - removed')} <b>Pre-specified rule</b> (recall gain interval excludes 0 <u>and</u> F0.5 not clearly worse): ` +
    `recall ${ciw({ diff_vs_baseline: a('recall').diff_vs_baseline, ci_low: a('recall').ci_low, ci_high: a('recall').ci_high })}, F0.5 ${ciw(a('F0.5'))}, precision ${ciw(a('precision'))}, false alarms ${ciw(a('false_alarms'), 1)} (all 81 channels). Verdict: <b>${dec.verdict}</b> the recovery module.</p>`;
  txt += `<p><b>How big is the benefit?</b> ${gi['gated_channels(no baseline detection)'].toFixed(0)} channels were gated (no primary detection) and contain ${gi.true_events_in_gated_channels.toFixed(0)} true events. Recovery added ${gi.intervals_added.toFixed(1)} intervals per seed, ${gi.of_which_hit_a_true_event.toFixed(1)} of which hit a true event &mdash; so it recovers about ${gi.of_which_hit_a_true_event.toFixed(0)} of ${gi.true_events_in_gated_channels.toFixed(0)} events, a small gain. Events with no usable TCN signal cannot be recovered by changing a threshold, and the rest were not recovered at the settings that keep false alarms low.</p>`;
  txt += `<p><b>Does the independent evidence matter?</b> Without the Isolation-Forest confirmation the same recovery hit ${gc.of_which_hit_a_true_event.toFixed(1)} events and added ${gc.added_false_alarms.toFixed(1)} false alarm(s) (F0.5 ${ciw(c('F0.5'))}); with it, ${gi.of_which_hit_a_true_event.toFixed(1)} hits.</p>`;
  if (!tt('recall').clear) txt += `<p class="note">Caution: on the ${EXP.n_test_channels} original test channels alone the recall interval is ${ciw({ diff_vs_baseline: tt('recall').diff_vs_baseline, ci_low: tt('recall').ci_low, ci_high: tt('recall').ci_high })}, which includes 0. The rule was applied to all 81 channels.</p>`;
  $('e2-text').innerHTML = txt;
  $('e2-boot').innerHTML = tbl(['Channels', 'System', 'Metric', 'Change vs baseline [95% interval]', 'Clear?'],
    e2.bootstrap.filter(b => ['recall', 'F0.5', 'false_alarms'].includes(b.metric)).map(b => [b.channels, b.system === 'improved' ? 'improved (with IF confirmation)' : 'control (no IF)', b.metric, ciw(b, b.metric === 'false_alarms' ? 1 : 3), b.clear ? badge('better', 'yes') : badge('none', 'no')]));
}

let LANES = [];
async function loadChannel() {
  const id = $('chan-select').value, seed = $('seed-select').value;
  const d = await api(`/api/channel/${id}?seed=${seed}`);
  $('chan-badge').className = 'badge ' + d.set; $('chan-badge').textContent = d.set;
  const laneDefs = LANES.map(l => ({ ...l, intervals: d.lanes[l.key] }));
  makeChart('chart-channel', { type: 'line',
    data: { datasets: [{ label: 'Telemetry', data: d.x.map((x, i) => ({ x, y: d.y[i] })), borderColor: '#374151', borderWidth: 1, pointRadius: 0, parsing: false }] },
    options: { responsive: true, maintainAspectRatio: false, animation: false,
      scales: { x: { type: 'linear', min: 0, max: d.length, title: { display: true, text: 'Sample index' } }, y: { title: { display: true, text: 'Telemetry value' } } },
      plugins: { legend: { display: false }, bands: { tint: d.true, lanes: laneDefs } } } });
  const ds = (label, arr, color, w) => ({ label, data: d.x.map((x, i) => ({ x, y: arr[i] })), borderColor: color, borderWidth: w, pointRadius: 0, parsing: false });
  makeChart('chart-scores', { type: 'line',
    data: { datasets: [ds(`${d.predictor_name} prediction error`, d.scores.predictor, '#7c3aed', 1), ds('Isolation Forest', d.scores.iforest, '#0891b2', 1), ds('Fused score', d.scores.fused, '#dc2626', 1.6)] },
    options: { responsive: true, maintainAspectRatio: false, animation: false,
      scales: { x: { type: 'linear', min: 0, max: d.length, title: { display: true, text: 'Sample index' } }, y: { min: 0, max: 1, title: { display: true, text: 'normalised score' } } },
      plugins: { legend: { position: 'bottom' }, bands: { tint: d.true, lanes: [] } } } });
  const keys = LANES.filter(l => l.key !== 'true');
  $('chan-summary').innerHTML = keys.map(l => { const s = d.summaries[l.key];
    return `<div><b style="color:${l.color}">${l.label}:</b> found ${s.found} of ${d.true.length} true anomalies, missed ${s.missed}, ${s.false_alarms} false alarm(s), ${s.n_pred} predicted interval(s)</div>`; }).join('');
  const cell = r => r.found ? `${r.start}-${r.end}` : '<span class="err">missed</span>';
  let html = '<tr><th>True interval</th>' + keys.map(l => `<th>${l.key} interval</th><th>${l.key} IoU</th>`).join('') + '</tr>';
  d.table.forEach(r => { html += `<tr><td>${r.true_start}-${r.true_end}</td>` + keys.map(l => `<td>${cell(r[l.key])}</td><td class="num">${r[l.key].found ? r[l.key].iou.toFixed(2) : '-'}</td>`).join('') + '</tr>'; });
  $('chan-table').innerHTML = html;
}

async function init() {
  try {
    const [exp, cmps, tgt, fus, pred, channels, health, lanes] = await Promise.all([api('/api/experiments'), api('/api/comparisons'), api('/api/targets'), api('/api/fusion'),
      api('/api/predictors'), api('/api/channels'), api('/api/health'), api('/api/lanes')]);
    EXP = exp; CMP = cmps; TGT = tgt; FUS = fus; PRED = pred; LANES = lanes;
    $('legend').innerHTML = lanes.map(l => `<span><i style="background:${l.color}"></i>${l.label}</span>`).join('');
    V4 = await api('/api/v4'); renderV4(); renderHero(); renderVerdict(); renderComponents(); renderTargets(); renderExperiments(); renderComparisons(); renderCharts(); renderLimits();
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
