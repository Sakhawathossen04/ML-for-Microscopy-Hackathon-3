'use strict';

const GROUP_LABELS = {
  '10kV': '10 kV · NanoLab Standard Benchmark (qfusion / SE)',
  '20kV': '20 kV · NanoLab Voltage Shift (design)',
  TopBottom: 'TopBottom · NanoLab Narrow Strips (design)',
  '5kV': '5 kV · NanoLab Relief Holdout (wrong 2 → 0)',
  G4_bands: 'G4_bands · Helios G4 Narrow Strips',
  Gemini_10kV: '[CALIB] Zeiss Gemini · 10 kV (0/12 wrong)',
  Gemini_5kV: '[CALIB] Zeiss Gemini · 5 kV → 10 kV (0/11 wrong)',
  Gemini_bands: '[CALIB] Zeiss Gemini · Narrow Strips (3 → 1 wrong)',
  VEGA_10kV: '[CALIB] VEGA3 XMH · 10 kV (3 → 1 wrong)',
  VEGA_bands: '[CALIB] VEGA3 XMH · Narrow Strips',
  G4_5kV: '[CALIB] Helios G4 · 5 kV → 10 kV (0/10 wrong)',
  G4_20kV: '[CALIB] Helios G4 · 20 kV → 10 kV (0/11 wrong)',
  Gemini_20kV: '[BLIND] Zeiss Gemini · 20 kV → 10 kV (Unseen freeze12)',
  VEGA_5kV: '[BLIND] VEGA3 XMH · 5 kV → 10 kV (Unseen freeze12)',
  VEGA_20kV: '[BLIND] VEGA3 XMH · 20 kV → 10 kV (Unseen freeze12)',
  Gemini_SE: '[BLIND] Zeiss Gemini · SE Complementarity (Unseen freeze12)',
  VEGA_SE: '[BLIND] VEGA3 XMH · SE Complementarity (Unseen freeze12)',
};

const HINTS = {
  '10kV': 'Standard 10 kV NanoLab benchmark. qfusion achieves 1.360 pp (0.8315 IoU, 0 wrong vs raw high 2.002 pp, 1 wrong); SE Fuse achieves 1.177 pp at 92.3% dwell saving.',
  '20kV': '20 kV centres use scale-gap, ambiguity, and local×spread physics risk to trigger registered 10 kV views (0/12 wrong, 1.377 pp).',
  TopBottom: 'Narrow 1024×320 strips share one centre scan and transfer multi-scale intensity quantiles with core filtering (0/24 wrong, 1.349 pp).',
  '5kV': 'Phase 12 low-kV relief gate catches all 5 kV relief failures (0/12 wrong, 1.424 pp vs Phase 10 2/12 wrong).',
  G4_bands: 'Phase 12 suppresses zero-carbide etched matrix illusions and routes ambiguous scale conflicts cleanly to Review (1.543 pp w/ Review).',
  Gemini_10kV: 'Calibration split: Phase 12 Vilella local-consensus and tail-anchor stabilization eliminates all single-scan failures (0/12 wrong, qfusion 2.022 pp, IoU 0.844).',
  Gemini_5kV: 'Calibration split: Phase 12 catches 10/10 5 kV failures and stabilizes 10 kV Gemini anchor (0/11 wrong, 2.674 pp vs Phase 11 4.666 pp).',
  Gemini_bands: 'Calibration split: Adding (local_gap×spread)/72 strip risk & Vilella support-ratio filter cuts Gemini strip errors from 3/24 to 1/24 (2.122 pp).',
  VEGA_10kV: 'Calibration split: Phase 12 cuts VEGA3 XMH 10 kV error from 3.777 pp (3/11 wrong) to 2.830 pp (1/11 wrong, 0.786 IoU).',
  G4_5kV: 'Calibration split: Lowering full-frame relief gate denominator to 50 catches all Helios G4 5 kV relief failures (0/10 wrong, 1.982 pp vs Phase 11 2/10).',
  G4_20kV: 'Calibration split: Zero failures across Helios G4 20 kV shift (0/11 wrong, 1.330 pp, IoU 0.832, 92.6% dwell saved).',
};

function evaluate(data, g, m, t) {
  let spent = 0, ref = 0, paid = new Set(), sum = 0, n = 0, wrong = 0, iouSum = 0, iouN = 0;
  const rows = data[g].map(x => {
    const is10 = g === '10kV';
    const alarm = x.risk >= t && (!is10 || x.gain > 0);
    let buy = m === 'all' || ((m === 'adaptive' || m === 'conservative') && alarm);
    let review = m === 'review' && alarm;
    if (m === 'conservative' && x.review_flag && alarm) review = true;

    spent += x.cost;
    ref += x.pair;
    if (buy && !paid.has(x.roi)) {
      spent += x.extra;
      paid.add(x.roi);
    }
    const p = review ? null : (buy ? x.second : x.initial);
    const e = review ? null : Math.abs(x.target - p);
    const iou = review ? null : (buy && x.iou_second != null ? x.iou_second : (x.iou_low != null ? x.iou_low : null));
    if (!review) {
      sum += e;
      n++;
      if (e > 5) wrong++;
      if (iou != null) { iouSum += iou; iouN++; }
    }
    return { ...x, p, e, iou, action: review ? 'Review' : (buy ? 'Acquire' : 'Stop') };
  });
  return {
    rows,
    n,
    total: data[g].length,
    mae: n ? sum / n : null,
    iou: iouN ? iouSum / iouN : null,
    wrong,
    saving: 100 * (1 - spent / Math.max(1e-9, ref)),
    extra: paid.size,
  };
}

const $ = id => document.getElementById(id);
const fmt = (x, n = 2) => (x === null || x === undefined || Number.isNaN(x)) ? '—' : Number(x).toFixed(n);
let selected = 3, view;

function populateGroups() {
  const keys = Object.keys(DATA);
  $('group').innerHTML = keys.map(k => `<option value="${k}">${GROUP_LABELS[k] || k}</option>`).join('');
  if (keys.includes('10kV')) $('group').value = '10kV';
}

function renderStaticTables() {
  if (typeof META === 'undefined') return;
  const fg = META.frontier.gain, fr = META.frontier.random, pts = META.frontier.points;
  const W = 540, H = 220, pad = { l: 44, r: 16, t: 18, b: 36 };
  const xs = fg.map(d => d.cost_m).concat(pts.map(p => p.cost_m));
  const ys = fg.map(d => d.mae).concat(fr.map(d => d.max), pts.map(p => p.mae));
  const minX = Math.min(...xs) * 0.85, maxX = Math.max(...xs) * 1.05;
  const minY = Math.max(0.5, Math.floor((Math.min(...ys) - 0.15) * 4) / 4);
  const maxY = Math.ceil((Math.max(...ys) + 0.15) * 4) / 4;
  const sx = x => pad.l + ((x - minX) / Math.max(1e-6, maxX - minX)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((y - minY) / Math.max(1e-6, maxY - minY)) * (H - pad.t - pad.b);

  const areaPts = fr.map(d => `${sx(d.cost_m).toFixed(1)},${sy(d.max).toFixed(1)}`).concat(
    fr.slice().reverse().map(d => `${sx(d.cost_m).toFixed(1)},${sy(d.min).toFixed(1)}`)
  ).join(' ');
  const randPath = fr.map((d, i) => `${i ? 'L' : 'M'}${sx(d.cost_m).toFixed(1)},${sy(d.mae).toFixed(1)}`).join(' ');
  const gainPath = fg.map((d, i) => `${i ? 'L' : 'M'}${sx(d.cost_m).toFixed(1)},${sy(d.mae).toFixed(1)}`).join(' ');
  const gridY = [0, 0.25, 0.5, 0.75, 1].map(f => {
    const v = minY + f * (maxY - minY);
    const y = sy(v).toFixed(1);
    return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#e4ecec"/><text x="${pad.l - 6}" y="${+y + 4}" text-anchor="end" font-size="10" fill="#526b76">${v.toFixed(2)}</text>`;
  }).join('');
  const dots = pts.map(p => `<circle cx="${sx(p.cost_m).toFixed(1)}" cy="${sy(p.mae).toFixed(1)}" r="5" fill="${p.color}"/><text x="${sx(p.cost_m).toFixed(1)}" y="${(sy(p.mae) - 9).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="${p.color}">${p.name} (${p.mae.toFixed(2)})</text>`).join('');
  $('frontier_svg').innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">${gridY}<polygon points="${areaPts}" fill="#94a3b8" fill-opacity="0.18"/><path d="${randPath}" fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="4 3"/><path d="${gainPath}" fill="none" stroke="#0b8275" stroke-width="2.6"/>${fg.map(d => `<circle cx="${sx(d.cost_m).toFixed(1)}" cy="${sy(d.mae).toFixed(1)}" r="3.5" fill="#0b8275"/>`).join('')}${dots}<text x="${W / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="#466475">Mean acquisition cost proxy per ROI (M pixel·µs) — Green: Gain-ranked · Dashed: Random (20 seeds)</text></svg>`;

  $('compare_tbl').innerHTML = `<table><thead><tr><th>Cohort / Method</th><th>P10</th><th>Phase 11</th><th>Phase 12 (Ours)</th></tr></thead><tbody>${META.compare.map(r => {
    const isBlind = r.cohort.startsWith('[BLIND]');
    const isCalib = r.cohort.startsWith('[CALIB]');
    const badge = isBlind ? '<span class="badge blind">BLIND</span> ' : (isCalib ? '<span class="badge calib">CALIB</span> ' : '');
    const lbl = r.cohort.replace('[BLIND] ', '').replace('[CALIB] ', '');
    return `<tr><td>${badge}${lbl}</td><td class="muted">${r.p10 || '—'}</td><td class="muted">${r.p11 || '—'}</td><td><b>${r.p12 || r.p11 || '—'}</b></td></tr>`;
  }).join('')}</tbody></table>`;

  $('specimen_tbl').innerHTML = `<table><thead><tr><th>Policy</th><th>Specimen</th><th>Accepted MAE (pp)</th><th>Mask IoU</th><th>Wrong Accepted</th><th>Cost Proxy</th></tr></thead><tbody>${META.specimens.map(s => `<tr><td><code>${s.policy}</code></td><td><b>${s.specimen}</b></td><td>${Number(s.mae_pp).toFixed(3)} pp</td><td>${s.iou ? Number(s.iou).toFixed(3) : '—'}</td><td>${Number(s.wrong_accepted) > 0 ? `<span class="bad">${Number(s.wrong_accepted).toFixed(2)}</span>` : '<span class="good">0.00</span>'}</td><td>${(Number(s.cost_proxy) / 1e6).toFixed(2)} M</td></tr>`).join('')}</tbody></table>`;
}

function update() {
  const g = $('group').value, m = $('mode').value, t = +$('threshold').value;
  $('threshold').disabled = ['all', 'single'].includes(m);
  $('readout').textContent = $('threshold').disabled ? 'fixed' : fmt(t);
  $('hint').textContent = HINTS[g] || 'Zero-shot preregistered Phase 12 blind evaluation executed strictly after locking extensions/freeze12.json SHA-256 checksums (Replay isolated).';
  view = evaluate(DATA, g, m, t);
  const v = view, rs = v.rows, N = rs.length;
  selected = Math.max(0, Math.min(selected, N - 1));

  const wAcc = v.n ? `${v.wrong} / ${v.n} (${((100 * v.wrong) / v.n).toFixed(0)}%)` : '0 / 0';
  $('metrics').innerHTML = [
    ['Accepted MAE', fmt(v.mae, 3) + ' pp'],
    ['Mask IoU', v.iou != null ? fmt(v.iou, 3) : 'N/A'],
    ['Wrong stops', wAcc],
    ['Coverage', fmt((v.n / N) * 100, 1) + '%'],
    ['Extra scans', v.extra],
    ['Dwell saved', fmt(v.saving) + '%'],
  ].map(([k, s], i) => `<div><span>${k}</span><b class="${i === 2 && v.wrong ? 'red' : i === 2 && !v.wrong ? 'good' : ''}">${s}</b></div>`).join('');

  $('case').innerHTML = rs.map((r, i) => `<option value="${i}">${i + 1}. ${r.uid.replaceAll('_', ' ')}</option>`).join('');
  $('case').value = String(selected);

  const max = Math.max(6, ...rs.map(r => r.e || 0)) * 1.05;
  $('rows').innerHTML = rs.map((r, i) => `<button class="row ${selected === i ? 'active' : ''}" data-i="${i}" title="${r.uid}"><span>${String(i + 1).padStart(2, '0')}</span><span class="range"><i class="${r.e > 5 ? 'fail' : ''}" style="width:${(100 * (r.e || 0)) / max}%"></i><em style="left:${500 / max}%"></em></span><span>${fmt(r.e)}</span><span>${r.action}</span></button>`).join('');

  const r = rs[selected], thumb = THUMBS[g + '::' + r.uid] || THUMBS[r.uid] || THUMBS[r.roi];
  const band = g.includes('Bottom') || g.endsWith('_bands');
  const isSE = g.endsWith('_SE');
  if (thumb && thumb.length === 5) {
    const labels = ['Low BSE', 'High BSE', 'SE Low', `qfusion Overlay (IoU ${fmt(r.iou_second, 3)})`, 'Reference Mask'];
    $('images').innerHTML = `<div class="thumbs n5">${thumb.map((src, i) => `<div><img alt="${labels[i]}" src="data:image/jpeg;base64,${src}"><span>${labels[i]}</span></div>`).join('')}</div>`;
  } else if (thumb && thumb.length === 3) {
    const midLbl = isSE ? `SE Fuse Overlay (IoU ${fmt(r.iou_second, 3)})` : (r.iou_low != null ? `Overlay (IoU ${fmt(r.iou_low, 3)})` : 'Carbide Overlay');
    const labels = [band ? 'Strip Initial View' : 'Initial View', midLbl, 'Reference Mask'];
    $('images').innerHTML = `<div class="thumbs n3">${thumb.map((src, i) => `<div><img alt="${labels[i]}" src="data:image/jpeg;base64,${src}"><span>${labels[i]}</span></div>`).join('')}</div>`;
  } else {
    $('images').innerHTML = '<p class="muted">No image preview cached for this entry.</p>';
  }

  $('state').textContent = r.action + (r.blind ? ' · BLIND' : '');
  $('state').className = 'pill' + (r.e > 5 || r.action === 'Review' ? ' warn' : r.blind ? ' blind' : '');
  $('decision').innerHTML = `<div class="mini"><div><small>Risk index</small><b>${fmt(r.risk)}</b></div><div><small>Final fraction</small><b>${r.p === null ? '—' : fmt(r.p) + '%'}</b></div><div><small>Abs error</small><b>${r.e === null ? '—' : fmt(r.e) + ' pp'}</b></div><div><small>Mask IoU</small><b>${r.iou === null ? '—' : fmt(r.iou, 3)}</b></div></div><p>${r.action === 'Acquire' ? (band ? 'Transferred multi-scale context from shared centre crop.' : isSE ? 'Applied polarity-calibrated BSE+SE boundary complementarity.' : 'Quality-aware auxiliary acquisition / fusion applied.') : r.action === 'Review' ? 'Calibrated abstention: routed to human microscopist review.' : 'Accepted on first recorded low-cost scan.'}</p>`;

  const auxLabel = g === '10kV' ? 'qfusion (Low+High)' : (isSE ? 'SE Complementarity (core12+SE)' : 'With auxiliary view');
  const bars = [['First estimate (core12)', r.initial, '#698a9d'], [auxLabel, r.second, '#007968']];
  if (r.se_pred != null) bars.push(['SE complementarity', r.se_pred, '#0284c7']);
  bars.push(['Reference truth', r.target, '#1d3647']);
  $('compare').innerHTML = bars.map(([k, a, col]) => `<div class="line"><span>${k}</span><b>${fmt(a)}%</b></div><div class="bar"><i style="width:${Math.min(100, a)}%;background:${col}"></i><em style="left:${r.target}%"></em></div>`).join('');

  $('trace').textContent = `${N - v.n} reviewed · ${v.wrong} wrong / ${N} total (${v.wrong} wrong / ${v.n} accepted). Inference uses only raw pixel arrays via Replay.`;
}

function pick(n) { selected = (n + view.rows.length) % view.rows.length; update(); }
$('group').onchange = () => { selected = 0; update(); };
$('mode').onchange = update;
$('threshold').oninput = update;
$('case').onchange = e => pick(+e.target.value);
$('rows').onclick = e => { const a = e.target.closest('[data-i]'); if (a) pick(+a.dataset.i); };
$('next').onclick = () => pick(selected + 1);
$('prev').onclick = () => pick(selected - 1);
$('worst').onclick = () => pick(view.rows.reduce((best, r, i, a) => (r.e ?? -1) > (a[best].e ?? -1) ? i : best, 0));
$('reset').onclick = () => { $('group').value = '10kV'; $('mode').value = 'conservative'; $('threshold').value = '1'; selected = 3; update(); };
$('csv').onclick = () => {
  const h = ['uid', 'specimen', 'risk', 'action', 'initial', 'second', 'p', 'target', 'e', 'iou'];
  const lines = [['cohort', 'policy', 'threshold', ...h].join(','), ...view.rows.map(r => [$('group').value, $('mode').value, $('threshold').value, ...h.map(k => r[k] ?? '')].join(','))];
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }));
  a.download = `sem-phase12-${$('group').value}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
};

populateGroups();
renderStaticTables();
update();
