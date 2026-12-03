'use strict';
/* Previsione del prezzo al m² (pipeline/build_previsioni.py): gradient boosting con regressione
   quantile e bande conformal (CQR), abitazioni civili in stato normale, fino a 5 anni.
   Il commento sul perché (se presente) è generato da DeepSeek in pipeline/build_commenti.py.
   Usa i globali di app.js (S, D, el, sv, pal, niceTicks, nf0, nf1, signed). */

let PV = null;
const FC_COL = { light: { hist: '#525252', fc: '#1757ac' }, dark: { hist: '#a3a3a3', fc: '#6aa6f0' } };
const fcCol = () => FC_COL[isDark() ? 'dark' : 'light'];

async function loadPrevisioni() {
  try { const r = await fetch('data/previsioni.json'); if (r.ok) PV = await r.json(); } catch (e) { PV = null; }
  if (!PV) return;
  try { const r = await fetch('data/commenti.json', { cache: 'no-cache' }); if (r.ok) PV.commenti = await r.json(); } catch (e) { /* commenti non generati */ }
}
const pvZone = (k) => (PV && PV.zone[k]) || null;
const pvComune = (cat) => (PV && PV.comuni[cat]) || null;
const lastObs = (s) => { for (let i = s.s.length - 1; i >= 0; i--) if (s.s[i] != null) return s.s[i]; return null; };
const pvSemLabel = (s) => `${s.slice(5) === 'S1' ? '1° sem' : '2° sem'} ${s.slice(0, 4)}`;

/* variazione % prevista a S.hor anni per una zona OMI (per la mappa e la classifica) */
function predChange(k) {
  const z = pvZone(k); if (!z) return null;
  const last = lastObs(z), f = z.f[S.hor * 2 - 1];
  return last && f ? (f[0] / last - 1) * 100 : null;
}

function setHor(a) {
  S.hor = a;
  document.querySelectorAll('#f-hor button').forEach((b) => b.setAttribute('aria-selected', String(+b.dataset.a === a)));
  refresh();
}
function horizonButtons(onPick) {
  return [1, 2, 3, 4, 5].map((a) => el('button', { type: 'button', role: 'tab', 'data-a': String(a),
    'aria-selected': String(S.hor === a), text: String(a), onclick: () => onPick(a) }));
}

/* sezione completa: titolo, riquadri, grafico, orizzonte, commento, nota sull'affidabilità */
function forecastSection(series, sub, commentKey) {
  const box = el('section', { class: 'fc' });
  if (!PV) return null;
  if (!series) {
    box.append(el('div', { class: 'fc-title', text: 'Prezzo al m², previsione' }),
      el('p', { class: 'empty', text: 'Nessuna previsione: la zona non ha una quotazione di abitazioni civili nell’ultimo semestre.' }));
    return box;
  }
  const h = S.hor * 2, last = lastObs(series), f = series.f[h - 1];
  const ch = (f[0] / last - 1) * 100;
  box.append(el('div', { class: 'fc-head' },
    el('span', { class: 'fc-title', text: `Prezzo al m², previsione a ${S.hor} ${S.hor === 1 ? 'anno' : 'anni'}` }),
    el('span', { class: 'fc-meta', text: '€/m²' })));
  if (sub) box.append(el('div', { class: 'muted', text: sub }));

  const stat = (label, value, note, cls) => el('div', { class: 'stat' },
    el('span', { class: 'stat-label', text: label }),
    el('span', { class: 'stat-value' }, document.createTextNode(nf0.format(value)), el('small', { text: '€/m²' })),
    el('span', { class: `stat-note ${cls || ''}`, text: note }));
  box.append(el('div', { class: 'stats' },
    stat(`Oggi, ${pvSemLabel(PV.semestri[PV.semestri.length - 1])}`, last, 'quotazione OMI'),
    stat(`Previsto, ${pvSemLabel(PV.futuri[h - 1])}`, f[0], `${signed(ch)} % · 80%: ${nf0.format(f[1])}–${nf0.format(f[2])}`,
      Math.abs(ch) < 1 ? '' : ch > 0 ? 'up' : 'down')));

  const C = fcCol();
  box.append(el('div', { class: 'chart-legend' },
    el('span', {}, el('i', { style: `background:${C.hist}` }), document.createTextNode('Quotazione OMI')),
    el('span', {}, el('i', { style: `background:${C.fc}` }), document.createTextNode('Previsione')),
    el('span', {}, el('i', { style: `background:${C.fc};opacity:.35;height:8px` }), document.createTextNode('Bande 80% e 95%'))));
  box.append(forecastChart(series, h));

  const hor = el('div', { class: 'horizon' }, el('span', { class: 'muted', text: 'Orizzonte, anni' }),
    el('div', { class: 'seg', role: 'tablist', 'aria-label': 'Orizzonte in anni' }, ...horizonButtons(setHor)));
  box.append(hor);

  const why = commentKey && PV.commenti && PV.commenti.voci[commentKey];
  if (why) box.append(el('div', { class: 'why' },
    el('span', { class: 'why-label', text: 'Perché sale o scende' }),
    el('span', { text: why.t }),
    el('span', { class: 'why-label', text: `Testo generato da ${PV.commenti.modello.split('/').pop()} sui soli dati di questa scheda; il commento si riferisce all’andamento a 1, 3 e 5 anni` })));

  const bt = PV.backtest.risultati, r = bt.find((x) => x.h === Math.min(h, bt.length));
  box.append(el('p', { class: 'muted', text: h <= bt.length
    ? `Verificato sui dati ${PV.backtest.origine.slice(0, 4)}–2026: a ${S.hor} ${S.hor === 1 ? 'anno' : 'anni'} errore medio ${nf1.format(r.mape)}%, la banda 80% contiene il ${nf0.format(r.copertura80)}% dei prezzi reali.`
    : `Oltre i 3 anni l’affidabilità non è verificata: la storia disponibile (dal 2017) non basta a misurarla. A 3 anni l’errore medio era ${nf1.format(r.mape)}%.` }),
  el('p', { class: 'muted', text: `Modello: ${PV.modello}; ${PV.tipologia}, media tra minimo e massimo OMI.` }));
  return box;
}

function forecastChart(series, h) {
  const P = pal(), C = fcCol();
  const n = series.s.length, N = n + h;
  const last = lastObs(series);
  const fut = series.f.slice(0, h).map((f, j) => ({ i: n + j, p: f[0], lo80: f[1], hi80: f[2], lo95: f[3], hi95: f[4] }));
  const anchor = { i: n - 1, p: last, lo80: last, hi80: last, lo95: last, hi95: last };
  const hist = series.s.map((v, i) => ({ i, v })).filter((p) => p.v != null);
  const all = [...hist.map((p) => p.v), ...fut.flatMap((p) => [p.lo95, p.hi95])];
  const ticks = niceTicks(Math.min(...all), Math.max(...all));
  const y0 = ticks[0], y1 = ticks[ticks.length - 1];
  const W = 400, H = 200, m = { l: 44, r: 10, t: 10, b: 24 }, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const x = (i) => m.l + (i / (N - 1)) * iw;
  const y = (v) => m.t + ih - ((v - y0) / (y1 - y0 || 1)) * ih;
  const label = (i) => (i < n ? PV.semestri[i] : PV.futuri[i - n]);

  const wrap = el('div', { class: 'chart', tabindex: '0', role: 'img',
    'aria-label': `Prezzo al m² storico e previsto: oggi ${nf0.format(last)}, tra ${S.hor} anni ${nf0.format(fut[h - 1].p)} (80%: ${nf0.format(fut[h - 1].lo80)}–${nf0.format(fut[h - 1].hi80)})` });
  const svg = sv('svg', { viewBox: `0 0 ${W} ${H}` });
  for (const t of ticks) {
    svg.append(sv('line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: P.grid, 'stroke-width': 1 }));
    const tx = sv('text', { x: m.l - 6, y: y(t) + 3.5, 'text-anchor': 'end' }); tx.textContent = nf0.format(t); svg.append(tx);
  }
  for (let i = 0; i < N; i++) {
    const s = label(i);
    if (s.endsWith('S1') && +s.slice(0, 4) % 2 === 1) { const tx = sv('text', { x: x(i), y: H - 6, 'text-anchor': 'middle' }); tx.textContent = s.slice(0, 4); svg.append(tx); }
  }
  svg.append(sv('line', { x1: x(n - 1), x2: x(n - 1), y1: m.t, y2: m.t + ih, stroke: P.axis, 'stroke-width': 1, 'stroke-dasharray': '2 3' }));

  const pts = [anchor, ...fut];
  const band = (lo, hi, op) => svg.append(sv('polygon', { fill: C.fc, 'fill-opacity': op,
    points: [...pts.map((p) => `${x(p.i)},${y(p[hi])}`), ...pts.slice().reverse().map((p) => `${x(p.i)},${y(p[lo])}`)].join(' ') }));
  band('lo95', 'hi95', 0.1); band('lo80', 'hi80', 0.18);
  // storico: una linea per ogni tratto continuo
  let run = [];
  const flush = () => { if (run.length > 1) svg.append(sv('polyline', { points: run.map((p) => `${x(p.i)},${y(p.v)}`).join(' '), fill: 'none', stroke: C.hist, 'stroke-width': 2, 'stroke-linejoin': 'round' })); run = []; };
  hist.forEach((p, j) => { if (j && p.i !== hist[j - 1].i + 1) flush(); run.push(p); }); flush();
  svg.append(sv('polyline', { points: pts.map((p) => `${x(p.i)},${y(p.p)}`).join(' '), fill: 'none', stroke: C.fc, 'stroke-width': 2, 'stroke-dasharray': '5 4', 'stroke-linejoin': 'round' }));
  svg.append(sv('circle', { cx: x(fut[h - 1].i), cy: y(fut[h - 1].p), r: 4, fill: P.surface, stroke: C.fc, 'stroke-width': 2 }));

  // crosshair + tooltip
  const data = [...hist.map((p) => ({ i: p.i, v: p.v })), ...fut.map((p) => ({ i: p.i, v: p.p, f: p }))];
  const cross = sv('line', { y1: m.t, y2: m.t + ih, stroke: P.axis, 'stroke-width': 1, visibility: 'hidden' });
  const dot = sv('circle', { r: 5, fill: 'none', stroke: P.ink, 'stroke-width': 1.5, visibility: 'hidden' });
  const hit = sv('rect', { x: m.l - 10, y: 0, width: iw + 20, height: H, fill: 'transparent' });
  svg.append(cross, dot, hit);
  const tip = el('div', { class: 'chart-tip', hidden: '' });
  wrap.append(svg, tip);
  let cur = hist.length - 1;
  const show = (j) => {
    cur = Math.max(0, Math.min(data.length - 1, j));
    const p = data[cur], px = x(p.i), py = y(p.v);
    cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.setAttribute('visibility', 'visible');
    dot.setAttribute('cx', px); dot.setAttribute('cy', py); dot.setAttribute('visibility', 'visible');
    tip.replaceChildren(el('strong', { text: `${nf0.format(p.v)} €/m²` }),
      el('div', { class: 'muted', text: p.f ? `previsione · 80%: ${nf0.format(p.f.lo80)}–${nf0.format(p.f.hi80)} · 95%: ${nf0.format(p.f.lo95)}–${nf0.format(p.f.hi95)}` : 'quotazione OMI' }),
      el('div', { text: pvSemLabel(label(p.i)) }));
    tip.hidden = false;
    const r = svg.getBoundingClientRect(), sx = r.width / W;
    tip.style.left = `${Math.min(Math.max(px * sx, 110), r.width - 110)}px`;
    tip.style.top = `${py * (r.height / H) - 10}px`;
  };
  const hide = () => { cross.setAttribute('visibility', 'hidden'); dot.setAttribute('visibility', 'hidden'); tip.hidden = true; };
  hit.addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect(), vx = ((e.clientX - r.left) / r.width) * W;
    let best = 0, bd = Infinity;
    data.forEach((p, j) => { const d = Math.abs(x(p.i) - vx); if (d < bd) { bd = d; best = j; } });
    show(best);
  });
  hit.addEventListener('pointerleave', hide);
  wrap.addEventListener('focus', () => show(cur));
  wrap.addEventListener('blur', hide);
  wrap.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') { show(cur - 1); e.preventDefault(); }
    if (e.key === 'ArrowRight') { show(cur + 1); e.preventDefault(); }
  });
  return wrap;
}
