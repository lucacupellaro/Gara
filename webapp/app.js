'use strict';

/* Palette: validated with the dataviz validator (ordinal ramps, light & dark). */
const PAL = {
  light: {
    seq: ['#84b9f3', '#519ced', '#2370cd', '#1757ac', '#0e3d7e'],
    div: ['#b3292b', '#ec4647', '#f2a09f', '#efefef', '#84b9f3', '#2370cd', '#0e3d7e'],
    nodata: '#d4d4d4', line: '#1757ac', surface: '#ffffff', ink: '#171717', ink2: '#525252',
    grid: '#ededed', axis: '#c8c8c8',
  },
  dark: {
    seq: ['#1757ac', '#2370cd', '#519ced', '#84b9f3', '#cce3fd'],
    div: ['#f6b3b3', '#eb6263', '#9a2c2d', '#383838', '#1757ac', '#338ced', '#9dc8f7'],
    nodata: '#3d3d3d', line: '#6aa6f0', surface: '#171718', ink: '#ededed', ink2: '#a3a3a3',
    grid: '#2c2c2e', axis: '#4a4a4c',
  },
};
const DIV_BREAKS = [-10, -5, -1, 1, 5, 10];
const USE_ORDER = ['R', 'C', 'T', 'P'];

const nf0 = new Intl.NumberFormat('it-IT', { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat('it-IT', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const nf2 = new Intl.NumberFormat('it-IT', { minimumFractionDigits: 1, maximumFractionDigits: 2 });
const signed = (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + nf1.format(Math.abs(v));

const METRICS = {
  sale:   { label: 'Vendita',            unit: '€/m²',      fmt: (v) => `${nf0.format(v)} €/m²`,        short: (v) => nf0.format(v) },
  rent:   { label: 'Affitto',            unit: '€/m²/mese', fmt: (v) => `${nf2.format(v)} €/m²/mese`,   short: (v) => nf2.format(v) },
  yield:  { label: 'Rendimento lordo',   unit: '% annuo',   fmt: (v) => `${nf1.format(v)} %`,           short: (v) => nf1.format(v) },
  change: { label: 'Variazione vendita', unit: '%',         fmt: (v) => `${signed(v)} %`,               short: (v) => signed(v) },
  pred:   { label: 'Previsione vendita', get unit() { return `% a ${S.hor} ${S.hor === 1 ? 'anno' : 'anni'}`; }, fmt: (v) => `${signed(v)} %`, short: (v) => signed(v) },
};

const S = { mode: 'zone', hor: 3, uso: 'R', tip: null, metric: 'sale', sem: 0, base: 0, prov: '', sel: null, theme: 'light', fit: false,
            vals: new Map(), rank: [], cls: null,
            clHi: null, ind: 'zona_sismica_max', selCom: null, cvals: new Map(), crank: [], ccls: null };
let D = null, GEO = null, map = null, tiles = null, layer = null;
// un solo canvas per i poligoni colorati (zone OMI e Comuni, mai visibili insieme): in Leaflet solo il canvas
// piu' in alto riceve i clic, quindi con due canvas separati il secondo bloccava i clic sul primo
let fillRenderer = null;

/* Canvas sopra la mappa (es. i punti dei servizi) che lascia passare clic e hover a `below()` dove non c'e' un suo elemento. */
function passThroughCanvas(top, below) {
  const hitAt = (r, e) => {
    const p = r._map.mouseEventToLayerPoint(e);
    for (let o = r._drawFirst; o; o = o.next) if (o.layer.options.interactive && o.layer._containsPoint(p)) return true;
    return false;
  };
  const onMove = top._onMouseMove, onClick = top._onClick, onOut = top._handleMouseOut;
  top._onMouseMove = function (e) {
    onMove.call(this, e);
    const b = below();
    if (!b || !b._map) return;
    if (this._hoveredLayer) { b._handleMouseOut(e); return; }
    b._onMouseMove(e);
    this._container.classList.toggle('leaflet-interactive', !!b._hoveredLayer);
  };
  top._onClick = function (e) {
    const b = below();
    if (hitAt(this, e) || !b || !b._map) onClick.call(this, e); else b._onClick(e);
  };
  top._handleMouseOut = function (e) {
    onOut.call(this, e);
    const b = below(); if (b && b._map) b._handleMouseOut(e);
  };
  return top;
}
const byKey = new Map();      // zoneKey -> Map(sem*4096+tip -> row)
const featByKey = new Map();  // zoneKey -> Leaflet layer
const $ = (s) => document.querySelector(s);
const mq = window.matchMedia('(prefers-color-scheme: dark)');

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of kids) if (c != null) e.append(c);
  return e;
}
const isDark = () => S.theme === 'dark' || (S.theme === 'auto' && mq.matches);
const pal = () => (isDark() ? PAL.dark : PAL.light);
const semLabel = (i) => { const s = D.sems[i]; return `${s.slice(0, 4)} S${s[4]}`; };
const zoneName = (k) => { const z = D.zones[k] || {}; return `${z.m} (${z.p}) · zona ${z.z}`; };

/* ------------------------------------------------------------------ data access */
function buildIndex() {
  for (const [k, rows] of Object.entries(D.rows)) {
    const m = new Map();
    for (const r of rows) {
      const id = r[0] * 4096 + r[1];
      const cur = m.get(id);
      if (!cur || (r[3] && !cur[3])) m.set(id, r);   // prefer the prevalent state (MAIUSCOLO in OMI)
    }
    byKey.set(k, m);
  }
}
const rowOf = (k, sem, tip) => { const m = byKey.get(k); return m ? m.get(sem * 4096 + tip) : undefined; };
const mid = (a, b) => (a != null && b != null ? (a + b) / 2 : null);

function metricValue(k, sem, tip, metric = S.metric) {
  const r = rowOf(k, sem, tip);
  if (metric === 'pred') return predChange(k);
  if (metric === 'change') {
    const r0 = rowOf(k, S.base, tip);
    const a = r ? mid(r[4], r[5]) : null, b = r0 ? mid(r0[4], r0[5]) : null;
    return a != null && b ? (a / b - 1) * 100 : null;
  }
  if (!r) return null;
  const sale = mid(r[4], r[5]), rent = mid(r[7], r[8]);
  if (metric === 'sale') return sale;
  if (metric === 'rent') return rent;
  if (metric === 'yield') return sale && rent != null ? (rent * 12 / sale) * 100 : null;
  return null;
}
const inFilter = (k) => !S.prov || (D.zones[k] && D.zones[k].p === S.prov);

/* ------------------------------------------------------------------ classes & colours */
function computeClasses(values) {
  if (S.metric === 'change' || S.metric === 'pred') return { type: 'div', breaks: DIV_BREAKS };
  const v = values.slice().sort((a, b) => a - b);
  if (!v.length) return { type: 'seq', breaks: [] };
  const q = (p) => v[Math.min(v.length - 1, Math.floor(p * v.length))];
  const breaks = [...new Set([q(0.2), q(0.4), q(0.6), q(0.8)])].filter((b) => b < v[v.length - 1]);
  return { type: 'seq', breaks, min: v[0], max: v[v.length - 1] };
}
function classIndex(v, cls) { let i = 0; while (i < cls.breaks.length && v > cls.breaks[i]) i++; return i; }
function classColors(cls) {
  const P = pal();
  if (cls.type === 'div') return P.div;
  const n = cls.breaks.length + 1;
  if (n === 1) return [P.seq[2]];
  return Array.from({ length: n }, (_, i) => P.seq[Math.round((i * (P.seq.length - 1)) / (n - 1))]);
}
const colorFor = (v) => classColors(S.cls)[classIndex(v, S.cls)];

/* ------------------------------------------------------------------ map */
function styleFor(feature) {
  const k = feature.properties.k, P = pal();
  if (S.mode === 'cluster_zone') return clusterStyle(k, k === S.sel);
  if (!S.cls) return { stroke: false, fill: false };
  if (!inFilter(k)) return { stroke: true, color: P.axis, weight: 0.4, opacity: 0.6, fill: false };
  const v = S.vals.get(k);
  const sel = k === S.sel;
  const base = { stroke: true, color: sel ? P.ink : P.surface, weight: sel ? 2.5 : 0.6, opacity: 0.95, fill: true, dashArray: null };
  if (v == null) return { ...base, color: sel ? P.ink : P.ink2, weight: sel ? 2.5 : 0.7, dashArray: '3 3', fillColor: P.ink, fillOpacity: 0.06 };
  return { ...base, fillColor: colorFor(v), fillOpacity: 0.85 };
}

function tooltipContent(k) {
  const z = D.zones[k] || {};
  if (S.mode === 'cluster_zone') return clusterTooltip(k, `${z.m} (${z.p}) · zona ${z.z}`);
  const v = S.vals.get(k);
  const tipName = D.tips[S.tip] ? D.tips[S.tip][1] : '';
  return el('div', {},
    el('strong', { text: v == null ? 'nessun dato' : METRICS[S.metric].fmt(v) }),
    el('div', { text: S.metric === 'pred' ? `Previsione a ${S.hor} ${S.hor === 1 ? 'anno' : 'anni'} · abitazioni civili` : `${METRICS[S.metric].label} · ${tipName}`, class: 'muted' }),
    el('div', { text: `${z.m} (${z.p}) · zona ${z.z}` }),
    z.n ? el('div', { class: 'muted', text: z.n.length > 90 ? `${z.n.slice(0, 88)}…` : z.n }) : null,
  );
}

const tileUrl = () => `https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_${isDark() ? 'Dark' : 'Light'}_Gray_Base/MapServer/tile/{z}/{y}/{x}`;
function initMap() {
  map = L.map('map', { preferCanvas: true, zoomSnap: 0.5 }).setView([41.9, 12.75], 8);
  tiles = L.tileLayer(tileUrl(), {
    maxZoom: 16,
    attribution: 'Base &copy; Esri, HERE, Garmin, &copy; OpenStreetMap · Dati: Agenzia delle Entrate – OMI',
  }).addTo(map);
  map.on('moveend', () => { if (S.fit) refresh(); });
  fillRenderer = L.canvas({ padding: 0.5, tolerance: 2 });
  layer = L.geoJSON(GEO, {
    renderer: fillRenderer,
    style: styleFor,
    onEachFeature: (f, lyr) => {
      const k = f.properties.k;
      featByKey.set(k, lyr);
      lyr.bindTooltip(() => tooltipContent(k), { sticky: true, direction: 'top', offset: [0, -10], className: 'zt', opacity: 1 });
      lyr.on('mouseover', () => { if (inFilter(k) && k !== S.sel) lyr.setStyle({ color: pal().ink, weight: 1.6 }); });
      lyr.on('mouseout', () => { lyr.setStyle(styleFor(f)); });
      lyr.on('click', () => selectZone(k, false));
    },
  }).addTo(map);
  if (layer.getBounds().isValid()) map.fitBounds(layer.getBounds(), { padding: [10, 10] });

  if (T) { initComuni(); initLayersPanel(); }
}

function applyMode() {
  const m = S.mode;
  document.querySelectorAll('.for-zone').forEach((e) => { e.hidden = m !== 'zone'; });
  document.querySelectorAll('.for-comune').forEach((e) => { e.hidden = m !== 'comune'; });
  $('#base-wrap').hidden = !(m === 'zone' && S.metric === 'change');
  $('#hor-wrap').hidden = !(m === 'zone' && S.metric === 'pred');
  document.querySelector('.sem').hidden = m !== 'zone' || S.metric === 'pred';
  document.querySelectorAll('.for-colored').forEach((e) => { e.hidden = m === 'none' || m.startsWith('cluster'); });
  if (m === 'zone' || m === 'cluster_zone') layer.addTo(map); else map.removeLayer(layer);
  if (comLayer) { if (m === 'comune' || m === 'cluster_comuni') comLayer.addTo(map); else map.removeLayer(comLayer); }
}

function renderLegend() {
  const box = $('#legend'); if (!box) return;
  box.replaceChildren();
  box.hidden = S.mode === 'none';
  if (S.mode === 'none') return;
  if (S.mode === 'comune') { renderLegendComuni(box); return; }
  if (isCluster()) { renderLegendCluster(box); return; }
  const m = METRICS[S.metric], cls = S.cls, cols = classColors(cls), P = pal();
  const tipName = D.tips[S.tip] ? D.tips[S.tip][1] : '';
  box.append(el('div', { class: 't', text: `${m.label} (${m.unit})` }), el('div', { class: 'muted', text: S.metric === 'pred' ? 'abitazioni civili, stato normale' : tipName }));
  const row = (color, label, nodata = false) => {
    const r = el('div', { class: 'row' }); const sw = el('span', { class: nodata ? 'sw nodata' : 'sw' });
    if (!nodata) { sw.style.background = color; sw.style.boxShadow = `inset 0 0 0 1px ${P.grid}`; }
    r.append(sw, document.createTextNode(label)); return r;
  };
  if (cls.type === 'div') {
    const b = cls.breaks, lab = [`< ${signed(b[0])}`];
    for (let i = 0; i < b.length - 1; i++) lab.push(`${signed(b[i])} … ${signed(b[i + 1])}`);
    lab.push(`> ${signed(b[b.length - 1])}`);
    // highest first, like the sequential legend
    for (let i = cols.length - 1; i >= 0; i--) box.append(row(cols[i], lab[i]));
  } else if (cls.breaks.length || cls.max != null) {
    const b = cls.breaks, f = m.short, n = b.length + 1, labels = [];
    for (let i = 0; i < n; i++) {
      const lo = i === 0 ? cls.min : b[i - 1], hi = i === n - 1 ? cls.max : b[i];
      labels.push(`${f(lo)} – ${f(hi)}`);
    }
    for (let i = n - 1; i >= 0; i--) box.append(row(cols[i], labels[i]));
    box.append(el('div', { class: 'muted', text: S.fit ? 'quintili delle zone visibili' : 'quintili delle zone filtrate' }));
  }
  box.append(row(null, 'nessun dato / non quotato', true));
}

/* ------------------------------------------------------------------ refresh */
function refresh() {
  if (S.mode === 'zone') refreshZones();
  else if (S.mode === 'comune' && T) refreshComuni();
  else if (isCluster()) refreshCluster();
  renderLegend(); renderKpis(); renderDetail(); renderNote();
  if (!$('#pane-rank').hidden) renderRank();   // the ranking is rebuilt only when visible
}

function refreshZones() {
  const tip = S.tip;
  const vals = new Map(), ranked = [];
  for (const k of Object.keys(D.zones)) {
    if (!inFilter(k)) continue;
    const v = metricValue(k, S.sem, tip);
    vals.set(k, v);
    if (v != null && Number.isFinite(v)) ranked.push({ k, v });
  }
  ranked.sort((a, b) => b.v - a.v);
  S.vals = vals; S.rank = ranked;
  let classVals = ranked;
  if (S.fit && map) {
    const view = map.getBounds();
    classVals = ranked.filter((o) => { const l = featByKey.get(o.k); return l && view.intersects(l.getBounds()); });
  }
  S.cls = computeClasses(classVals.map((o) => o.v));
  layer.setStyle(styleFor);
  if (S.sel && featByKey.get(S.sel)) featByKey.get(S.sel).bringToFront();
}

function renderKpis() {
  const box = $('#kpis'); box.replaceChildren();
  if (S.mode === 'none') return;
  if (S.mode === 'comune') { renderKpisComuni(box); return; }
  if (isCluster()) { renderKpisCluster(box); return; }
  const m = METRICS[S.metric], v = S.rank.map((o) => o.v).sort((a, b) => a - b);
  const total = Object.keys(D.zones).filter(inFilter).length;
  const median = v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : null;
  const tile = (val, label) => el('div', { class: 'kpi' }, el('div', { class: 'v', text: val }), el('div', { class: 'l', text: label }));
  box.append(
    tile(`${nf0.format(v.length)}/${nf0.format(total)}`, 'zone con dato'),
    tile(median == null ? '—' : m.short(median), 'mediana'),
    tile(v.length ? m.short(v[0]) : '—', 'minimo'),
    tile(v.length ? m.short(v[v.length - 1]) : '—', 'massimo'),
  );
}

/* ------------------------------------------------------------------ ranking (table view) */
function renderRank() {
  const pane = $('#pane-rank'); pane.replaceChildren();
  if (S.mode === 'none') { pane.append(el('p', { class: 'empty', text: 'Scegli cosa colorare per avere una classifica.' })); return; }
  if (S.mode === 'comune') { renderRankComuni(pane); return; }
  if (isCluster()) { renderRankCluster(pane); return; }
  const m = METRICS[S.metric];
  pane.append(el('p', { class: 'muted', text: `${S.rank.length} zone ordinate per ${m.label.toLowerCase()} (${m.unit}), ${semLabel(S.sem)}. Clic su una riga per vederla sulla mappa.` }));
  const tb = el('tbody');
  S.rank.forEach((o, i) => {
    const z = D.zones[o.k];
    const tr = el('tr', { class: `clickable${o.k === S.sel ? ' active' : ''}`, tabindex: '0',
      onclick: () => selectZone(o.k, true),
      onkeydown: (e) => { if (e.key === 'Enter') selectZone(o.k, true); } },
    el('td', { class: 'num', text: String(i + 1) }),
    el('td', { text: `${z.m} (${z.p})` }),
    el('td', { text: z.z + (featByKey.has(o.k) ? '' : ' ·') , title: z.n || '' }),
    el('td', { class: 'num', text: m.short(o.v) }));
    tb.append(tr);
  });
  const table = el('table', {},
    el('thead', {}, el('tr', {}, el('th', { class: 'num', text: '#' }), el('th', { text: 'Comune' }),
      el('th', { text: 'Zona' }), el('th', { class: 'num', text: m.unit }))), tb);
  pane.append(el('div', { class: 'rank-wrap' }, table));
}

/* ------------------------------------------------------------------ zone detail */
function selectZone(k, fly) {
  S.sel = k;
  showTab('zone');
  layer.setStyle(styleFor);
  const lyr = featByKey.get(k);
  if (lyr) {
    lyr.bringToFront();
    if (fly) map.fitBounds(lyr.getBounds(), { maxZoom: 14, padding: [30, 30] });
  }
  renderDetail();
}

function renderDetail() {
  const pane = $('#pane-zone');
  if (S.mode === 'comune') { pane.replaceChildren(); renderComuneDetail(pane); return; }
  if (isCluster()) { pane.replaceChildren(); renderClusterDetail(pane); return; }
  if (S.mode === 'none') {
    pane.replaceChildren(el('p', { class: 'empty', text: 'Attiva i layer di rischio e i servizi dal pannello “Layer” sulla mappa. Per vedere dettagli e classifiche scegli cosa colorare in alto.' }));
    return;
  }
  renderZone();
}

function renderZone() {
  const pane = $('#pane-zone'); pane.replaceChildren();
  if (!S.sel) {
    pane.append(el('p', { class: 'empty', text: 'Clicca una zona sulla mappa (o una riga della classifica) per vedere il dettaglio delle quotazioni e lo storico.' }));
    return;
  }
  const k = S.sel, z = D.zones[k];
  pane.append(
    el('h2', { text: zoneName(k) }),
    el('div', { class: 'muted', text: `Fascia ${z.f} – ${D.fasce[z.f] || ''}${z.n ? ' · ' + z.n : ''}` }),
  );
  if (!featByKey.has(k)) pane.append(el('div', { class: 'muted', text: `Zona senza perimetro nel ${D.geomSem} (non più esistente o ridefinita).` }));

  const fc = forecastSection(pvZone(k), 'Abitazioni civili in stato normale, in questa zona OMI');
  if (fc) pane.append(fc);

  // history chart for the selected tipologia
  const cm = S.metric === 'change' || S.metric === 'pred' ? 'sale' : S.metric;
  const tipName = D.tips[S.tip] ? D.tips[S.tip][1] : '';
  pane.append(el('h3', { text: `${METRICS[cm].label} · ${tipName} — storico (${METRICS[cm].unit})` }));
  pane.append(buildChart(k, cm));

  // all values of the zone in the selected semester
  pane.append(el('h3', { text: `Tutte le quotazioni · ${semLabel(S.sem)}` }));
  const rows = (D.rows[k] || []).filter((r) => r[0] === S.sem);
  if (!rows.length) {
    pane.append(el('p', { class: 'empty', text: 'Nessuna quotazione in questo semestre.' }));
    const terr = zoneTerritorySection(k); if (terr) pane.append(terr);
    return;
  }
  rows.sort((a, b) => USE_ORDER.indexOf(D.tips[a[1]][0]) - USE_ORDER.indexOf(D.tips[b[1]][0])
    || D.tips[a[1]][1].localeCompare(D.tips[b[1]][1]) || b[3] - a[3]);
  const tb = el('tbody');
  let lastUse = null;
  const range = (a, b, f) => (a == null && b == null ? '—' : `${a == null ? '?' : f(a)} – ${b == null ? '?' : f(b)}`);
  for (const r of rows) {
    const [uso, tname] = D.tips[r[1]];
    if (uso !== lastUse) { tb.append(el('tr', { class: 'group' }, el('td', { colspan: '4', text: D.uses[uso] }))); lastUse = uso; }
    const active = r[1] === S.tip;
    tb.append(el('tr', { class: `clickable${active ? ' active' : ''}`, tabindex: '0', title: 'Mostra questa tipologia sulla mappa',
      onclick: () => setTip(uso, r[1]), onkeydown: (e) => { if (e.key === 'Enter') setTip(uso, r[1]); } },
      el('td', { text: tname }),
      el('td', { class: 'nowrap', text: D.stati[r[2]] + (r[3] ? ' ●' : ''), title: r[3] ? 'stato prevalente nella zona' : '' }),
      el('td', { class: 'num', text: range(r[4], r[5], nf0.format) + (r[6] ? ` ${r[6]}` : '') }),
      el('td', { class: 'num', text: range(r[7], r[8], nf2.format) + (r[9] ? ` ${r[9]}` : '') })));
  }
  pane.append(el('table', {}, el('thead', {}, el('tr', {},
    el('th', { text: 'Tipologia' }), el('th', { text: 'Stato' }),
    el('th', { class: 'num', text: 'Vendita €/m²' }), el('th', { class: 'num', text: 'Affitto €/m²/mese' }))), tb));
  pane.append(el('p', { class: 'muted', text: '● = stato conservativo prevalente nella zona (usato per la mappa). L/N = superficie lorda/netta. — = non quotato (la fonte riporta 0). Clic su una riga per mapparla.' }));
  const terr = zoneTerritorySection(k);
  if (terr) pane.append(terr);
}

/* ------------------------------------------------------------------ SVG line chart */
const SVGNS = 'http://www.w3.org/2000/svg';
function sv(tag, attrs = {}) { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; }
function niceTicks(lo, hi, count = 4) {
  if (lo === hi) { const d = Math.abs(lo) * 0.1 || 1; lo -= d; hi += d; }
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((s) => s * mag).find((s) => s >= raw) || raw;
  const t0 = Math.floor(lo / step) * step, ticks = [];
  for (let t = t0; t <= hi + step * 0.5; t += step) ticks.push(+t.toFixed(10));
  return ticks;
}

function buildChart(k, cm) {
  const P = pal(), n = D.sems.length;
  const pts = [];
  for (let i = 0; i < n; i++) {
    const r = rowOf(k, i, S.tip);
    if (!r) continue;
    if (cm === 'sale') pts.push({ i, lo: r[4], hi: r[5], v: mid(r[4], r[5]) });
    else if (cm === 'rent') pts.push({ i, lo: r[7], hi: r[8], v: mid(r[7], r[8]) });
    else { const v = metricValue(k, i, S.tip, 'yield'); pts.push({ i, lo: null, hi: null, v }); }
  }
  const data = pts.filter((p) => p.v != null);
  const wrap = el('div', { class: 'chart', tabindex: '0', role: 'img',
    'aria-label': `Storico ${METRICS[cm].label}: ` + data.map((p) => `${semLabel(p.i)} ${METRICS[cm].short(p.v)}`).join(', ') });
  if (!data.length) { wrap.append(el('p', { class: 'empty', text: 'Nessun dato per questa tipologia nella zona.' })); return wrap; }

  const W = 400, H = 200, m = { l: 46, r: 14, t: 12, b: 28 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const lo = Math.min(...data.map((p) => p.lo ?? p.v));
  const hi = Math.max(...data.map((p) => p.hi ?? p.v));
  const ticks = niceTicks(lo, hi);
  const y0 = ticks[0], y1 = ticks[ticks.length - 1];
  const x = (i) => m.l + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
  const y = (v) => m.t + ih - ((v - y0) / (y1 - y0 || 1)) * ih;
  const svg = sv('svg', { viewBox: `0 0 ${W} ${H}` });

  for (const t of ticks) {
    svg.append(sv('line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: P.grid, 'stroke-width': 1 }));
    const tx = sv('text', { x: m.l - 6, y: y(t) + 3.5, 'text-anchor': 'end' }); tx.textContent = METRICS[cm].short(t); svg.append(tx);
  }
  svg.append(sv('line', { x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih, stroke: P.axis, 'stroke-width': 1 }));
  const step = Math.max(1, Math.ceil(n / 6));
  for (let i = 0; i < n; i += step) {
    const tx = sv('text', { x: x(i), y: H - 8, 'text-anchor': 'middle' });
    tx.textContent = semLabel(i) + (D.complete[i] < 1 ? '*' : ''); svg.append(tx);
  }

  // min–max band and mid line, drawn per contiguous run of semesters
  const runs = []; let cur = [];
  data.forEach((p, j) => { if (j && p.i !== data[j - 1].i + 1) { runs.push(cur); cur = []; } cur.push(p); });
  runs.push(cur);
  for (const run of runs) {
    if (run[0].lo != null && run.length > 1) {
      const top = run.map((p) => `${x(p.i)},${y(p.hi)}`), bot = run.slice().reverse().map((p) => `${x(p.i)},${y(p.lo)}`);
      svg.append(sv('polygon', { points: top.concat(bot).join(' '), fill: P.line, 'fill-opacity': 0.16 }));
    }
    if (run.length > 1) svg.append(sv('polyline', { points: run.map((p) => `${x(p.i)},${y(p.v)}`).join(' '), fill: 'none', stroke: P.line, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
  }
  for (const p of data) {
    const isSel = p.i === S.sem;
    svg.append(sv('circle', { cx: x(p.i), cy: y(p.v), r: isSel ? 5.5 : 4, fill: P.line, stroke: P.surface, 'stroke-width': 2 }));
  }

  // crosshair + tooltip (snaps to nearest semester with data)
  const cross = sv('line', { y1: m.t, y2: m.t + ih, stroke: P.axis, 'stroke-width': 1, visibility: 'hidden' });
  const dot = sv('circle', { r: 6, fill: 'none', stroke: P.ink, 'stroke-width': 1.5, visibility: 'hidden' });
  const hit = sv('rect', { x: m.l - 10, y: 0, width: iw + 20, height: H, fill: 'transparent' });
  svg.append(cross, dot, hit);
  const tip = el('div', { class: 'chart-tip', hidden: '' });
  wrap.append(svg, tip);

  let cursor = data.length - 1;
  const show = (j) => {
    cursor = Math.max(0, Math.min(data.length - 1, j));
    const p = data[cursor], px = x(p.i), py = y(p.v);
    cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.setAttribute('visibility', 'visible');
    dot.setAttribute('cx', px); dot.setAttribute('cy', py); dot.setAttribute('visibility', 'visible');
    tip.replaceChildren(
      el('strong', { text: METRICS[cm].fmt(p.v) }),
      el('div', { class: 'muted', text: p.lo != null ? `min ${METRICS[cm].short(p.lo)} · max ${METRICS[cm].short(p.hi)}` : '' }),
      el('div', { text: semLabel(p.i) + (D.complete[p.i] < 1 ? ' (semestre parziale)' : '') }));
    tip.hidden = false;
    const r = svg.getBoundingClientRect(), sx = r.width / W;
    tip.style.left = `${Math.min(Math.max(px * sx, 70), r.width - 70)}px`;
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
  wrap.addEventListener('focus', () => show(cursor));
  wrap.addEventListener('blur', hide);
  wrap.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') { show(cursor - 1); e.preventDefault(); }
    if (e.key === 'ArrowRight') { show(cursor + 1); e.preventDefault(); }
  });
  return wrap;
}

/* ------------------------------------------------------------------ controls */
function tipsForUse(uso) {
  return D.tips.map((t, i) => ({ i, uso: t[0], name: t[1], f: D.tipFreq[i] }))
    .filter((t) => t.uso === uso).sort((a, b) => b.f - a.f);
}
function fillTipSelect(preferred) {
  const sel = $('#f-tip'); sel.replaceChildren();
  const list = tipsForUse(S.uso);
  for (const t of list) sel.append(el('option', { value: String(t.i), text: t.name }));
  S.tip = list.some((t) => t.i === preferred) ? preferred : (list[0] ? list[0].i : null);
  if (S.tip != null) sel.value = String(S.tip);
}
function setTip(uso, tip) {
  S.uso = uso; $('#f-uso').value = uso; fillTipSelect(tip); refresh();
}
function updateSemLabel() {
  const c = D.complete[S.sem];
  $('#sem-label').value = semLabel(S.sem) + (c < 1 ? ` · parziale ${Math.round(c * 100)}%` : '');
}
function showTab(which) {
  for (const t of ['zone', 'rank']) {
    $(`#tab-${t}`).setAttribute('aria-selected', String(t === which));
    $(`#pane-${t}`).hidden = t !== which;
  }
  if (which === 'rank' && D) renderRank();
}
function renderNote() {
  const partial = D.sems.map((s, i) => [i, D.complete[i]]).filter(([, c]) => c < 1).map(([i, c]) => `${semLabel(i)} (${Math.round(c * 100)}%)`);
  const extra = T ? el('div', { text: `Territorio: ${Object.values(T.sources).join(' · ')}.` }) : null;
  $('#note').replaceChildren(...[
    el('div', { text: `Fonte: ${D.source}. Valori = intervallo min–max per zona OMI; la mappa usa il valore medio dello stato conservativo prevalente. Non sono prezzi di transazione.` }),
    el('div', { text: `Perimetri delle zone: semestre ${D.geomSem}; per i semestri precedenti i valori sono agganciati per codice zona.` }),
    partial.length ? el('div', { text: `Download in corso, semestri parziali: ${partial.join(', ')} (* nel grafico).` }) : null,
    S.mode !== 'zone' ? extra : null,
    PV ? el('div', { text: `Previsioni: ${PV.modello}, stimate sulle quotazioni ${PV.semestri[0].slice(0, 4)}–${PV.semestri[PV.semestri.length - 1].slice(0, 4)} con rischi e servizi del territorio. Sono stime con incertezza, non valori di mercato.` }) : null,
    el('div', { text: `Dati generati: ${D.generated}.` })].filter(Boolean));
}
function applyTheme() {
  if (S.theme === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = S.theme;
  $('#theme-btn').textContent = `Tema: ${S.theme === 'auto' ? 'auto' : S.theme === 'dark' ? 'scuro' : 'chiaro'}`;
  if (tiles) { tiles.setUrl(tileUrl()); if (T) restyleOverlays(); refresh(); }
}

function initControls() {
  const usoSel = $('#f-uso');
  for (const u of USE_ORDER) if (D.tips.some((t) => t[0] === u)) usoSel.append(el('option', { value: u, text: D.uses[u] }));
  usoSel.value = S.uso;
  usoSel.addEventListener('change', () => { S.uso = usoSel.value; fillTipSelect(null); refresh(); });
  fillTipSelect(null);
  $('#f-tip').addEventListener('change', (e) => { S.tip = +e.target.value; refresh(); });

  const semIn = $('#f-sem');
  semIn.max = String(D.sems.length - 1);
  // default: latest complete semester
  S.sem = D.sems.length - 1;
  while (S.sem > 0 && D.complete[S.sem] < 1) S.sem--;
  semIn.value = String(S.sem);
  semIn.addEventListener('input', () => { S.sem = +semIn.value; updateSemLabel(); refresh(); });
  updateSemLabel();

  const baseSel = $('#f-base');
  D.sems.forEach((s, i) => baseSel.append(el('option', { value: String(i), text: semLabel(i) })));
  S.base = D.complete.findIndex((c) => c >= 1); if (S.base < 0) S.base = 0;
  baseSel.value = String(S.base);
  baseSel.addEventListener('change', () => { S.base = +baseSel.value; refresh(); });

  $('#f-metric').addEventListener('change', (e) => { S.metric = e.target.value; applyMode(); refresh(); });
  $('#f-hor').append(...horizonButtons(setHor));
  if (!PV) { const o = $('#f-metric option[value="pred"]'); o.disabled = true; o.textContent += ' – esegui pipeline/build_previsioni.py'; }

  const modeSel = $('#f-mode');
  if (!T) modeSel.querySelectorAll('option:not([value="zone"])').forEach((o) => { o.disabled = true; o.textContent += ' – esegui build_territorio.py'; });
  for (const [u, val] of [['zone', 'cluster_zone']]) {
    const o = modeSel.querySelector(`option[value="${val}"]`);
    if (!CL[u] || (u === 'comuni' && !T)) { o.disabled = true; o.textContent += ' – esegui cluster_territorio.py'; }
    else o.textContent = `${o.textContent} (k=${CL[u].k})`;
  }
  modeSel.addEventListener('change', () => { S.mode = modeSel.value; S.clHi = null; applyMode(); refresh(); });
  if (T) {
    const indSel = $('#f-ind'), groups = new Map();
    for (const c of indicatorCols()) { const m = indicatorMeta(c); if (!groups.has(m.group)) groups.set(m.group, el('optgroup', { label: m.group })); groups.get(m.group).append(el('option', { value: c, text: m.label })); }
    for (const g of groups.values()) indSel.append(g);
    indSel.value = S.ind;
    indSel.addEventListener('change', () => { S.ind = indSel.value; refresh(); });
  }
  $('#f-prov').addEventListener('change', (e) => {
    S.prov = e.target.value; refresh();
    const b = L.latLngBounds([]);
    for (const [k, lyr] of featByKey) if (inFilter(k)) b.extend(lyr.getBounds());
    if (b.isValid()) map.fitBounds(b, { padding: [10, 10] });
  });

  const names = new Map();
  for (const z of Object.values(D.zones)) names.set(`${z.m} (${z.p})`, z.c);
  const dl = $('#comuni-list');
  [...names.keys()].sort((a, b) => a.localeCompare(b)).forEach((n) => dl.append(el('option', { value: n })));
  $('#f-comune').addEventListener('change', (e) => {
    const code = names.get(e.target.value); if (!code) return;
    if ((S.mode === 'comune' || S.mode === 'cluster_comuni') && comFeat.has(code)) { selectComune(code, true); return; }
    const b = L.latLngBounds([]);
    for (const [k, lyr] of featByKey) if (k.startsWith(code + '|')) b.extend(lyr.getBounds());
    if (b.isValid()) map.fitBounds(b, { padding: [20, 20], maxZoom: 14 });
  });

  $('#f-fit').addEventListener('change', (e) => { S.fit = e.target.checked; refresh(); });
  $('#tab-zone').addEventListener('click', () => showTab('zone'));
  $('#tab-rank').addEventListener('click', () => showTab('rank'));
  $('#theme-btn').addEventListener('click', () => {
    S.theme = { light: 'dark', dark: 'auto', auto: 'light' }[S.theme]; applyTheme();
  });
  mq.addEventListener('change', () => { if (S.theme === 'auto') applyTheme(); });
}

/* ------------------------------------------------------------------ boot */
(async function boot() {
  try {
    const [d, g] = await Promise.all([
      fetch('data/omi.json').then((r) => { if (!r.ok) throw new Error(`omi.json: HTTP ${r.status}`); return r.json(); }),
      fetch('data/zones.geojson').then((r) => { if (!r.ok) throw new Error(`zones.geojson: HTTP ${r.status}`); return r.json(); }),
      loadTerritorio(),
      loadClusters(),
      loadPrevisioni(),
    ]);
    D = d; GEO = g;
  } catch (err) {
    $('#loading').textContent = `Impossibile caricare i dati (${err.message}). Esegui "python3 webapp/build_data.py" e apri la pagina tramite "python3 -m http.server 8765 -d webapp", non come file://.`;
    return;
  }
  buildIndex();
  // stato iniziale dal link: #mode=cluster_zone (zone|comune|cluster_zone|none)
  const hm = location.hash.slice(1).split(/[&,]/).map((x) => x.split('=')).find((x) => x[0] === 'mode');
  if (hm && ['zone', 'comune', 'cluster_zone', 'none'].includes(hm[1])) S.mode = hm[1];
  initControls();
  $('#f-mode').value = S.mode;
  initMap();
  applyMode();
  applyTheme();
  initChat();
  $('#loading').hidden = true;
})();
