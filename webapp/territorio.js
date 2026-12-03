'use strict';
/* Territorio: layer di rischio (ISPRA), sismica per comune, servizi OSM, indicatori per comune
   e il modello di previsione provvisorio. Usa i globali di app.js (S, D, map, el, pal, ...). */

/* ------------------------------------------------------------------ price model (placeholder) */
/* Modello provvisorio: valore del semestre selezionato x moltiplicatore fisso.
   Per collegare il modello vero basta sostituire predictSale(k, sem, tip) -> €/m² o null. */
const PREDICTOR = { name: 'provvisorio ×1,09', mult: 1.09 };
function predictSale(k, sem, tip) {
  const r = rowOf(k, sem, tip);
  const v = r ? mid(r[4], r[5]) : null;
  return v == null ? null : v * PREDICTOR.mult;
}

/* ------------------------------------------------------------------ overlay palettes (validated, ordinal) */
const HZ_PAL = {
  light: { idro: ['#a99af2', '#6a4ce2', '#3a2496'], frana: ['#f6a06c', '#f47230', '#c4521a', '#8a3510'] },
  dark:  { idro: ['#4a33b0', '#7d64ea', '#b7aaf5'], frana: ['#c4521a', '#e76624', '#f59a62', '#fbc9a6'] },
};
// [id, label, group, ramp index] - ramp index: 0 = least hazardous step
const HAZARDS = [
  ['idro_P3', 'Alluvione – pericolosità elevata (P3)', 'idro', 2],
  ['idro_P2', 'Alluvione – media (P2)', 'idro', 1],
  ['idro_P1', 'Alluvione – bassa (P1)', 'idro', 0],
  ['frana_P4', 'Frana – molto elevata (P4)', 'frana', 3],
  ['frana_P3', 'Frana – elevata (P3)', 'frana', 2],
  ['frana_P2', 'Frana – media (P2)', 'frana', 1],
  ['frana_P1', 'Frana – moderata (P1)', 'frana', 0],
  ['frana_AA', 'Frana – aree di attenzione (AA)', 'frana', -1],
];
/* Servizi: 7 macro-gruppi sugli slot categoriali in ordine fisso; la categoria esatta e' nel tooltip
   e nella legenda del pannello (colore mai da solo). */
const CAT_PAL = {
  light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2'],
  dark:  ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef'],
};
const SVC_GROUPS = [
  ['Sanità', ['ospedale', 'pronto_soccorso', 'clinica_medico', 'farmacia', 'defibrillatore']],
  ['Istruzione', ['scuola_infanzia', 'scuola', 'universita']],
  ['Trasporti', ['stazione_treno', 'fermata_bus']],
  ['Commercio', ['supermercato', 'alimentari']],
  ['Sicurezza', ['polizia', 'vigili_fuoco']],
  ['Servizi pubblici', ['municipio', 'ufficio_postale', 'banca']],
  ['Carburante', ['distributore']],
];
const SVC_LABEL = {
  ospedale: 'Ospedale', pronto_soccorso: 'Ospedale con pronto soccorso', clinica_medico: 'Clinica / medico',
  farmacia: 'Farmacia', defibrillatore: 'Defibrillatore', scuola_infanzia: 'Scuola dell’infanzia / nido',
  scuola: 'Scuola', universita: 'Università', stazione_treno: 'Stazione ferroviaria', fermata_bus: 'Fermata bus',
  supermercato: 'Supermercato', alimentari: 'Alimentari', polizia: 'Polizia / Carabinieri', vigili_fuoco: 'Vigili del fuoco',
  municipio: 'Municipio', ufficio_postale: 'Ufficio postale', banca: 'Banca', distributore: 'Distributore carburante',
};
const SISMA_LABEL = { '1': '1 – alta', '2A': '2A', '2B': '2B', '3A': '3A', '3B': '3B – bassa' };

let T = null, COMGEO = null, SVC = null;
let comLayer = null, comOutline = null;
const comFeat = new Map();           // catasto -> layer
const hzLayers = new Map();          // id -> L.GeoJSON (lazy)
const svcLayers = new Map();         // categoria -> L.LayerGroup (lazy)
const overlayOn = new Set();
let hzRenderer = null, svcRenderer = null, outlineRenderer = null;

/* ------------------------------------------------------------------ indicator metadata */
function hzLabel(x) { const h = HAZARDS.find((a) => a[0] === x); return h ? h[1] : x; }
function indicatorMeta(col) {
  if (col === 'zona_sismica_max') return { label: 'Zona sismica (classe più alta)', unit: 'classe', group: 'Sismica', cat: true };
  let m;
  if ((m = col.match(/^km_sisma_(.+)$/))) return { label: `Distanza da comune in zona sismica ${m[1]}`, unit: 'km', group: 'Sismica', km: true };
  if ((m = col.match(/^n_comuni_sisma_(.+)_(\d+)km$/))) return { label: `Comuni in zona sismica ${m[1]} entro ${m[2]} km`, unit: 'n.', group: 'Sismica' };
  if ((m = col.match(/^(n|km|pct)_((idro|frana)_.+)$/))) {
    const what = hzLabel(m[2]), grp = m[3] === 'idro' ? 'Pericolosità idraulica' : 'Pericolosità frana';
    if (m[1] === 'n') return { label: `${what}: n. aree`, unit: 'n.', group: grp };
    if (m[1] === 'km') return { label: `${what}: distanza`, unit: 'km', group: grp, km: true };
    return { label: `${what}: % superficie`, unit: '%', group: grp };
  }
  if ((m = col.match(/^(n|km)_(.+)$/)) && SVC_LABEL[m[2]]) {
    return m[1] === 'n' ? { label: `${SVC_LABEL[m[2]]}: numero nel comune`, unit: 'n.', group: 'Servizi' }
      : { label: `${SVC_LABEL[m[2]]}: distanza dal più vicino`, unit: 'km', group: 'Servizi', km: true };
  }
  if (col === 'area_km2') return { label: 'Superficie', unit: 'km²', group: 'Generale' };
  return null;
}
const fmtInd = (v, meta) => {
  if (v == null || v === '') return '—';
  if (meta.cat) return SISMA_LABEL[v] || v;
  if (meta.unit === 'n.') return nf0.format(v);
  if (meta.unit === '%') return `${nf1.format(v)} %`;
  return `${nf2.format(v)} ${meta.unit}`;
};
const comIdx = (col) => T.comuni.cols.indexOf(col);
const comVal = (cat, col) => { const r = T.comuni.rows[cat]; const i = comIdx(col); return r && i >= 0 ? r[i] : null; };
const zoneVal = (k, col) => { const r = T.zone.rows[k]; const i = T.zone.cols.indexOf(col); return r && i >= 0 ? r[i] : null; };

/* ------------------------------------------------------------------ loading */
async function loadTerritorio() {
  try {
    const [t, g] = await Promise.all([
      fetch('data/territorio.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch('data/layers/comuni.geojson').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
    ]);
    T = t; COMGEO = g;
  } catch (e) {
    T = null;
    console.warn('territorio non disponibile: esegui .venv/bin/python scripts/build_territorio.py', e);
  }
  return !!T;
}

/* ------------------------------------------------------------------ comune choropleth */
function initComuni() {
  map.createPane('outline'); map.getPane('outline').style.zIndex = 415; map.getPane('outline').style.pointerEvents = 'none';
  map.createPane('hazard'); map.getPane('hazard').style.zIndex = 420; map.getPane('hazard').style.pointerEvents = 'none';
  map.createPane('svc'); map.getPane('svc').style.zIndex = 450;
  hzRenderer = L.canvas({ pane: 'hazard', padding: 0.5 });
  svcRenderer = L.canvas({ pane: 'svc', padding: 0.5, tolerance: 4 });
  outlineRenderer = L.canvas({ pane: 'outline', padding: 0.5 });

  comLayer = L.geoJSON(COMGEO, {
    renderer: L.canvas({ padding: 0.5, tolerance: 2 }),
    style: styleCom,
    onEachFeature: (f, lyr) => {
      const c = f.properties.catasto;
      comFeat.set(c, lyr);
      lyr.bindTooltip(() => comTooltip(f.properties), { sticky: true, direction: 'top', offset: [0, -10], className: 'zt', opacity: 1 });
      lyr.on('mouseover', () => { if (c !== S.selCom) lyr.setStyle({ color: pal().ink, weight: 1.8 }); });
      lyr.on('mouseout', () => lyr.setStyle(styleCom(f)));
      lyr.on('click', () => selectComune(c, false));
    },
  });
  comOutline = L.geoJSON(COMGEO, { renderer: outlineRenderer, interactive: false,
    style: () => ({ color: pal().ink, weight: 0.9, opacity: 0.55, fill: false }) });
}

function indicatorCols() {
  return T.comuni.cols.filter((c) => indicatorMeta(c) && c !== 'area_km2' && !/municipio/.test(c));
}
function comuneInFilter(p) { return !S.prov || p.prov === S.prov; }

function refreshComuni() {
  const col = S.ind, meta = indicatorMeta(col);
  const vals = new Map(), ranked = [];
  for (const f of COMGEO.features) {
    const p = f.properties;
    if (!comuneInFilter(p)) continue;
    const v = comVal(p.catasto, col);
    vals.set(p.catasto, v);
    if (v != null && v !== '') ranked.push({ k: p.catasto, v });
  }
  if (meta.cat) ranked.sort((a, b) => T.sisma.indexOf(a.v) - T.sisma.indexOf(b.v));
  else ranked.sort((a, b) => b.v - a.v);
  S.cvals = vals; S.crank = ranked;
  let classVals = ranked;
  if (S.fit && map) {
    const view = map.getBounds();
    classVals = ranked.filter((o) => { const l = comFeat.get(o.k); return l && view.intersects(l.getBounds()); });
  }
  if (meta.cat) S.ccls = { type: 'cat', levels: T.sisma.slice().reverse() };      // 3B ... 1 (light -> dark)
  else {
    const c = computeClasses(classVals.map((o) => o.v));
    S.ccls = c;
  }
  comLayer.setStyle(styleCom);
  if (S.selCom && comFeat.get(S.selCom)) comFeat.get(S.selCom).bringToFront();
}

function comColor(v) {
  const cls = S.ccls, P = pal();
  if (cls.type === 'cat') {
    const i = cls.levels.indexOf(v);
    return P.seq[Math.round((i * (P.seq.length - 1)) / (cls.levels.length - 1))];
  }
  return classColors(cls)[classIndex(v, cls)];
}
function styleCom(f) {
  const p = f.properties, P = pal();
  if (S.mode === 'cluster_comuni') return clusterStyle(p.catasto, p.catasto === S.selCom);
  if (!S.ccls) return { stroke: false, fill: false };
  if (!comuneInFilter(p)) return { stroke: true, color: P.axis, weight: 0.4, opacity: 0.6, fill: false };
  const v = S.cvals.get(p.catasto), sel = p.catasto === S.selCom;
  const base = { stroke: true, color: sel ? P.ink : P.surface, weight: sel ? 2.5 : 0.7, opacity: 0.95, fill: true, dashArray: null };
  if (v == null || v === '') return { ...base, color: sel ? P.ink : P.ink2, dashArray: '3 3', fillColor: P.ink, fillOpacity: 0.06 };
  return { ...base, fillColor: comColor(v), fillOpacity: 0.85 };
}
function comTooltip(p) {
  if (S.mode === 'cluster_comuni') return clusterTooltip(p.catasto, `${p.nome} (${p.prov || ''})`);
  const meta = indicatorMeta(S.ind);
  const v = S.cvals ? S.cvals.get(p.catasto) : null;
  return el('div', {},
    el('strong', { text: fmtInd(v, meta) }),
    el('div', { class: 'muted', text: meta.label }),
    el('div', { text: `${p.nome} (${p.prov || ''})` }),
    el('div', { class: 'muted', text: `Zona sismica ${p.zona_sismica || '—'}` }));
}

function renderLegendComuni(box) {
  const meta = indicatorMeta(S.ind), P = pal(), cls = S.ccls;
  box.append(el('div', { class: 't', text: meta.label }), el('div', { class: 'muted', text: meta.unit }));
  const row = (color, label, nodata = false) => {
    const r = el('div', { class: 'row' }); const sw = el('span', { class: nodata ? 'sw nodata' : 'sw' });
    if (!nodata) { sw.style.background = color; sw.style.boxShadow = `inset 0 0 0 1px ${P.grid}`; }
    r.append(sw, document.createTextNode(label)); return r;
  };
  if (cls.type === 'cat') {
    for (let i = cls.levels.length - 1; i >= 0; i--) box.append(row(comColor(cls.levels[i]), SISMA_LABEL[cls.levels[i]]));
    box.append(el('div', { class: 'muted', text: 'comuni con più classi: la più alta' }));
  } else {
    const cols = classColors(cls), b = cls.breaks, n = b.length + 1, f = (v) => fmtInd(v, meta);
    for (let i = n - 1; i >= 0; i--) {
      const lo = i === 0 ? cls.min : b[i - 1], hi = i === n - 1 ? cls.max : b[i];
      box.append(row(cols[i], `${f(lo)} – ${f(hi)}`));
    }
    box.append(el('div', { class: 'muted', text: S.fit ? 'quintili dei comuni visibili' : 'quintili dei comuni filtrati' }));
  }
  box.append(row(null, 'nessun dato', true));
}

function renderKpisComuni(box) {
  const meta = indicatorMeta(S.ind), tile = (val, label) => el('div', { class: 'kpi' }, el('div', { class: 'v', text: val }), el('div', { class: 'l', text: label }));
  const total = COMGEO.features.filter((f) => comuneInFilter(f.properties)).length;
  if (meta.cat) {
    const cnt = {}; S.crank.forEach((o) => { cnt[o.v] = (cnt[o.v] || 0) + 1; });
    box.append(tile(`${S.crank.length}/${total}`, 'comuni'), tile(nf0.format(cnt['1'] || 0), 'in zona 1'),
      tile(nf0.format((cnt['2A'] || 0) + (cnt['2B'] || 0)), 'in zona 2A/2B'), tile(nf0.format((cnt['3A'] || 0) + (cnt['3B'] || 0)), 'in zona 3A/3B'));
    return;
  }
  const v = S.crank.map((o) => o.v).sort((a, b) => a - b);
  const median = v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : null;
  box.append(tile(`${v.length}/${total}`, 'comuni con dato'), tile(fmtInd(median, meta), 'mediana'),
    tile(v.length ? fmtInd(v[0], meta) : '—', 'minimo'), tile(v.length ? fmtInd(v[v.length - 1], meta) : '—', 'massimo'));
}

function renderRankComuni(pane) {
  const meta = indicatorMeta(S.ind);
  pane.append(el('p', { class: 'muted', text: `${S.crank.length} comuni ordinati per ${meta.label.toLowerCase()}. Clic su una riga per vederlo sulla mappa.` }));
  const tb = el('tbody');
  S.crank.forEach((o, i) => {
    const f = comFeat.get(o.k).feature.properties;
    tb.append(el('tr', { class: `clickable${o.k === S.selCom ? ' active' : ''}`, tabindex: '0',
      onclick: () => selectComune(o.k, true), onkeydown: (e) => { if (e.key === 'Enter') selectComune(o.k, true); } },
    el('td', { class: 'num', text: String(i + 1) }), el('td', { text: f.nome }), el('td', { text: f.prov || '' }),
    el('td', { class: 'num', text: fmtInd(o.v, meta) })));
  });
  pane.append(el('div', { class: 'rank-wrap' }, el('table', {},
    el('thead', {}, el('tr', {}, el('th', { class: 'num', text: '#' }), el('th', { text: 'Comune' }), el('th', { text: 'Prov.' }),
      el('th', { class: 'num', text: meta.unit }))), tb)));
}

function selectComune(cat, fly) {
  S.selCom = cat;
  showTab('zone');
  comLayer.setStyle(styleCom);
  const lyr = comFeat.get(cat);
  if (lyr) { lyr.bringToFront(); if (fly) map.fitBounds(lyr.getBounds(), { maxZoom: 13, padding: [30, 30] }); }
  renderDetail();
}

/* indicator table, grouped; used for both comuni and OMI zones */
function indicatorTable(cols, getter, highlight) {
  const groups = new Map();
  for (const c of cols) { const m = indicatorMeta(c); if (!m) continue; if (!groups.has(m.group)) groups.set(m.group, []); groups.get(m.group).push([c, m]); }
  const tb = el('tbody');
  for (const [g, list] of groups) {
    tb.append(el('tr', { class: 'group' }, el('td', { colspan: '2', text: g })));
    for (const [c, m] of list) {
      const clickable = S.mode === 'comune' || T.comuni.cols.includes(c);
      tb.append(el('tr', { class: `${clickable ? 'clickable' : ''}${c === highlight ? ' active' : ''}`, tabindex: clickable ? '0' : '-1',
        title: clickable ? 'Mostra questo indicatore sulla mappa (per comune)' : '',
        onclick: () => { if (clickable) setIndicator(c); }, onkeydown: (e) => { if (e.key === 'Enter' && clickable) setIndicator(c); } },
      el('td', { text: m.label }), el('td', { class: 'num', text: fmtInd(getter(c), m) })));
    }
  }
  return el('table', { class: 'ind' }, el('thead', {}, el('tr', {}, el('th', { text: 'Indicatore' }), el('th', { class: 'num', text: 'Valore' }))), tb);
}

function renderComuneDetail(pane) {
  if (!S.selCom) {
    pane.append(el('p', { class: 'empty', text: 'Clicca un comune sulla mappa (o una riga della classifica) per vedere tutti i suoi indicatori di rischio e di accesso ai servizi.' }));
    return;
  }
  const p = comFeat.get(S.selCom).feature.properties;
  pane.append(el('h2', { text: `${p.nome} (${p.prov || ''})` }),
    el('div', { class: 'muted', text: `ISTAT ${p.istat} · catasto ${p.catasto} · zona sismica ${p.zona_sismica || '—'} · ${nf1.format(comVal(p.catasto, 'area_km2'))} km²` }));
  pane.append(el('p', { class: 'muted', text: 'Distanze dal municipio (o da un punto interno al comune). 0 km = il punto è dentro l’area. I servizi fuori comune contano per la distanza. Clic su una riga per mapparla.' }));
  pane.append(indicatorTable(indicatorCols(), (c) => comVal(p.catasto, c), S.ind));
}

/* territory section for an OMI zone (used in zone detail) */
function zoneTerritorySection(k) {
  if (!T || !T.zone.rows[k]) return null;
  const wrap = el('div', {});
  const keep = T.zone.cols.filter((c) => indicatorMeta(c) && c !== 'area_km2' && !/municipio/.test(c) && !/^n_(?!idro|frana)/.test(c));
  wrap.append(el('h3', { text: 'Territorio della zona OMI' }),
    el('p', { class: 'muted', text: 'Distanze da un punto interno alla zona. Clic su una riga per vedere lo stesso indicatore per comune.' }),
    indicatorTable(keep, (c) => zoneVal(k, c), null));
  return wrap;
}

function setIndicator(col) {
  S.ind = col; $('#f-ind').value = col;
  if (S.mode !== 'comune') { S.mode = 'comune'; $('#f-mode').value = 'comune'; applyMode(); }
  refresh();
}

/* ------------------------------------------------------------------ overlays */
async function setHazard(id, on) {
  if (on) {
    overlayOn.add(id);
    if (!hzLayers.has(id)) {
      const g = await fetch(`data/layers/${id}.geojson`).then((r) => r.json());
      hzLayers.set(id, L.geoJSON(g, { renderer: hzRenderer, interactive: false, style: () => hzStyle(id) }));
    }
    if (overlayOn.has(id)) hzLayers.get(id).addTo(map);
  } else {
    overlayOn.delete(id);
    if (hzLayers.has(id)) map.removeLayer(hzLayers.get(id));
  }
}
function hzColor(id) {
  const h = HAZARDS.find((a) => a[0] === id), ramp = HZ_PAL[isDark() ? 'dark' : 'light'][h[2]];
  return h[3] < 0 ? ramp[1] : ramp[h[3]];
}
function hzStyle(id) {
  const h = HAZARDS.find((a) => a[0] === id), c = hzColor(id);
  if (h[3] < 0) return { color: c, weight: 1.2, opacity: 0.9, dashArray: '4 3', fill: true, fillColor: c, fillOpacity: 0.12 };
  return { color: c, weight: 0.8, opacity: 0.9, fill: true, fillColor: c, fillOpacity: 0.5 };
}
function svcColor(cat) {
  const gi = SVC_GROUPS.findIndex((g) => g[1].includes(cat));
  return CAT_PAL[isDark() ? 'dark' : 'light'][Math.max(0, gi)];
}
async function setService(cat, on) {
  if (on) {
    overlayOn.add('svc:' + cat);
    if (!SVC) SVC = await fetch('data/layers/servizi.json').then((r) => r.json());
    if (!svcLayers.has(cat)) {
      const ci = SVC.cats.indexOf(cat), g = L.layerGroup();
      for (const [c, x, y, name] of SVC.pts) {
        if (c !== ci) continue;
        const m = L.circleMarker([y, x], { renderer: svcRenderer, radius: cat === 'fermata_bus' ? 2.5 : 4.5, weight: 1.5,
          color: pal().surface, fillColor: svcColor(cat), fillOpacity: 1 });
        m.bindTooltip(() => el('div', {}, el('strong', { text: SVC_LABEL[cat] }), name ? el('div', { text: name }) : null), { className: 'zt', direction: 'top', offset: [0, -4] });
        g.addLayer(m);
      }
      svcLayers.set(cat, g);
    }
    if (overlayOn.has('svc:' + cat)) svcLayers.get(cat).addTo(map);
  } else {
    overlayOn.delete('svc:' + cat);
    if (svcLayers.has(cat)) map.removeLayer(svcLayers.get(cat));
  }
}
function restyleOverlays() {
  for (const [id, l] of hzLayers) l.setStyle(hzStyle(id));
  for (const [cat, g] of svcLayers) g.eachLayer((m) => m.setStyle({ color: pal().surface, fillColor: svcColor(cat) }));
  if (comOutline) comOutline.setStyle({ color: pal().ink });
  document.querySelectorAll('.layers-panel [data-swatch]').forEach((s) => {
    const id = s.dataset.swatch;
    if (id.startsWith('svc:')) s.style.background = svcColor(id.slice(4));
    else if (id === 'outline') s.style.borderColor = pal().ink;
    else { s.style.background = hzColor(id); if (id === 'frana_AA') { s.style.background = 'transparent'; s.style.borderColor = hzColor(id); } }
  });
}

function initLayersPanel() {
  const ctl = L.control({ position: 'topright' });
  ctl.onAdd = () => {
    const box = el('div', { class: 'legend layers-panel' });
    L.DomEvent.disableClickPropagation(box); L.DomEvent.disableScrollPropagation(box);
    const head = el('button', { type: 'button', class: 'ghost lp-toggle', 'aria-expanded': 'false', text: 'Layer: rischi e servizi ▸' });
    const body = el('div', { class: 'lp-body', hidden: '' });
    head.addEventListener('click', () => { const open = body.hidden; body.hidden = !open; head.setAttribute('aria-expanded', String(open)); head.textContent = open ? 'Layer: rischi e servizi ▾' : 'Layer: rischi e servizi ▸'; });
    const cnt = (id) => { const m = T.layers.find((l) => l.id === id); return m ? ` (${nf0.format(m.n)})` : ''; };
    const check = (id, label, fn, swClass = 'sw') => {
      const inp = el('input', { type: 'checkbox' });
      inp.addEventListener('change', () => fn(inp.checked));
      return el('label', { class: 'lp-row' }, inp, el('span', { class: swClass, 'data-swatch': id }), document.createTextNode(label));
    };
    body.append(el('div', { class: 't', text: 'Confini' }),
      check('outline', 'Confini comunali', (on) => { if (on) comOutline.addTo(map); else map.removeLayer(comOutline); }, 'sw outline'));
    body.append(el('div', { class: 't', text: 'Pericolosità idraulica (ISPRA 2020)' }));
    HAZARDS.filter((h) => h[2] === 'idro').forEach((h) => body.append(check(h[0], h[1].replace('Alluvione – ', '') + cnt(h[0]), (on) => setHazard(h[0], on))));
    body.append(el('div', { class: 't', text: 'Pericolosità frana PAI (ISPRA 2024)' }));
    HAZARDS.filter((h) => h[2] === 'frana').forEach((h) => body.append(check(h[0], h[1].replace('Frana – ', '') + cnt(h[0]), (on) => setHazard(h[0], on))));
    body.append(el('div', { class: 'muted', text: 'Sismica: scegli “Indicatori territoriali” → “Zona sismica”.' }));
    for (const [gname, cats] of SVC_GROUPS) {
      body.append(el('div', { class: 't', text: `Servizi · ${gname}` }));
      cats.filter((c) => T.serviceCats.includes(c)).forEach((c) => body.append(check('svc:' + c, SVC_LABEL[c], (on) => setService(c, on), 'sw dot')));
    }
    body.append(el('div', { class: 'muted', text: '© OpenStreetMap (ODbL) · ISPRA · Regione Lazio' }));
    box.append(head, body);
    return box;
  };
  ctl.addTo(map);
  restyleOverlays();
}
