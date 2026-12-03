'use strict';
/* Cluster (scripts/cluster_territorio.py): zone OMI o comuni raggruppati su prezzi + rischi + servizi.
   Usa i globali di app.js / territorio.js. */

const CL = { zone: null, comuni: null };
const n2 = (v) => nf2.format(v), n1 = (v) => nf1.format(v);
const CL_COLS = {   // [etichetta con unita', formato numero]
  vendita: ['Vendita residenziale (€/m²)', (v) => nf0.format(v)],
  affitto: ['Affitto residenziale (€/m²/mese)', n2],
  rendimento: ['Rendimento lordo (%)', n1],
  crescita_annua: ['Crescita prezzi (%/anno)', (v) => signed(v)],
  pct_idro_P3: ['Alluvione P3 (% superficie)', n1],
  pct_idro_P1: ['Alluvione P1 (% superficie)', n1],
  pct_frana_P4: ['Frana P4 (% superficie)', n1],
  pct_frana_P3: ['Frana P3 (% superficie)', n1],
  km_idro_P3: ['Distanza alluvione P3 (km)', n2],
  km_frana_P4: ['Distanza frana P4 (km)', n2],
  sisma: ['Classe sismica (0 = 3B … 4 = zona 1)', n1],
  km_ospedale: ['Distanza ospedale (km)', n2],
  km_pronto_soccorso: ['Distanza pronto soccorso (km)', n2],
  km_farmacia: ['Distanza farmacia (km)', n2],
  km_scuola: ['Distanza scuola (km)', n2],
  km_supermercato: ['Distanza supermercato (km)', n2],
  km_stazione_treno: ['Distanza stazione (km)', n2],
  km_fermata_bus: ['Distanza fermata bus (km)', n2],
};
const clUnit = () => (S.mode === 'cluster_zone' ? 'zone' : 'comuni');
const clData = () => CL[clUnit()];
const isCluster = () => S.mode === 'cluster_zone' || S.mode === 'cluster_comuni';
// 8 slot categoriali in ordine fisso (palette validata); k massimo = 8
const CL_PAL = {
  light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'],
  dark:  ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'],
};
const clColor = (c) => CL_PAL[isDark() ? 'dark' : 'light'][c % 8];

async function loadClusters() {
  for (const u of ['zone', 'comuni']) {
    try {
      const r = await fetch(`data/cluster_${u}.json`);
      if (r.ok) CL[u] = await r.json();
    } catch (e) { /* cluster non generati: la modalita' resta disabilitata */ }
  }
}

function clusterOf(key) { const a = clData() && clData().assign[key]; return a ? a[0] : -1; }

function clusterStyle(key, sel) {
  const P = pal(), c = clusterOf(key);
  const base = { stroke: true, color: sel ? P.ink : P.surface, weight: sel ? 2.5 : 0.6, opacity: 0.95, fill: true, dashArray: null };
  if (c < 0) return { ...base, color: sel ? P.ink : P.ink2, dashArray: '3 3', fillColor: P.ink, fillOpacity: 0.06 };
  const faded = S.clHi != null && S.clHi !== c;
  return { ...base, fillColor: clColor(c), fillOpacity: faded ? 0.1 : 0.85, opacity: faded ? 0.3 : 0.95 };
}

function clusterTooltip(key, title) {
  const c = clusterOf(key), d = clData();
  return el('div', {},
    el('strong', { text: c < 0 ? 'non clusterizzato (manca il prezzo)' : `Cluster ${c + 1}` }),
    c >= 0 ? el('div', { class: 'muted', text: d.clusters[c].label }) : null,
    el('div', { text: title }));
}

function refreshCluster() {
  if (S.mode === 'cluster_zone') { layer.setStyle(styleFor); if (S.sel && featByKey.get(S.sel)) featByKey.get(S.sel).bringToFront(); }
  else { comLayer.setStyle(styleCom); if (S.selCom && comFeat.get(S.selCom)) comFeat.get(S.selCom).bringToFront(); }
}

function setClusterHighlight(c) { S.clHi = S.clHi === c ? null : c; refresh(); }

function renderLegendCluster(box) {
  const d = clData(), P = pal();
  box.append(el('div', { class: 't', text: `Cluster · ${d.unit === 'zone' ? 'zone OMI' : 'comuni'}` }),
    el('div', { class: 'muted', text: 'clic per isolare un cluster' }));
  for (const c of d.clusters) {
    const sw = el('span', { class: 'sw' }); sw.style.background = clColor(c.id); sw.style.boxShadow = `inset 0 0 0 1px ${P.grid}`;
    const row = el('div', { class: `row clickable${S.clHi === c.id ? ' active' : ''}`, tabindex: '0', title: c.label,
      onclick: () => setClusterHighlight(c.id), onkeydown: (e) => { if (e.key === 'Enter') setClusterHighlight(c.id); } },
    sw, document.createTextNode(`${c.id + 1} · ${c.label}`));
    if (S.clHi != null && S.clHi !== c.id) row.style.opacity = 0.5;
    box.append(row);
  }
  const row = el('div', { class: 'row' }); row.append(el('span', { class: 'sw nodata' }), document.createTextNode('non clusterizzato'));
  box.append(row);
}

function renderKpisCluster(box) {
  const d = clData(), tile = (val, label) => el('div', { class: 'kpi' }, el('div', { class: 'v', text: val }), el('div', { class: 'l', text: label }));
  const n = Object.values(d.assign).filter((a) => a[0] >= 0).length;
  box.append(tile(String(d.k), 'cluster'), tile(`${nf0.format(n)}/${nf0.format(Object.keys(d.assign).length)}`, d.unit === 'zone' ? 'zone' : 'comuni'),
    tile(d.silhouette[String(d.k)].toFixed(2).replace('.', ','), 'silhouette'),
    tile(`${d.semestre.slice(0, 4)} S${d.semestre[4]}`, 'prezzi al'));
}

function laziomedian(col) {
  const d = clData(), i = d.profileCols.indexOf(col);
  const v = Object.values(d.values).map((r) => r[i]).filter((x) => x != null).sort((a, b) => a - b);
  return v.length ? v[Math.floor(v.length / 2)] : null;
}

function profileTable() {
  const d = clData();
  const cols = ['vendita', 'crescita_annua', 'km_ospedale', 'pct_idro_P3', 'pct_frana_P4'];
  const short = { vendita: '€/m²', crescita_annua: '%/anno', km_ospedale: 'km osp.', km_stazione_treno: 'km staz.', pct_idro_P3: '% all. P3', pct_frana_P4: '% frana P4' };
  const tb = el('tbody');
  for (const c of d.clusters) {
    const sw = el('span', { class: 'sw' }); sw.style.background = clColor(c.id);
    const tr = el('tr', { class: `clickable${S.clHi === c.id ? ' active' : ''}`, tabindex: '0', title: 'Isola questo cluster sulla mappa',
      onclick: () => setClusterHighlight(c.id), onkeydown: (e) => { if (e.key === 'Enter') setClusterHighlight(c.id); } },
    el('td', {}, el('span', { class: 'legend-inline' }, sw, document.createTextNode(String(c.id + 1)))),
    el('td', { text: `${c.label} (${c.n})` }),
    ...cols.map((k) => {
      const v = c.mediane[k];
      const f = k === 'vendita' ? nf0.format : k === 'crescita_annua' ? signed : nf1.format;
      return el('td', { class: 'num', text: v == null ? '—' : f(v) });
    }));
    tb.append(tr);
  }
  const lz = el('tr', { class: 'group' }, el('td', {}), el('td', { text: 'Lazio (mediana)' }),
    ...cols.map((k) => { const v = laziomedian(k); const f = k === 'vendita' ? nf0.format : k === 'crescita_annua' ? signed : nf1.format; return el('td', { class: 'num', text: v == null ? '—' : f(v) }); }));
  tb.append(lz);
  return el('div', { class: 'rank-wrap' }, el('table', { class: 'profiles' },
    el('thead', {}, el('tr', {}, el('th', { text: '#' }), el('th', { text: 'Cluster (n.)' }), ...cols.map((k) => el('th', { class: 'num', text: short[k] })))), tb));
}

function renderClusterDetail(pane) {
  const d = clData();
  const key = S.mode === 'cluster_zone' ? S.sel : S.selCom;
  if (key) {
    const c = clusterOf(key), vals = d.values[key];
    const title = S.mode === 'cluster_zone' ? zoneName(key) : (() => { const p = comFeat.get(key).feature.properties; return `${p.nome} (${p.prov || ''})`; })();
    pane.append(el('h2', { text: title }));
    const fc = forecastSection(S.mode === 'cluster_zone' ? pvZone(key) : pvComune(key), null, key);
    if (fc) pane.append(fc);
    if (c < 0) pane.append(el('p', { class: 'muted', text: 'Non clusterizzato: nessun prezzo residenziale disponibile.' }));
    else {
      const sw = el('span', { class: 'sw' }); sw.style.background = clColor(c);
      pane.append(el('div', { class: 'cl-head' }, sw, el('span', {}, el('strong', { text: `Cluster ${c + 1}` }), document.createTextNode(` · ${d.clusters[c].label}`))));
      if (d.assign[key][1]) pane.append(el('div', { class: 'muted', text: 'Prezzo/affitto o crescita in parte stimati (tipologia sostitutiva o mediana del comune/provincia).' }));
      const tb = el('tbody');
      d.profileCols.forEach((col, i) => {
        const meta = CL_COLS[col]; if (!meta) return;
        const f = (v) => (v == null ? '—' : meta[1](v));
        tb.append(el('tr', {}, el('td', { text: meta[0] }), el('td', { class: 'num', text: f(vals ? vals[i] : null) }),
          el('td', { class: 'num', text: f(d.clusters[c].mediane[col]) }), el('td', { class: 'num', text: f(laziomedian(col)) })));
      });
      pane.append(el('table', { class: 'ind' }, el('thead', {}, el('tr', {}, el('th', { text: 'Variabile' }), el('th', { class: 'num', text: 'Qui' }),
        el('th', { class: 'num', text: 'Cluster (med.)' }), el('th', { class: 'num', text: 'Lazio (med.)' }))), tb));
    }
    pane.append(el('h3', { text: 'Tutti i cluster' }));
  } else {
    pane.append(el('p', { class: 'muted', text: 'Clicca un’area sulla mappa per confrontarla con il suo cluster. Clic su una riga (o sulla legenda) per isolare un cluster.' }));
  }
  pane.append(profileTable());
  const sil = Object.entries(d.silhouette).map(([k, v]) => `k=${k}: ${nf2.format(v)}`).join(' · ');
  pane.append(el('p', { class: 'muted', text: `K-means su ${d.features.prezzi.length} variabili di prezzo, ${d.features.rischi.length} di rischio e ${d.features.servizi.length} di servizi; i tre blocchi pesano uguale (pesi ${d.pesi.prezzi}/${d.pesi.rischi}/${d.pesi.servizi}). Crescita = variazione annua ${d.semestreBase.slice(0, 4)} S${d.semestreBase[4]} → ${d.semestre.slice(0, 4)} S${d.semestre[4]}. k scelto per silhouette (${sil}): valori sotto 0,25 indicano gruppi sfumati, non confini netti.` }));
}

function renderRankCluster(pane) {
  const d = clData(), u = d.unit;
  const keys = Object.keys(d.assign).filter((k) => d.assign[k][0] >= 0 && (S.clHi == null || d.assign[k][0] === S.clHi));
  const iv = d.profileCols.indexOf('vendita');
  keys.sort((a, b) => d.assign[a][0] - d.assign[b][0] || (d.values[b][iv] || 0) - (d.values[a][iv] || 0));
  pane.append(el('p', { class: 'muted', text: `${keys.length} ${u === 'zone' ? 'zone' : 'comuni'}${S.clHi != null ? ` del cluster ${S.clHi + 1}` : ''}, per cluster e prezzo. Clic per vederli sulla mappa.` }));
  const tb = el('tbody');
  for (const k of keys) {
    const c = d.assign[k][0], sw = el('span', { class: 'sw' }); sw.style.background = clColor(c);
    let name;
    if (u === 'zone') name = zoneName(k); else { const l = comFeat.get(k); name = l ? `${l.feature.properties.nome} (${l.feature.properties.prov || ''})` : k; }
    const go = () => (u === 'zone' ? selectZone(k, true) : selectComune(k, true));
    tb.append(el('tr', { class: 'clickable', tabindex: '0', onclick: go, onkeydown: (e) => { if (e.key === 'Enter') go(); } },
      el('td', {}, el('span', { class: 'legend-inline' }, sw, document.createTextNode(String(c + 1)))), el('td', { text: name }),
      el('td', { class: 'num', text: d.values[k][iv] == null ? '—' : nf0.format(d.values[k][iv]) })));
  }
  pane.append(el('div', { class: 'rank-wrap' }, el('table', {}, el('thead', {}, el('tr', {}, el('th', { text: 'Cl.' }),
    el('th', { text: u === 'zone' ? 'Zona' : 'Comune' }), el('th', { class: 'num', text: '€/m²' }))), tb)));
}
