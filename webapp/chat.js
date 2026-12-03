'use strict';
/* Assistente: chat con l'LLM (via server/app.py) che usa i tool di ricerca e muove la mappa. */

const CHAT = { history: [], turns: [], busy: false, hl: null, available: false };

function chatEl(role, text) {
  const box = el('div', { class: `msg ${role}` });
  if (role === 'assistant') box.append(renderMarkdownLite(text));
  else box.textContent = text;
  $('#chat-log').append(box);
  $('#chat-log').scrollTop = $('#chat-log').scrollHeight;
  return box;
}

/* markdown minimo e sicuro: **grassetto**, elenchi, tabelle |a|b|, a capo. Nessun HTML dal modello. */
function inlineMd(target, text) {
  String(text).split(/(\*\*[^*]+\*\*)/g).forEach((part) => {
    if (/^\*\*[^*]+\*\*$/.test(part)) target.append(el('strong', { text: part.slice(2, -2) }));
    else if (part) target.append(document.createTextNode(part.replace(/^#+\s*/, '')));
  });
}
function renderMarkdownLite(text) {
  const frag = document.createDocumentFragment();
  let list = null, table = null;
  const cells = (line) => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
  for (const line of String(text).split('\n')) {
    if (/^\s*\|.*\|\s*$/.test(line)) {                       // riga di tabella
      list = null;
      if (/^\s*\|[\s:|-]+\|\s*$/.test(line)) continue;       // separatore |---|---|
      if (!table) {
        table = frag.appendChild(el('div', { class: 'md-table' })).appendChild(el('table'));
        const tr = table.appendChild(el('thead')).appendChild(el('tr'));
        cells(line).forEach((c) => { const th = el('th'); inlineMd(th, c); tr.append(th); });
        table.append(el('tbody'));
      } else {
        const tr = table.tBodies[0].appendChild(el('tr'));
        cells(line).forEach((c) => { const td = el('td', { class: /^[\d.,+−-]+\s*(%|km|€.*)?$/.test(c) ? 'num' : '' }); inlineMd(td, c); tr.append(td); });
      }
      continue;
    }
    table = null;
    const li = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)$/);
    const target = li ? (list || (list = frag.appendChild(el('ul')))).appendChild(el('li')) : (list = null, frag.appendChild(el('p')));
    inlineMd(target, li ? li[1] : line);
  }
  return frag;
}

function toolSummary(tools) {
  if (!tools || !tools.length) return null;
  const d = el('details', { class: 'tools-used' });
  d.append(el('summary', { text: `${tools.length} ricerche nei dati` }));
  const ul = el('ul');
  for (const t of tools) {
    const args = Object.entries(t.args || {}).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join('+') : v}`).join(', ');
    const fonte = Array.isArray(t.fonte) ? t.fonte.join(', ') : (t.fonte || '');
    ul.append(el('li', { text: `${t.tool}(${args})${fonte ? ' — ' + fonte : ''}${t.errore ? ' — errore: ' + t.errore : ''}` }));
  }
  d.append(ul);
  return d;
}

/* ------------------------------------------------------------------ map actions from the assistant */
function clearHighlight() { if (CHAT.hl) { map.removeLayer(CHAT.hl); CHAT.hl = null; } }

function applyActions(actions) {
  if (!actions || !actions.length) return;
  let bounds = null;
  const feats = [];
  for (const a of actions) {
    if (a.type === 'mode') { S.mode = a.mode; $('#f-mode').value = a.mode; applyMode(); refresh(); }
    if (a.type === 'servizi') for (const c of a.cats) { setService(c, true); tickLayer('svc:' + c); }
    if (a.type === 'rischi') for (const id of a.ids) { setHazard(id, true); tickLayer(id); }
    if (a.type === 'comuni' && COMGEO) {
      const set = new Set(a.codes);
      COMGEO.features.forEach((f) => { if (set.has(f.properties.catasto)) feats.push(f); });
    }
    if (a.type === 'zone' && GEO) {
      const set = new Set(a.keys);
      GEO.features.forEach((f) => { if (set.has(f.properties.k)) feats.push(f); });
      if (a.keys.length === 1 && featByKey.has(a.keys[0]) && (S.mode === 'zone' || S.mode === 'cluster_zone')) { S.sel = a.keys[0]; refresh(); }
    }
    if (a.bounds) {
      const b = L.latLngBounds([a.bounds[1], a.bounds[0]], [a.bounds[3], a.bounds[2]]);
      bounds = bounds ? bounds.extend(b) : b;
    }
  }
  if (feats.length) {
    clearHighlight();
    CHAT.hl = L.geoJSON({ type: 'FeatureCollection', features: feats }, {
      renderer: outlineRenderer || undefined, interactive: false,
      style: () => ({ color: pal().ink, weight: 3, opacity: 1, fill: true, fillColor: pal().ink, fillOpacity: 0.08, dashArray: null }),
    }).addTo(map);
  }
  if (bounds && bounds.isValid()) map.fitBounds(bounds, { padding: [30, 30], maxZoom: 13 });
}

function tickLayer(id) {
  const sw = document.querySelector(`.layers-panel [data-swatch="${CSS.escape(id)}"]`);
  const inp = sw && sw.parentElement.querySelector('input');
  if (inp) inp.checked = true;
}

/* ------------------------------------------------------------------ send */
async function sendChat(text) {
  if (CHAT.busy || !text.trim()) return;
  CHAT.busy = true; $('#chat-send').disabled = true;
  chatEl('user', text);
  CHAT.history.push({ role: 'user', content: text });
  const wait = el('div', { class: 'msg assistant pending', text: 'Cerco nei dati…' });
  $('#chat-log').append(wait);
  try {
    const r = await fetch('api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ messages: CHAT.history }) });
    const out = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
    wait.remove();
    if (!r.ok || out.error) {
      chatEl('error', out.error || `Errore HTTP ${r.status}`);
      CHAT.history.pop();
    } else {
      const box = chatEl('assistant', out.reply);
      const ts = toolSummary(out.tools); if (ts) box.append(ts);
      box.append(el('div', { class: 'meta', text: `${out.model} · ${out.seconds}s · ${nf0.format((out.usage.prompt_tokens || 0) + (out.usage.completion_tokens || 0))} token` }));
      CHAT.history.push({ role: 'assistant', content: out.reply });
      // tutto cio' che serve al report, che viene compilato solo quando si clicca "Report"
      CHAT.turns.push({ domanda: text, risposta: out.reply, modello: out.model, ts: localIso(), tools: out.tools || [],
                        usage: out.usage || {}, seconds: out.seconds });
      $('#chat-report').disabled = false;
      applyActions(out.actions);
    }
  } catch (e) {
    wait.remove();
    chatEl('error', `Assistente non raggiungibile (${e.message}). Avvia il sito con "make serve".`);
    CHAT.history.pop();
  } finally {
    CHAT.busy = false; $('#chat-send').disabled = false; $('#chat-input').focus();
  }
}

function localIso() {
  const d = new Date(), p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

/* Report PDF della conversazione: il server riempie il template LaTeX e lo compila solo a questo clic. */
async function downloadReport() {
  const btn = $('#chat-report'), label = btn.querySelector('span');
  if (!CHAT.turns.length || btn.disabled) return;
  btn.disabled = true; label.textContent = 'Genero…';
  try {
    const r = await fetch('api/report', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                          body: JSON.stringify({ turns: CHAT.turns, formato: 'pdf' }) });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.error || `HTTP ${r.status}`);
    }
    const blob = await r.blob();
    const name = (r.headers.get('Content-Disposition') || '').match(/filename="([^"]+)"/)?.[1] || 'report-assistente.pdf';
    const url = URL.createObjectURL(blob);
    const a = el('a', { href: url, download: name });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    if (name.endsWith('.tex')) chatEl('error', 'pdflatex non è disponibile sul server: ho scaricato il sorgente LaTeX (.tex) del report.');
  } catch (e) {
    chatEl('error', `Report non generato: ${e.message}`);
  } finally {
    btn.disabled = !CHAT.turns.length; label.textContent = 'Report';
  }
}

function setChatOpen(open) {
  const win = $('#chat-win'), fab = $('#chat-fab');
  win.hidden = !open;
  fab.setAttribute('aria-expanded', String(open));
  fab.setAttribute('aria-label', open ? "Chiudi l'assistente" : "Apri l'assistente");
  fab.classList.toggle('open', open);
  if (open) {
    // il suggerimento serve solo finche' l'utente non l'ha aperto una volta
    $('#fab-hint').hidden = true; fab.classList.remove('pulse');
    try { localStorage.setItem('chatSeen', '1'); } catch (e) { /* storage non disponibile */ }
    $('#chat-input').focus({ preventScroll: true });   // niente salto della pagina
    $('#chat-log').scrollTop = $('#chat-log').scrollHeight;
  } else fab.focus({ preventScroll: true });
}

async function initChat() {
  const form = $('#chat-form'), input = $('#chat-input'), fab = $('#chat-fab');
  let seen = false;
  try { seen = localStorage.getItem('chatSeen') === '1'; } catch (e) { /* ignore */ }
  if (!seen) fab.classList.add('pulse'); else $('#fab-hint').hidden = true;
  fab.addEventListener('click', () => setChatOpen($('#chat-win').hidden));
  $('#fab-hint').addEventListener('click', () => setChatOpen(true));
  $('#chat-close').addEventListener('click', () => setChatOpen(false));
  $('#chat-report').addEventListener('click', downloadReport);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('#chat-win').hidden) setChatOpen(false); });
  input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = `${Math.min(input.scrollHeight, 140)}px`; });
  form.addEventListener('submit', (e) => { e.preventDefault(); const t = input.value; input.value = ''; sendChat(t); });
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
  const intro = ['Chiedimi di prezzi, rischi e servizi nel Lazio. Esempi:',
    '- Quanto costa una casa a Frascati e come è cambiato il prezzo?',
    '- Comuni in provincia di Viterbo sotto 900 €/m² con ospedale entro 10 km',
    '- Quali comuni hanno più rischio frana? Mostrali sulla mappa',
    '- Dov\'è il pronto soccorso più vicino ad Acquafondata?'].join('\n');
  chatEl('assistant', intro);
  try {
    const st = await fetch('api/status').then((r) => (r.ok ? r.json() : null));
    if (!st) throw new Error('no api');
    CHAT.available = true;
    $('#chat-status').textContent = st.ok ? `${st.provider === 'deepseek' ? 'DeepSeek' : 'LLM locale'} · ${st.model}` : `non configurato: ${st.provider === 'deepseek' ? 'manca DEEPSEEK_API_KEY in llm.env' : ''}`;
    if (!st.ok) $('#fab-badge').classList.add('off');
  } catch (e) {
    $('#chat-status').textContent = 'non disponibile: avvia il sito con "make serve"';
    $('#fab-badge').classList.add('off');
    $('#chat-send').disabled = true;
  }
}
