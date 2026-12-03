"""Commento breve sul perché il prezzo al m² previsto sale o scende, per ogni zona OMI e Comune.

Il testo è generato da DeepSeek (via OpenRouter) a partire SOLO dai dati della zona: andamento
storico OMI, previsione del modello con le bande, rischi e distanze dai servizi confrontati con
la mediana del Lazio. Il modello linguistico non vede altro e gli è chiesto di non inventare cause.

Input:  webapp/data/previsioni.json, webapp/data/territorio.json, webapp/data/omi.json
Output: webapp/data/commenti.json  (cache: rigenera solo le voci i cui dati sono cambiati)
Chiave: OPENROUTER_API_KEY e OPENROUTER_MODEL in .env (radice del progetto, escluso da git)

Uso:    python pipeline/build_commenti.py [--limit N] [--solo-comuni]
"""
import argparse
import hashlib
import json
import os
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "webapp" / "data"
OUT = WEB / "commenti.json"
URL = "https://openrouter.ai/api/v1/chat/completions"
FASCE = {"B": "centrale", "C": "semicentrale", "D": "periferica", "E": "suburbana", "R": "extraurbana/rurale"}
SERVIZI = {"ospedale": "ospedale", "stazione_treno": "stazione ferroviaria", "scuola": "scuola",
           "supermercato": "supermercato", "farmacia": "farmacia"}

SYSTEM = """Sei un analista del mercato immobiliare del Lazio. Scrivi in italiano un commento di 2 o 3 frasi \
(massimo 65 parole) che spieghi a un cittadino perché il prezzo al m² previsto per questa zona sale, scende \
o resta stabile.
Regole:
- Usa solo i dati forniti. Non citare tassi, notizie, PNRR, turismo o altre cause che non sono nei dati.
- Il modello di previsione usa: prezzo attuale, andamento recente e di lungo periodo, fascia e provincia, \
rischi naturali e distanze dai servizi. Spiega la direzione soprattutto con l'andamento passato e il confronto \
con le zone simili, e cita rischi o servizi solo se si discostano davvero dalla mediana del Lazio.
- Se la banda è ampia o la variazione è piccola, dillo con parole semplici.
- Niente elenchi, niente markdown, niente saluti, niente cifre inventate: puoi riportare solo numeri presenti nei dati."""


def env():
    vals = {}
    for line in ((ROOT / ".env").read_text().splitlines() if (ROOT / ".env").exists() else []):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip()
    return vals.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY"), vals.get("OPENROUTER_MODEL") or "deepseek/deepseek-v4.1-flash"


def pct(a, b):
    return None if a is None or b in (None, 0) else round((a / b - 1) * 100, 1)


def first_last(s, back):
    """valore attuale e valore `back` semestri prima (o il primo disponibile)."""
    vals = [v for v in s if v is not None]
    last = vals[-1] if vals else None
    i = len(s) - 1 - back
    prev = s[i] if 0 <= i < len(s) else None
    return last, prev


def facts(series, terr, cols, med, title, sub, sem0, futuri):
    s, f = series["s"], series["f"]
    last, y1 = first_last(s, 2)
    _, y3 = first_last(s, 6)
    first = next((v for v in s if v is not None), None)
    d = {
        "zona": title, "dettaglio": sub,
        "prezzo_oggi_eur_m2": last,
        "variazione_ultimo_anno_pct": pct(last, y1),
        "variazione_ultimi_3_anni_pct": pct(last, y3),
        f"variazione_dal_{sem0[:4]}_pct": pct(last, first),
        "previsione": {f"{a}_anni ({futuri[2 * a - 1]})": {"prezzo": f[2 * a - 1][0], "variazione_pct": pct(f[2 * a - 1][0], last),
                                                          "banda_80pct": [f[2 * a - 1][1], f[2 * a - 1][2]]} for a in (1, 3, 5)},
    }
    if terr:
        g = lambda c: terr[cols.index(c)] if c in cols else None
        d["zona_sismica"] = g("zona_sismica_max") or g("zona_sismica")
        d["rischi_pct_superficie"] = {k: {"qui": g(c), "mediana_lazio": med.get(c)} for k, c in
                                      (("alluvione_elevata_P3", "pct_idro_P3"), ("frana_molto_elevata_P4", "pct_frana_P4"),
                                       ("frana_elevata_P3", "pct_frana_P3"))}
        d["distanza_km"] = {lab: {"qui": g("km_" + c), "mediana_lazio": med.get("km_" + c)} for c, lab in SERVIZI.items()}
    return d


def medians(rows, cols):
    out = {}
    for c in cols:
        if c.startswith(("pct_", "km_")):
            v = [r[cols.index(c)] for r in rows.values() if isinstance(r[cols.index(c)], (int, float))]
            out[c] = round(statistics.median(v), 2) if v else None
    return out


def ask(key, model, payload, tries=4):
    body = json.dumps({"model": model, "temperature": 0.3, "max_tokens": 1500, "reasoning": {"effort": "low"}, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Dati della zona (JSON):\n" + json.dumps(payload, ensure_ascii=False)}]}).encode()
    err = "risposta vuota"
    for t in range(tries):
        try:
            req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                                     "X-Title": "Lazio prezzi e territorio"})
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.load(r)
            txt = (out["choices"][0]["message"].get("content") or "").strip()
            if txt:
                return txt, out.get("usage", {})
        except Exception as e:  # rete, 429, 5xx: riprova con attesa crescente
            err = e
            time.sleep(2 ** t)
    raise RuntimeError(f"OpenRouter: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="genera al massimo N commenti (prova)")
    ap.add_argument("--solo-comuni", action="store_true")
    a = ap.parse_args()
    key, model = env()
    if not key:
        raise SystemExit("OPENROUTER_API_KEY mancante: aggiungila nel file .env alla radice del progetto")

    pv = json.loads((WEB / "previsioni.json").read_text())
    terr = json.loads((WEB / "territorio.json").read_text())
    omi = json.loads((WEB / "omi.json").read_text())
    zc, cc = terr["zone"]["cols"], terr["comuni"]["cols"]
    zmed, cmed = medians(terr["zone"]["rows"], zc), medians(terr["comuni"]["rows"], cc)
    nome = {}
    for z in omi["zones"].values():
        nome[z["c"]] = f"{z['m']} ({z['p']})"

    jobs = {}
    for cat, s in pv["comuni"].items():
        jobs[cat] = facts(s, terr["comuni"]["rows"].get(cat), cc, cmed, f"Comune di {nome.get(cat, cat)}",
                          f"mediana delle {s['n']} zone OMI del Comune", pv["semestri"][0], pv["futuri"])
    if not a.solo_comuni:
        for k, s in pv["zone"].items():
            z = omi["zones"].get(k, {})
            sub = f"fascia {FASCE.get(z.get('f'), z.get('f'))}" + (f", {z['n'][:80]}" if z.get("n") else "")
            jobs[k] = facts(s, terr["zone"]["rows"].get(k), zc, zmed, f"{nome.get(k.split('|')[0], '')}, zona OMI {z.get('z', k)}",
                            sub, pv["semestri"][0], pv["futuri"])

    old = json.loads(OUT.read_text()) if OUT.exists() else {"voci": {}}
    voci = {k: v for k, v in old.get("voci", {}).items() if k in jobs}
    todo = []
    for k, d in jobs.items():
        h = hashlib.sha1((model + SYSTEM + json.dumps(d, sort_keys=True)).encode()).hexdigest()[:12]
        if voci.get(k, {}).get("h") != h:
            todo.append((k, d, h))
    if a.limit:
        todo = todo[:a.limit]
    print(f"[commenti] {len(jobs)} voci, da generare {len(todo)} con {model}", flush=True)

    tok_in = tok_out = done = 0
    t0 = time.time()

    def save():
        OUT.write_text(json.dumps({"modello": model, "generato": date.today().isoformat(),
                                   "nota": "Commento generato automaticamente da un modello linguistico sui soli dati della zona",
                                   "voci": voci}, ensure_ascii=False, separators=(",", ":")))

    with ThreadPoolExecutor(12) as ex:
        fut = {ex.submit(ask, key, model, d): (k, h) for k, d, h in todo}
        for f in as_completed(fut):
            k, h = fut[f]
            try:
                txt, u = f.result()
            except Exception as e:
                print(f"[commenti] {k}: {e}", flush=True)
                continue
            voci[k] = {"h": h, "t": " ".join(txt.split())}
            tok_in += u.get("prompt_tokens", 0); tok_out += u.get("completion_tokens", 0); done += 1
            if done % 100 == 0:
                save()
                print(f"[commenti] {done}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    save()
    print(f"[commenti] fatti {done}, token {tok_in} in / {tok_out} out, scritto {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
