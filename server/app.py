#!/usr/bin/env python3
"""
Server del sito: file statici di webapp/ + API dell'assistente.

  GET  /api/status   provider/modello configurati
  POST /api/chat     {"messages": [{"role": "user"|"assistant", "content": "..."}]}
                     -> {"reply", "actions", "tools", "usage", "model"}
  POST /api/report   {"turns": [...], "formato": "pdf"|"tex"} -> report della chat (PDF via LaTeX, vedi report.py)

Il ciclo LLM <-> tool gira qui (la chiave API non arriva mai al browser).
Ogni domanda viene registrata in logs/assistente.jsonl con i tool chiamati, argomenti e fonti
(grounding verificabile) e i token usati (stima costi).

Uso:  .venv/bin/python server/app.py [--port 8765] [--host 127.0.0.1]
"""
import argparse
import json
import sys
import time
import traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
import report  # noqa: E402
import tools  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "webapp"
LOGS = ROOT / "logs"
MAX_STEPS = 8
MAX_TOOL_CHARS = 14000

SYSTEM = """Sei l'assistente di "OMI Lazio", un sito con una mappa interattiva del Lazio che mostra:
- quotazioni immobiliari OMI (Agenzia delle Entrate) per zona e comune, vendita €/m² e affitto €/m²/mese, dal 2006 a oggi;
- rischi naturali: classificazione sismica dei comuni, aree di pericolosità idraulica (alluvione) e da frana (ISPRA);
- servizi essenziali da OpenStreetMap (ospedali, pronto soccorso, scuole, farmacie, stazioni, supermercati, ...);
- un clustering delle zone OMI in 6 gruppi (prezzi + rischi + servizi);
- previsioni del prezzo al m² a 1-5 anni con bande di incertezza (modello del progetto, non dati ufficiali).

Regole:
1. Rispondi in italiano, in modo breve e concreto.
2. Ogni numero che scrivi deve venire da un tool chiamato in questa conversazione: non inventare e non usare conoscenze esterne
   per prezzi, rischi o servizi. Se i dati non ci sono, dillo.
3. Indica la fonte tra parentesi alla fine della frase o della lista, es. "(fonte: OMI 2026 S1)", "(fonte: ISPRA)", "(fonte: OSM)".
4. Le quotazioni OMI sono intervalli min-max per zona, non prezzi di compravendita: dillo quando serve.
5. Quando la risposta riguarda luoghi specifici, chiama mostra_sulla_mappa per inquadrarli ed eventualmente accendere i layer utili
   (servizi o rischi pertinenti).
6. Se un tool restituisce "errore", correggi gli argomenti (es. usa trova_comune) o spiega il problema.
7. Per le previsioni riporta sempre la banda 80% e ricorda che sono stime del modello.
8. Semestri nel formato AAAAN: 20261 = 2026 primo semestre.
Ultimo semestre completo nei dati: {last}."""


def compact(obj):
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(s) > MAX_TOOL_CHARS:
        s = s[:MAX_TOOL_CHARS] + '..."TRONCATO"'
    return s


def run_chat(history):
    cfg = llm.config()
    d = tools.data()
    msgs = [{"role": "system", "content": SYSTEM.replace("{last}", f"{d.last[:4]} S{d.last[4]}")}]
    for m in history[-12:]:
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            msgs.append({"role": m["role"], "content": m["content"][:4000]})
    # prompt_cache_hit/miss_tokens: restituiti da DeepSeek (cache automatica dei prefissi), servono per la stima dei costi
    actions, log, usage = [], [], {"prompt_tokens": 0, "completion_tokens": 0, "prompt_cache_hit_tokens": 0,
                                   "prompt_cache_miss_tokens": 0, "llm_calls": 0}
    reply = None
    for _ in range(MAX_STEPS):
        resp = llm.chat_completion(cfg, msgs, tools.SCHEMAS)
        for k in usage:
            usage[k] += (resp.get("usage") or {}).get(k, 0) or 0
        usage["llm_calls"] += 1
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            reply = msg.get("content") or ""
            break
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for c in calls:
            name = c["function"]["name"]
            raw = c["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args, res = {}, {"errore": f"argomenti JSON non validi: {raw[:200]}"}
            else:
                res = tools.run_tool(name, args, actions)
            fonte = res.get("fonte") if isinstance(res, dict) else None
            log.append({"tool": name, "args": args, "fonte": fonte, "errore": res.get("errore") if isinstance(res, dict) else None,
                        "esito": report.esito(name, res)})
            msgs.append({"role": "tool", "tool_call_id": c.get("id", name), "content": compact(res)})
    if reply is None:
        reply = "Non sono riuscito a completare la ricerca entro il numero massimo di passaggi. Prova a riformulare la domanda."
    return {"reply": reply, "actions": actions, "tools": log, "usage": usage, "model": f"{cfg['provider']}:{cfg['model']}"}


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if "/api/" in (self.path or ""):
            super().log_message(fmt, *args)

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/api/status"):
            cfg = llm.config()
            ok = cfg["provider"] != "deepseek" or bool(cfg["key"])
            return self._json(200, {"ok": ok, "provider": cfg["provider"], "model": cfg["model"], "base_url": cfg["base_url"],
                                    "tools": [s["function"]["name"] for s in tools.SCHEMAS]})
        return super().do_GET()

    def _report(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n > 2_000_000:
                return self._json(413, {"error": "richiesta troppo grande"})
            body = json.loads(self.rfile.read(n) or b"{}")
            turns = (body.get("turns") or [])[:100]
            d = tools.data()
            src = report.build_tex(turns, {"semestre": f"{d.last[:4]} S{d.last[4]}"})
            fmt = body.get("formato", "pdf")
            if fmt == "pdf":
                try:
                    data, ctype, ext = report.compile_pdf(src), "application/pdf", "pdf"
                except report.ReportError as e:
                    print(f"report: {e}; invio il sorgente .tex")
                    data, ctype, ext = src.encode("utf-8"), "application/x-tex; charset=utf-8", "tex"
            else:
                data, ctype, ext = src.encode("utf-8"), "application/x-tex; charset=utf-8", "tex"
            name = time.strftime(f"report-assistente-%Y%m%d-%H%M.{ext}")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except report.ReportError as e:
            return self._json(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        if self.path.startswith("/api/report"):
            return self._report()
        if not self.path.startswith("/api/chat"):
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n > 200_000:
                return self._json(413, {"error": "richiesta troppo grande"})
            body = json.loads(self.rfile.read(n) or b"{}")
            history = body.get("messages") or []
            if not history or history[-1].get("role") != "user":
                return self._json(400, {"error": "manca la domanda"})
            t0 = time.time()
            out = run_chat(history)
            out["seconds"] = round(time.time() - t0, 1)
            LOGS.mkdir(exist_ok=True)
            with open(LOGS / "assistente.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "domanda": history[-1]["content"][:2000],
                                     "model": out["model"], "tools": out["tools"], "usage": out["usage"],
                                     "seconds": out["seconds"], "risposta": out["reply"][:4000]}, ensure_ascii=False) + "\n")
            return self._json(200, out)
        except llm.LLMError as e:
            return self._json(502, {"error": str(e)})
        except Exception as e:  # noqa: BLE001 - errore inatteso: lo mostriamo al browser e nel terminale
            traceback.print_exc()
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    t0 = time.time()
    d = tools.data()
    cfg = llm.config()
    print(f"dati caricati in {time.time() - t0:.1f}s (ultimo semestre {d.last}); "
          f"LLM: {cfg['provider']} · {cfg['model']} · {cfg['base_url']}")
    if cfg["provider"] == "deepseek" and not cfg["key"]:
        print("ATTENZIONE: manca DEEPSEEK_API_KEY (llm.env). Il sito funziona, l'assistente no.")
    srv = ThreadingHTTPServer((a.host, a.port), partial(Handler, directory=str(STATIC)))
    print(f"sito su http://{a.host}:{a.port}  (Ctrl+C per fermare)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
