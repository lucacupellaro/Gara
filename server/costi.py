#!/usr/bin/env python3
"""
Stima dei costi dell'assistente per N richieste al giorno, a partire dalle domande vere registrate in
logs/assistente.jsonl (token di input/output, token in cache se disponibili, secondi).

  .venv/bin/python server/costi.py [--richieste 10000] [--quota-punta 0.3] [--cache 0.75] [--modello deepseek]

Prezzi DeepSeek in $ per 1M token (https://api-docs.deepseek.com/quick_start/pricing, letti il 3/12/2026;
fuori punta = meta' del prezzo di punta). Aggiornarli qui se cambiano.
"""
import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREZZI = {  # (input in cache, input non in cache, output) fuori punta; in punta valgono il doppio
    "flash": (0.003, 0.15, 0.60),
    "v4-pro": (0.022, 0.66, 1.98),
}


def costo_giorno(inp, out, cache, quota_punta, prezzi):
    hit, miss, o = prezzi
    base = (inp * cache * hit + inp * (1 - cache) * miss + out * o) / 1e6
    return base * (1 + quota_punta)          # quota in punta paga il doppio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--richieste", type=int, default=10000)
    ap.add_argument("--quota-punta", type=float, default=0.3, help="quota del traffico nelle ore di punta DeepSeek")
    ap.add_argument("--cache", type=float, default=None, help="quota dell'input in cache; default: misurata dal log, se c'e', altrimenti 0.75")
    ap.add_argument("--log", default=str(ROOT / "logs" / "assistente.jsonl"))
    a = ap.parse_args()

    rows = [json.loads(x) for x in open(a.log, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if str(r.get("model", "")).startswith("deepseek")]
    if not rows:
        raise SystemExit("nessuna domanda DeepSeek nel log")
    pin = [r["usage"].get("prompt_tokens", 0) for r in rows]
    pout = [r["usage"].get("completion_tokens", 0) for r in rows]
    sec = [r.get("seconds") or 0 for r in rows]
    ntool = [len(r.get("tools") or []) for r in rows]
    hits = sum(r["usage"].get("prompt_cache_hit_tokens", 0) for r in rows)
    with_cache = [r for r in rows if "prompt_cache_hit_tokens" in r["usage"]]
    cache_mis = hits / max(1, sum(r["usage"]["prompt_tokens"] for r in with_cache)) if with_cache else None
    cache = a.cache if a.cache is not None else (cache_mis if cache_mis is not None else 0.75)

    print(f"domande DeepSeek nel log: {len(rows)}")
    print(f"  token input   mediana {st.median(pin):,.0f}  media {st.mean(pin):,.0f}")
    print(f"  token output  mediana {st.median(pout):,.0f}  media {st.mean(pout):,.0f}")
    print(f"  secondi       mediana {st.median(sec):.1f}  massimo {max(sec):.1f}")
    print(f"  ricerche      mediana {st.median(ntool):.0f}")
    print(f"  cache input   {'misurata ' + format(cache_mis, '.0%') + ' su ' + str(len(with_cache)) + ' domande' if cache_mis is not None else 'non misurata (log vecchio)'}; uso {cache:.0%}")

    # stima prudente: mediana arrotondata per eccesso
    inp = max(st.median(pin), 1) * a.richieste
    out = max(st.median(pout), 1) * a.richieste
    print(f"\n{a.richieste:,} richieste/giorno: {inp / 1e6:,.1f} M token input, {out / 1e6:,.1f} M token output")
    for nome, pr in PREZZI.items():
        for lab, c, q in (("con cache", cache, a.quota_punta), ("senza cache", 0.0, a.quota_punta), ("con cache, tutto fuori punta", cache, 0.0)):
            g = costo_giorno(inp, out, c, q, pr)
            print(f"  {nome:7s} {lab:30s} {g:8.2f} $/giorno  {g * 30:9.0f} $/mese  {g / a.richieste * 100:.3f} cent/richiesta")


if __name__ == "__main__":
    main()
