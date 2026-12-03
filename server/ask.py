#!/usr/bin/env python3
"""Prova l'assistente da terminale, senza browser:  .venv/bin/python server/ask.py "domanda" """
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app  # noqa: E402
import llm  # noqa: E402

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Quanto costa una casa a Frascati?"
    cfg = llm.config()
    print(f"[{cfg['provider']} · {cfg['model']} · {cfg['base_url']}]\n> {q}\n")
    try:
        out = app.run_chat([{"role": "user", "content": q}])
    except llm.LLMError as e:
        sys.exit(f"errore LLM: {e}")
    for t in out["tools"]:
        print(f"  tool {t['tool']}({json.dumps(t['args'], ensure_ascii=False)})" + (f"  ERRORE {t['errore']}" if t["errore"] else ""))
    print("\n" + out["reply"])
    if out["actions"]:
        print("\nazioni mappa:", json.dumps(out["actions"], ensure_ascii=False)[:400])
    print(f"\ntoken: {out['usage']}")
