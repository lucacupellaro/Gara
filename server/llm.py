"""
Client LLM compatibile con l'API OpenAI /chat/completions (tool calling).
Funziona con DeepSeek e con server locali: Ollama, llama.cpp (llama-server --jinja), vLLM, LM Studio.

Configurazione (variabili d'ambiente o file llm.env nella root del progetto):
  LLM_PROVIDER   deepseek | local                      (default: deepseek se c'e' DEEPSEEK_API_KEY, altrimenti local)
  DEEPSEEK_API_KEY  chiave DeepSeek
  LLM_BASE_URL   default deepseek: https://api.deepseek.com/v1 · local: http://localhost:11434/v1 (Ollama)
  LLM_MODEL      default deepseek: deepseek-flash · local: qwen2.5:7b-instruct
  LLM_API_KEY    chiave per server locali che la richiedono (opzionale)
  LLM_TIMEOUT    secondi (default 120)
"""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path=ROOT / "llm.env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def config():
    load_env_file()
    provider = os.environ.get("LLM_PROVIDER") or ("deepseek" if os.environ.get("DEEPSEEK_API_KEY") else "local")
    if provider == "deepseek":
        base = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
        model = os.environ.get("LLM_MODEL", "deepseek-flash")
        key = os.environ.get("DEEPSEEK_API_KEY", "")
    else:
        base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
        model = os.environ.get("LLM_MODEL", "qwen2.5:7b-instruct")
        key = os.environ.get("LLM_API_KEY", "local")
    return {"provider": provider, "base_url": base.rstrip("/"), "model": model, "key": key,
            "timeout": float(os.environ.get("LLM_TIMEOUT", "120"))}


class LLMError(Exception):
    pass


def chat_completion(cfg, messages, tools=None, temperature=0.2):
    if cfg["provider"] == "deepseek" and not cfg["key"]:
        raise LLMError("DEEPSEEK_API_KEY mancante: mettila in llm.env o nell'ambiente")
    body = {"model": cfg["model"], "messages": messages, "temperature": temperature, "stream": False}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    req = urllib.request.Request(
        cfg["base_url"] + "/chat/completions", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {cfg['key']}"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=cfg["timeout"]) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise LLMError(f"{cfg['provider']} HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"impossibile contattare {cfg['base_url']} ({e.reason}). "
                       + ("Il server locale e' avviato? (es. 'ollama serve')" if cfg["provider"] == "local" else "")) from e
    data["_latency_s"] = round(time.time() - t0, 2)
    return data
