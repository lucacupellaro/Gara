"""
Report della chat dell'assistente: documento LaTeX (compilato in PDF con pdflatex) con le domande,
le ricerche fatte nei dati (tool e parametri), cosa e' stato trovato e le fonti.

  esito(nome_tool, risultato)  -> frase breve su cosa ha trovato un tool (usata anche nel log della chat)
  build_tex(turni, meta)       -> sorgente .tex riempiendo server/report_template.tex
  compile_pdf(tex)             -> bytes del PDF, oppure solleva ReportError

Formato dei turni (inviati dal browser a POST /api/report):
  {"domanda": str, "risposta": str, "modello": str, "ts": "AAAA-MM-GGTHH:MM:SS",
   "tools": [{"tool", "args", "fonte", "errore", "esito"}], "usage": {...}, "seconds": n}
"""
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "report_template.tex"

NOMI_TOOL = {
    "trova_comune": "Ricerca comune",
    "prezzi_comune": "Quotazioni del comune",
    "storico_prezzi": "Storico dei prezzi",
    "classifica_prezzi": "Classifica prezzi",
    "rischi_comune": "Rischi del comune",
    "classifica_rischio": "Classifica rischio",
    "servizi_comune": "Servizi del comune",
    "servizi_vicini": "Servizi più vicini",
    "cerca_comuni": "Ricerca multicriterio",
    "cluster": "Cluster delle zone",
    "previsione_prezzi": "Previsione prezzo",
    "classifica_previsioni": "Classifica previsioni",
    "mostra_sulla_mappa": "Azione sulla mappa",
}


class ReportError(Exception):
    pass


# ==================================================================== esito: cosa ha trovato un tool
def _n(v, dec=0):
    if v is None:
        return "n.d."
    try:
        s = f"{float(v):,.{dec}f}"
    except (TypeError, ValueError):
        return str(v)
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _sem(s):
    s = str(s or "")
    return f"{s[:4]} S{s[4]}" if re.fullmatch(r"\d{5}", s) else s


def _top(items, label, value=None, k=3, fmt=lambda v: _n(v)):
    out = []
    for it in (items or [])[:k]:
        name = it.get(label) if isinstance(it, dict) else str(it)
        if value and isinstance(it, dict) and it.get(value) is not None:
            name = f"{name} ({fmt(it[value])})"
        out.append(str(name))
    return ", ".join(out)


def esito(name, res):
    """Una frase su cosa e' stato trovato. Non deve mai fallire: in caso di dubbio torna un riassunto generico."""
    if not isinstance(res, dict):
        return ""
    if res.get("errore"):
        return f"errore: {res['errore']}"
    try:
        return _esito(name, res) or ""
    except Exception:  # noqa: BLE001 - un formato inatteso non deve rompere la chat
        return ""


def _esito(name, r):
    if name == "trova_comune":
        rs = r.get("risultati") or []
        return (f"{len(rs)} comun{'e' if len(rs) == 1 else 'i'}: " + _top(rs, "comune", k=5)) if rs else "nessun comune trovato"
    if name == "prezzi_comune":
        return (f"{r.get('comune')}, {_sem(r.get('semestre'))}: mediana vendita {_n(r.get('mediana_vendita_eur_m2'))} €/m², "
                f"affitto {_n(r.get('mediana_affitto_eur_m2_mese'), 2)} €/m²/mese, {len(r.get('zone') or [])} zone OMI")
    if name == "storico_prezzi":
        s = [x for x in (r.get("serie") or []) if x.get("vendita")]
        if not s:
            return "nessun dato storico"
        return (f"{r.get('comune')}{' zona ' + r['zona'] if r.get('zona') else ''}: {len(s)} semestri, vendita da "
                f"{_n(s[0]['vendita'])} €/m² ({_sem(s[0]['semestre'])}) a {_n(s[-1]['vendita'])} €/m² ({_sem(s[-1]['semestre'])})")
    if name in ("classifica_prezzi", "classifica_rischio"):
        u = r.get("unita") or ""
        dec = 2 if "affitto" in str(r.get("metrica")) or "%" in u else 0
        return f"primi: {_top(r.get('classifica'), 'comune' if r.get('livello', 'comune') == 'comune' else 'zona', 'valore', fmt=lambda v: _n(v, dec))}" + (f" ({u})" if u else "")
    if name == "classifica_previsioni":
        lab = "comune" if r.get("livello", "comune") == "comune" else "zona"
        return f"a {r.get('anni')} anni, primi: " + _top(r.get("classifica"), lab, "variazione_pct", fmt=lambda v: f"{float(v):+.1f}%".replace(".", ","))
    if name == "rischi_comune":
        al, fr = r.get("alluvione") or {}, r.get("frana") or {}
        pct = lambda d, k: _n((d.get(k) or {}).get("pct_superficie"), 1)  # noqa: E731
        return (f"{r.get('comune')}: zona sismica {r.get('zona_sismica')}, alluvione P3 {pct(al, 'P3')}% della superficie, "
                f"frana P4 {pct(fr, 'P4')}% e P3 {pct(fr, 'P3')}%")
    if name == "servizi_comune":
        sv = r.get("servizi") or {}
        if isinstance(sv, dict):
            keys = [k for k in sv if k.split()[0] in ("ospedale", "farmacia", "scuola", "supermercato", "stazione")][:4]
            return f"{r.get('comune')}: " + ", ".join(f"{k} {sv[k].get('numero')} (più vicino {_n(sv[k].get('km_piu_vicino'), 1)} km)" for k in keys)
        return f"{r.get('comune')}: {len(sv)} servizi"
    if name == "servizi_vicini":
        rs = r.get("risultati") or []
        return f"da {r.get('da')}: " + _top(rs, "nome", "km_linea_aria", fmt=lambda v: f"{_n(v, 1)} km") if rs else "nessun servizio trovato"
    if name == "cerca_comuni":
        rs = r.get("risultati") or []
        return f"trovati {r.get('trovati', len(rs))} comuni; primi: " + _top(rs, "comune", "prezzo_eur_m2", fmt=lambda v: f"{_n(v)} €/m²") if rs else "nessun comune soddisfa i criteri"
    if name == "cluster":
        if r.get("zone"):
            cl = sorted({z.get("cluster") for z in r["zone"] if z.get("cluster") is not None})
            return f"{r.get('comune')}: {len(r['zone'])} zone nei cluster {', '.join(map(str, cl))}"
        cs = r.get("cluster")
        if isinstance(cs, int):
            return f"cluster {cs}: {r.get('etichetta')} ({r.get('n_zone')} zone)"
        if isinstance(cs, list):
            return f"{len(cs)} cluster: " + "; ".join(f"{c.get('cluster')} = {c.get('etichetta')}" for c in cs[:6])
        if isinstance(cs, dict):
            return f"cluster {cs.get('cluster')}: {cs.get('etichetta')}"
        return f"cluster {r.get('id', '')} {r.get('etichetta', '')}".strip()
    if name == "previsione_prezzi":
        b = r.get("banda_80") or [None, None]
        v = r.get("variazione_pct")
        return (f"{r.get('comune')}{' zona ' + r['zona'] if r.get('zona') else ''}: da {_n(r.get('ultimo_valore_eur_m2'))} a "
                f"{_n(r.get('previsione_eur_m2'))} €/m² nel {r.get('previsto_semestre')}"
                + (f" ({float(v):+.1f}%)".replace(".", ",") if v is not None else "")
                + f", banda 80% {_n(b[0])}–{_n(b[1])}")
    if name == "mostra_sulla_mappa":
        return "; ".join(r.get("fatto") or []) or "nessuna azione"
    return ""


# ==================================================================== LaTeX
# pdflatex con utf8 gestisce lettere accentate e i simboli comuni; questi li traduciamo a mano
_SYM = {
    "€": r"\euro{}", "−": "--", "–": "--", "—": "---", "≤": r"$\le$", "≥": r"$\ge$", "×": r"$\times$", "±": r"$\pm$",
    "≈": r"$\approx$", "→": r"$\to$", "←": r"$\leftarrow$", "²": r"\textsuperscript{2}", "³": r"\textsuperscript{3}",
    "·": r"\textperiodcentered{}", "°": r"\textdegree{}", "…": r"\dots{}", "•": r"\textbullet{}", " ": "~",
    "‘": "`", "’": "'", "“": "``", "”": "''", "«": r"\guillemotleft{}", "»": r"\guillemotright{}", "%": r"\%",
}
_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}


def tex(s):
    out = []
    for ch in str(s if s is not None else ""):
        if ch in _ESC:
            out.append(_ESC[ch])
        elif ch in _SYM:
            out.append(_SYM[ch])
        elif ch == "\t":
            out.append(" ")
        elif ord(ch) < 32 and ch != "\n":
            continue
        elif ord(ch) <= 0x17F:          # latino di base, Latin-1 e Latin Extended-A
            out.append(ch)
        # tutto il resto (emoji, alfabeti non latini) viene tolto: pdflatex non lo saprebbe comporre
    return "".join(out)


def _inline(s):
    """**grassetto** e `codice` -> LaTeX, il resto escapato."""
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", str(s))
    out = []
    for p in parts:
        if p.startswith("**") and p.endswith("**") and len(p) > 4:
            out.append(r"\textbf{" + tex(p[2:-2]) + "}")
        elif p.startswith("`") and p.endswith("`") and len(p) > 2:
            out.append(r"\texttt{" + tex(p[1:-1]) + "}")
        else:
            out.append(tex(re.sub(r"^#+\s*", "", p)))
    return "".join(out)


def md_to_tex(md):
    """Markdown minimo della risposta dell'LLM: paragrafi, elenchi, tabelle |a|b|, grassetto."""
    out, lst, table = [], False, None

    def close_list():
        nonlocal lst
        if lst:
            out.append(r"\end{itemize}")
            lst = False

    def close_table():
        nonlocal table
        if table:
            head, rows = table[0], table[1:]
            ncol = max(len(head), *(len(r) for r in rows)) if rows else len(head)
            num = [all(re.fullmatch(r"[\d.,+−\-\s%€/m²km]+", (r[i] if i < len(r) else "") or "x") for r in rows) for i in range(ncol)]
            spec = "".join("r" if num[i] and rows else ("X" if i == 0 else "l") for i in range(ncol))
            out.append(r"\begin{chattable}{" + spec + "}")
            out.append(" & ".join(r"\textbf{" + _inline(c) + "}" for c in head + [""] * (ncol - len(head))) + r" \\ \midrule")
            for r in rows:
                out.append(" & ".join(_inline(c) for c in r + [""] * (ncol - len(r))) + r" \\")
            out.append(r"\end{chattable}")
            table = None

    for line in str(md or "").splitlines():
        if re.match(r"^\s*\|.*\|\s*$", line):
            close_list()
            if re.match(r"^\s*\|[\s:|-]+\|\s*$", line):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            table = (table or []) + [cells]
            continue
        close_table()
        m = re.match(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$", line)
        if m:
            if not lst:
                out.append(r"\begin{itemize}")
                lst = True
            out.append(r"\item " + _inline(m.group(1)))
            continue
        close_list()
        if not line.strip():
            out.append("")
            continue
        h = re.match(r"^\s*#+\s+(.*)$", line)
        out.append((r"\textbf{" + _inline(h.group(1)) + "}" if h else _inline(line)) + "\n")
    close_list()
    close_table()
    return "\n".join(out).strip()


def _args(args):
    if not isinstance(args, dict) or not args:
        return "---"
    parts = []
    for k, v in args.items():
        if isinstance(v, list):
            v = ", ".join(map(str, v))
        parts.append(r"\textit{" + tex(k.replace("_", " ")) + "}: " + tex(v))
    return "; ".join(parts)


def _fonte(f):
    if isinstance(f, list):
        return ", ".join(map(str, f))
    return str(f or "")


def build_tex(turns, meta=None):
    meta = meta or {}
    turns = [t for t in turns if isinstance(t, dict) and t.get("domanda")]
    if not turns:
        raise ReportError("nessuna domanda da mettere nel report")
    tpl = TEMPLATE.read_text(encoding="utf-8")

    n_tool = sum(len(t.get("tools") or []) for t in turns)
    tok = sum(int((t.get("usage") or {}).get("prompt_tokens") or 0) + int((t.get("usage") or {}).get("completion_tokens") or 0) for t in turns)
    modelli = sorted({t.get("modello") for t in turns if t.get("modello")})
    fonti = []
    for t in turns:
        for c in t.get("tools") or []:
            for f in (c.get("fonte") if isinstance(c.get("fonte"), list) else [c.get("fonte")]):
                if f and f not in fonti:
                    fonti.append(f)

    # tabella riassuntiva di tutte le ricerche
    rows = []
    for i, t in enumerate(turns, 1):
        for c in t.get("tools") or []:
            if c.get("tool") == "mostra_sulla_mappa":
                continue
            rows.append(f"{i} & {tex(NOMI_TOOL.get(c.get('tool'), c.get('tool')))} & {_args(c.get('args'))} & "
                        f"{tex(c.get('esito') or ('errore: ' + str(c['errore']) if c.get('errore') else ''))} \\\\")
    sintesi = "\n".join(rows) if rows else r"\multicolumn{4}{l}{\textit{Nessuna ricerca nei dati: le risposte non contengono dati del progetto.}} \\"

    # dettaglio per domanda
    blocks = []
    for i, t in enumerate(turns, 1):
        b = [r"\domanda{" + str(i) + "}{" + tex(t["domanda"]) + "}{" + tex(_quando(t.get("ts"))) + "}"]
        calls = t.get("tools") or []
        if calls:
            b.append(r"\begin{ricerche}")
            for c in calls:
                b.append(f"{tex(NOMI_TOOL.get(c.get('tool'), c.get('tool')))} & {_args(c.get('args'))} & "
                         f"{tex(c.get('esito') or ('errore: ' + str(c['errore']) if c.get('errore') else ''))} & {tex(_fonte(c.get('fonte')))} \\\\")
            b.append(r"\end{ricerche}")
        else:
            b.append(r"\nessunaricerca")
        b.append(r"\begin{risposta}")
        b.append(md_to_tex(t.get("risposta")) or r"\textit{(nessuna risposta)}")
        b.append(r"\end{risposta}")
        u = t.get("usage") or {}
        b.append(r"\infoturno{" + tex(t.get("modello") or "") + "}{" + tex(_n(t.get("seconds"), 1)) + "}{"
                 + tex(_n(int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0))) + "}")
        blocks.append("\n".join(b))

    repl = {
        "TITOLO": tex(meta.get("titolo") or "Report delle ricerche con l'assistente"),
        "DATA": tex(datetime.now().strftime("%d/%m/%Y, %H:%M")),
        "MODELLO": tex(", ".join(modelli) or "n.d."),
        "NDOMANDE": str(len(turns)),
        "NRICERCHE": str(n_tool),
        "TOKEN": tex(_n(tok)),
        "SEMESTRE": tex(meta.get("semestre") or ""),
        "SINTESI": sintesi,
        "DOMANDE": "\n\n".join(blocks),
        "FONTI": "\n".join(r"\item " + tex(f) for f in fonti) if fonti else r"\item \textit{nessuna fonte: non sono stati interrogati dati}",
    }
    for k, v in repl.items():
        tpl = tpl.replace(f"<<{k}>>", v)
    return tpl


def _quando(ts):
    try:
        return datetime.fromisoformat(str(ts)).strftime("%d/%m/%Y %H:%M")
    except (TypeError, ValueError):
        return ""


def compile_pdf(src, timeout=60):
    exe = shutil.which("pdflatex")
    if not exe:
        raise ReportError("pdflatex non installato")
    with tempfile.TemporaryDirectory(prefix="report_") as d:
        p = Path(d) / "report.tex"
        p.write_text(src, encoding="utf-8")
        for _ in range(2):  # due passate: numero totale di pagine e riferimenti
            r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "report.tex"],
                               cwd=d, capture_output=True, timeout=timeout)
            if r.returncode != 0:
                log = r.stdout.decode("utf-8", "replace")
                err = [ln for ln in log.splitlines() if ln.startswith("!")]
                raise ReportError("compilazione LaTeX fallita: " + (" | ".join(err[:3]) or log[-400:]))
        return (Path(d) / "report.pdf").read_bytes()
