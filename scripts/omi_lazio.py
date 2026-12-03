#!/usr/bin/env python3
"""
Scarica le quotazioni OMI (Osservatorio del Mercato Immobiliare, Agenzia delle
Entrate) per la regione Lazio, per zona OMI e per semestre dal 2006-S1 ad oggi.

Fonte: servizio pubblico GEOPOI (nessun login):
    zoneomi.php?richiesta=1            elenco province
    zoneomi.php?richiesta=2&prov=XX    comuni di una provincia (codice catastale)
    zoneomi.php?richiesta=3&codcom=&semestre=      zone OMI di un comune in un semestre
    zoneomi.php?richiesta=8&codcom=&semestre=&zo=  destinazioni d'uso disponibili per la zona
    zoneomi.php?richiesta=6&codcom=&semestre=      perimetri delle zone (GeoJSON, dal 2016)
    stampaomi.php?COM/LINKZONA/SEM/USO/ZONA        tabella dei valori (HTML)

Licenza dei dati: CC-BY 4.0, citare la fonte «Agenzia delle Entrate – OMI».

Caratteristiche
  * riprendibile: tutto finisce in SQLite (omi.sqlite); rilanciando si ripartira'
    da dove ci si e' fermati, ogni richiesta fatta viene saltata;
  * educato col server: rate limit globale (--rps) e pochi worker (--workers);
  * parte dal semestre piu' recente e va indietro, cosi' se lo interrompi hai
    comunque la storia recente completa;
  * a fine corsa (o con --export-only) scrive i CSV / GeoJSON in OUT/.

Esempi
  python3 scripts/omi_lazio.py --plan                 # stima del numero di richieste
  python3 scripts/omi_lazio.py --comuni E263 --since 20231   # prova veloce (Guidonia)
  python3 scripts/omi_lazio.py                        # tutto il Lazio, 2006-S1 -> oggi
  python3 scripts/omi_lazio.py --export-only
"""
import argparse
import csv
import html
import json
import random
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://www1.agenziaentrate.gov.it/servizi/geopoi_omi/"
UA = "omi-lazio-fetch/1.0 (open-data research script)"
LAZIO = ["FR", "LT", "RI", "RM", "VT"]
USES = {"R": "Residenziale", "C": "Commerciale", "T": "Terziaria", "P": "Produttiva"}
FIRST_SEM = "20061"

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "dataset" / "omi_lazio"


# --------------------------------------------------------------------------- HTTP
class Abort(Exception):
    pass


class Limiter:
    """Intervallo minimo globale tra l'inizio di due richieste."""

    def __init__(self, rps):
        self.interval = 1.0 / rps if rps > 0 else 0.0
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.interval
        if t > now:
            time.sleep(t - now)


LIMITER = Limiter(6)


def fetch(path, retries=5):
    """GET con retry/backoff. Ritorna il testo della risposta."""
    last = None
    for attempt in range(retries):
        LIMITER.wait()
        try:
            req = urllib.request.Request(BASE + path, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                raise
            wait = 5 * (attempt + 1) if e.code in (429, 503) else 2 ** attempt
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
            wait = 2 ** attempt
        time.sleep(wait + random.random())
    raise RuntimeError(f"fallita {path}: {last}")


def fetch_json(path):
    txt = fetch(path)
    try:
        return json.loads(txt)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"risposta non JSON per {path}: {txt[:120]!r}") from e


# ------------------------------------------------------------------------- parsing
def clean(s):
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s).replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def num(s):
    """'1100' -> 1100.0, '5,5' -> 5.5, '1.100' -> 1100.0, '' -> None."""
    s = s.replace("*", "").strip()
    if not s or s in ("-", "--"):
        return None
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_stampa(page):
    """Ritorna (meta, righe). Solleva se la pagina non e' quella attesa."""
    meta = {}
    for k, v in re.findall(r"<strong>([^<]+?):</strong>\s*<span[^>]*>(.*?)</span>", page, re.S):
        meta[clean(k)] = clean(v)
    if "Codice zona" not in meta:
        raise RuntimeError("pagina inattesa (manca 'Codice zona')")
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", page, re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) == 8:
            rows.append([clean(x) for x in tds])
    return meta, rows


# ---------------------------------------------------------------------------- DB
SCHEMA = """
CREATE TABLE IF NOT EXISTS comuni(prov TEXT, codcom TEXT PRIMARY KEY, nome TEXT);
CREATE TABLE IF NOT EXISTS zone(codcom TEXT, sem TEXT, zona TEXT, link_zona TEXT, fascia TEXT,
    nome_zona TEXT, PRIMARY KEY(codcom, sem, zona));
CREATE TABLE IF NOT EXISTS zone_done(codcom TEXT, sem TEXT, PRIMARY KEY(codcom, sem));
CREATE TABLE IF NOT EXISTS avail(codcom TEXT, sem TEXT, zona TEXT, uso TEXT, link_zona TEXT,
    PRIMARY KEY(codcom, sem, zona, uso));
CREATE TABLE IF NOT EXISTS avail_done(codcom TEXT, sem TEXT, zona TEXT, PRIMARY KEY(codcom, sem, zona));
CREATE TABLE IF NOT EXISTS quotes(codcom TEXT, sem TEXT, zona TEXT, link_zona TEXT, uso TEXT,
    fascia_desc TEXT, zona_desc TEXT, tipologia_prevalente TEXT, destinazione_prevalente TEXT,
    tipologia TEXT, stato TEXT, rettificato INTEGER,
    compr_min REAL, compr_max REAL, compr_sup TEXT, loc_min REAL, loc_max REAL, loc_sup TEXT);
CREATE INDEX IF NOT EXISTS quotes_key ON quotes(codcom, sem, zona, uso);
CREATE TABLE IF NOT EXISTS quotes_done(codcom TEXT, sem TEXT, zona TEXT, uso TEXT,
    PRIMARY KEY(codcom, sem, zona, uso));
CREATE TABLE IF NOT EXISTS geom(codcom TEXT, sem TEXT, zona TEXT, geometry TEXT,
    PRIMARY KEY(codcom, sem, zona));
CREATE TABLE IF NOT EXISTS geom_done(codcom TEXT, sem TEXT, PRIMARY KEY(codcom, sem));
"""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_stage(conn, label, tasks, worker, handle, args):
    """Esegue worker(task) in parallelo; handle(task, result) gira nel thread principale."""
    if not tasks:
        return
    t0 = time.time()
    done = fail = consecutive = 0
    ex = ThreadPoolExecutor(args.workers)
    futs = {ex.submit(worker, t): t for t in tasks}
    try:
        for f in as_completed(futs):
            t = futs[f]
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                fail += 1
                consecutive += 1
                log(f"  ! {label} {t}: {e}")
                if consecutive >= args.max_consecutive_fail:
                    raise Abort(f"{consecutive} errori consecutivi, mi fermo (rilancia piu' tardi)")
                continue
            consecutive = 0
            handle(t, res)
            done += 1
            if done % 200 == 0:
                conn.commit()
                rate = done / max(time.time() - t0, 1e-9)
                log(f"  {label}: {done}/{len(tasks)} ({rate:.1f} req/s, {fail} errori)")
    except (KeyboardInterrupt, Abort):
        ex.shutdown(wait=False, cancel_futures=True)
        conn.commit()
        raise
    ex.shutdown(wait=True)
    conn.commit()
    log(f"  {label}: {done}/{len(tasks)} ok, {fail} errori, {time.time() - t0:.0f}s")


# -------------------------------------------------------------------------- stages
def semesters(since, until):
    out = []
    for y in range(int(until[:4]), int(since[:4]) - 1, -1):
        for h in (2, 1):
            s = f"{y}{h}"
            if since <= s <= until:
                out.append(s)
    return out


def latest_semester():
    sems = [d["SEMESTRE"] for d in fetch_json("zoneomi.php?richiesta=5")]
    return max(sems)


def stage_comuni(conn, args):
    have = {r[0] for r in conn.execute("SELECT prov FROM comuni GROUP BY prov")}
    todo = [p for p in args.provinces if p not in have]
    for p in todo:
        for d in fetch_json(f"zoneomi.php?richiesta=2&prov={p}"):
            conn.execute("INSERT OR REPLACE INTO comuni VALUES (?,?,?)", (p, d["CODCOM"], d["DIZIONE"]))
    conn.commit()
    rows = conn.execute(
        f"SELECT prov, codcom, nome FROM comuni WHERE prov IN ({','.join('?' * len(args.provinces))})"
        " ORDER BY prov, codcom", args.provinces).fetchall()
    if args.comuni:
        wanted = set(args.comuni)
        rows = [r for r in rows if r[1] in wanted]
    if args.limit_comuni:
        rows = rows[: args.limit_comuni]
    return rows


def stage_zone(conn, sem, comuni, args):
    done = {r[0] for r in conn.execute("SELECT codcom FROM zone_done WHERE sem=?", (sem,))}
    tasks = [c for c in comuni if c not in done]

    def worker(codcom):
        return fetch_json(f"zoneomi.php?richiesta=3&codcom={codcom}&semestre={sem}")

    def handle(codcom, res):
        for z in res:
            conn.execute("INSERT OR REPLACE INTO zone VALUES (?,?,?,?,?,?)",
                         (codcom, sem, z["ZONA"], z["LINK_ZONA"], z["FASCIA"], z["DIZIONE"]))
        conn.execute("INSERT OR REPLACE INTO zone_done VALUES (?,?)", (codcom, sem))

    run_stage(conn, f"{sem} zone", tasks, worker, handle, args)


def stage_avail(conn, sem, comuni, args):
    ph = ",".join("?" * len(comuni))
    todo = conn.execute(
        f"""SELECT z.codcom, z.zona FROM zone z
            LEFT JOIN avail_done a ON a.codcom=z.codcom AND a.sem=z.sem AND a.zona=z.zona
            WHERE z.sem=? AND z.codcom IN ({ph}) AND a.zona IS NULL""", [sem, *comuni]).fetchall()

    def worker(t):
        codcom, zona = t
        q = f"zoneomi.php?richiesta=8&codcom={codcom}&semestre={sem}&zo={urllib.parse.quote(zona, safe='')}"
        return fetch_json(q)

    def handle(t, res):
        codcom, zona = t
        for d in res:
            letter = d["DESCR_TIPOLOGIA"][:1].upper()
            conn.execute("INSERT OR REPLACE INTO avail VALUES (?,?,?,?,?)",
                         (codcom, sem, zona, letter, d["LINK_ZONA"]))
        conn.execute("INSERT OR REPLACE INTO avail_done VALUES (?,?,?)", (codcom, sem, zona))

    run_stage(conn, f"{sem} usi", todo, worker, handle, args)


def stage_quotes(conn, sem, comuni, args):
    ph = ",".join("?" * len(comuni))
    uses = [u for u in args.uses if u in USES]
    uph = ",".join("?" * len(uses))
    todo = conn.execute(
        f"""SELECT a.codcom, a.zona, a.uso, a.link_zona FROM avail a
            LEFT JOIN quotes_done q ON q.codcom=a.codcom AND q.sem=a.sem AND q.zona=a.zona AND q.uso=a.uso
            WHERE a.sem=? AND a.codcom IN ({ph}) AND a.uso IN ({uph}) AND q.zona IS NULL""",
        [sem, *comuni, *uses]).fetchall()

    def worker(t):
        codcom, zona, uso, link = t
        q = f"stampaomi.php?{codcom}/{link}/{sem}/{uso}/{urllib.parse.quote(zona, safe='')}"
        return parse_stampa(fetch(q)), link

    def handle(t, res):
        codcom, zona, uso, _ = t
        (meta, rows), link = res
        for r in rows:
            tip, stato, cmin, cmax, csup, lmin, lmax, lsup = r
            conn.execute(
                "INSERT INTO quotes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (codcom, sem, zona, link, uso, meta.get("Fascia"), meta.get("Zona"),
                 meta.get("Tipologia prevalente"), meta.get("Destinazione prevalente"),
                 tip.replace("*", "").strip(), stato.replace("*", "").strip(),
                 int("*" in "".join(r)), num(cmin), num(cmax), csup or None,
                 num(lmin), num(lmax), lsup or None))
        conn.execute("INSERT OR REPLACE INTO quotes_done VALUES (?,?,?,?)", (codcom, sem, zona, uso))

    run_stage(conn, f"{sem} quotazioni", [tuple(r) for r in todo], worker, handle, args)


def round_coords(c, nd=6):
    if isinstance(c, (int, float)):
        return round(c, nd)
    return [round_coords(x, nd) for x in c]


def stage_geom(conn, sem, comuni, args):
    done = {r[0] for r in conn.execute("SELECT codcom FROM geom_done WHERE sem=?", (sem,))}
    tasks = [c for c in comuni if c not in done]

    def worker(codcom):
        txt = fetch(f"zoneomi.php?richiesta=6&codcom={codcom}&semestre={sem}")
        if not txt.strip():
            return []
        try:
            d = json.loads(txt)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"geojson non valido: {txt[:80]!r}") from e
        return (d.get("dat") or {}).get("features", [])

    def handle(codcom, feats):
        for f in feats:
            zona = (f.get("properties") or {}).get("zona")
            g = f.get("geometry")
            if zona and g:
                g = {"type": g["type"], "coordinates": round_coords(g["coordinates"])}
                conn.execute("INSERT OR REPLACE INTO geom VALUES (?,?,?,?)",
                             (codcom, sem, zona, json.dumps(g, separators=(",", ":"))))
        conn.execute("INSERT OR REPLACE INTO geom_done VALUES (?,?)", (codcom, sem))

    run_stage(conn, f"{sem} perimetri", tasks, worker, handle, args)


# -------------------------------------------------------------------------- export
def export(conn, out):
    out.mkdir(parents=True, exist_ok=True)
    cur = conn.execute(
        """SELECT c.prov, q.codcom, c.nome, q.sem, q.zona, q.link_zona, z.fascia, q.fascia_desc,
                  q.zona_desc, q.uso, q.tipologia, q.stato, q.rettificato,
                  q.compr_min, q.compr_max, q.compr_sup, q.loc_min, q.loc_max, q.loc_sup,
                  q.tipologia_prevalente, q.destinazione_prevalente
           FROM quotes q JOIN comuni c ON c.codcom=q.codcom
           LEFT JOIN zone z ON z.codcom=q.codcom AND z.sem=q.sem AND z.zona=q.zona
           ORDER BY q.sem, c.prov, c.nome, q.zona, q.uso, q.tipologia, q.stato""")
    n = 0
    with open(out / "omi_lazio_quotazioni.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["provincia", "codcom_catastale", "comune", "anno", "semestre", "zona",
                    "link_zona", "fascia", "fascia_desc", "zona_desc", "uso", "tipologia",
                    "stato_conservativo", "rettificato", "compr_min_eur_mq", "compr_max_eur_mq",
                    "compr_superficie", "loc_min_eur_mq_mese", "loc_max_eur_mq_mese",
                    "loc_superficie", "tipologia_prevalente", "destinazione_prevalente"])
        for r in cur:
            r = list(r)
            sem = r[3]
            w.writerow([r[0], r[1], r[2], sem[:4], sem[4], *r[4:9], USES.get(r[9], r[9]), *r[10:]])
            n += 1
    log(f"export: {n} righe -> omi_lazio_quotazioni.csv")

    cur = conn.execute(
        """SELECT c.prov, q.codcom, c.nome, q.sem, q.uso, q.tipologia,
                  COUNT(DISTINCT q.zona) n_zone,
                  AVG(q.compr_min), AVG(q.compr_max), AVG((q.compr_min+q.compr_max)/2.0),
                  AVG(CASE WHEN q.loc_min IS NOT NULL AND q.loc_max IS NOT NULL
                           THEN (q.loc_min+q.loc_max)/2.0 END)
           FROM quotes q JOIN comuni c ON c.codcom=q.codcom
           WHERE q.compr_min IS NOT NULL AND q.compr_max IS NOT NULL
           GROUP BY c.prov, q.codcom, q.sem, q.uso, q.tipologia
           ORDER BY q.sem, c.prov, c.nome, q.uso, q.tipologia""")
    n = 0
    with open(out / "omi_lazio_comune_semestre.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["provincia", "codcom_catastale", "comune", "anno", "semestre", "uso", "tipologia",
                    "n_zone", "compr_min_media", "compr_max_media", "compr_medio",
                    "loc_medio_eur_mq_mese"])
        for r in cur:
            r = list(r)
            sem = r[3]
            w.writerow([r[0], r[1], r[2], sem[:4], sem[4], USES.get(r[4], r[4]), r[5], r[6],
                        *[None if v is None else round(v, 2) for v in r[7:]]])
            n += 1
    log(f"export: {n} righe -> omi_lazio_comune_semestre.csv (media NON pesata sulle zone)")

    with open(out / "omi_lazio_zone.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["codcom_catastale", "comune", "anno", "semestre", "zona", "link_zona", "fascia", "nome_zona"])
        for r in conn.execute(
                """SELECT z.codcom, c.nome, z.sem, z.zona, z.link_zona, z.fascia, z.nome_zona
                   FROM zone z JOIN comuni c ON c.codcom=z.codcom ORDER BY z.sem, c.nome, z.zona"""):
            w.writerow([r[0], r[1], r[2][:4], r[2][4], *r[3:]])

    sems = [r[0] for r in conn.execute("SELECT DISTINCT sem FROM geom ORDER BY sem")]
    for sem in sems:
        feats = []
        for codcom, nome, zona, geom, fascia, nome_zona in conn.execute(
                """SELECT g.codcom, c.nome, g.zona, g.geometry, z.fascia, z.nome_zona FROM geom g
                   JOIN comuni c ON c.codcom=g.codcom
                   LEFT JOIN zone z ON z.codcom=g.codcom AND z.sem=g.sem AND z.zona=g.zona
                   WHERE g.sem=?""", (sem,)):
            feats.append({"type": "Feature", "geometry": json.loads(geom),
                          "properties": {"codcom": codcom, "comune": nome, "zona": zona,
                                         "fascia": fascia, "nome_zona": nome_zona, "sem": sem}})
        with open(out / f"omi_lazio_zone_{sem}.geojson", "w", encoding="utf-8") as fh:
            json.dump({"type": "FeatureCollection", "features": feats}, fh, separators=(",", ":"))
        log(f"export: {len(feats)} perimetri -> omi_lazio_zone_{sem}.geojson")

    (out / "SOURCE.txt").write_text(
        "Fonte: Agenzia delle Entrate - OMI (Osservatorio del Mercato Immobiliare), servizio GEOPOI.\n"
        "Licenza: CC BY 4.0. Citare: «Agenzia delle Entrate – OMI».\n"
        "Valori in EUR/mq (compravendita) e EUR/mq/mese (locazione), intervalli min/max per zona OMI.\n"
        "Superficie: L = lorda, N = netta. Non sono prezzi di transazione.\n", encoding="utf-8")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"cartella output (default {DEFAULT_OUT})")
    ap.add_argument("--provinces", nargs="+", default=LAZIO, help="sigle province (default: Lazio)")
    ap.add_argument("--comuni", nargs="+", help="solo questi codici catastali (es. H501 E263)")
    ap.add_argument("--limit-comuni", type=int, help="solo i primi N comuni (prove)")
    ap.add_argument("--since", default=FIRST_SEM, help="primo semestre AAAAS, default 20061")
    ap.add_argument("--until", help="ultimo semestre AAAAS, default l'ultimo pubblicato")
    ap.add_argument("--uses", default="RCTP", help="R=residenziale C=commerciale T=terziaria P=produttiva")
    ap.add_argument("--geometry", choices=["none", "latest", "all"], default="latest",
                    help="perimetri zone (disponibili dal 2016): default solo l'ultimo semestre")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rps", type=float, default=6, help="richieste/secondo globali (0 = illimitato)")
    ap.add_argument("--max-consecutive-fail", type=int, default=25)
    ap.add_argument("--plan", action="store_true", help="conta zone e stima le richieste, poi esce")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()
    args.uses = list(args.uses.upper())

    global LIMITER
    LIMITER = Limiter(args.rps)
    args.out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(args.out / "omi.sqlite", timeout=60)
    conn.executescript(SCHEMA)

    if args.export_only:
        export(conn, args.out)
        return

    until = args.until or latest_semester()
    sems = semesters(args.since, until)
    log(f"semestri: {sems[-1]} .. {sems[0]} ({len(sems)}), province: {','.join(args.provinces)}")
    comuni_rows = stage_comuni(conn, args)
    codes = [r[1] for r in comuni_rows]
    log(f"comuni: {len(codes)}")

    if args.plan:
        stage_zone(conn, sems[0], codes, args)
        nz = conn.execute(f"SELECT COUNT(*) FROM zone WHERE sem=? AND codcom IN ({','.join('?' * len(codes))})",
                          [sems[0], *codes]).fetchone()[0]
        est_zone = len(codes) * len(sems)
        est_avail = nz * len(sems)
        est_q = int(est_avail * 2.4)
        tot = est_zone + est_avail + est_q
        log(f"zone nell'ultimo semestre: {nz}")
        log(f"stima richieste: {est_zone} (zone) + {est_avail} (usi) + ~{est_q} (valori) = ~{tot}")
        log(f"a {args.rps:g} req/s: ~{tot / max(args.rps, 0.1) / 3600:.1f} ore")
        return

    try:
        for i, sem in enumerate(sems):
            log(f"=== semestre {sem} ===")
            stage_zone(conn, sem, codes, args)
            if args.geometry == "all" or (args.geometry == "latest" and i == 0):
                if sem >= "20161":
                    stage_geom(conn, sem, codes, args)
            stage_avail(conn, sem, codes, args)
            stage_quotes(conn, sem, codes, args)
    except (KeyboardInterrupt, Abort) as e:
        log(f"interrotto: {e or 'Ctrl-C'} -- i dati gia' scaricati sono salvati, rilancia per riprendere")
        export(conn, args.out)
        sys.exit(1)
    export(conn, args.out)
    log("fatto")


if __name__ == "__main__":
    main()
