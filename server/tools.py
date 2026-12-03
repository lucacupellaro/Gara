"""
Tool di ricerca per l'assistente LLM: interrogano i dati reali del progetto
(omi.sqlite, indicatori territoriali, servizi OSM, cluster k=6) e restituiscono JSON compatti.

Ogni risultato contiene "fonte" cosi' l'LLM puo' citare da dove viene il numero (grounding).
Il tool mostra_sulla_mappa non legge dati: registra azioni che il browser esegue (zoom, layer...).
"""
import difflib
import json
import math
import sqlite3
import statistics
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "dataset" / "omi_lazio" / "omi.sqlite"
DER = ROOT / "dataset" / "derived"
WEB = ROOT / "webapp" / "data"

SRC_OMI = "Agenzia delle Entrate – OMI"
SRC_ISPRA_I = "ISPRA – pericolosità idraulica 2020"
SRC_ISPRA_F = "ISPRA – pericolosità frana PAI 2024"
SRC_SISMA = "Regione Lazio – classificazione sismica 2025"
SRC_OSM = "OpenStreetMap (ODbL)"
SISMA_ORDER = ["1", "2A", "2B", "3A", "3B"]          # dalla piu' pericolosa
PROV = {"RM": "Roma", "LT": "Latina", "FR": "Frosinone", "VT": "Viterbo", "RI": "Rieti"}
SVC_LABEL = {
    "ospedale": "ospedale", "pronto_soccorso": "ospedale con pronto soccorso", "clinica_medico": "clinica / medico",
    "farmacia": "farmacia", "defibrillatore": "defibrillatore", "scuola_infanzia": "scuola dell'infanzia / nido",
    "scuola": "scuola", "universita": "università", "stazione_treno": "stazione ferroviaria", "fermata_bus": "fermata bus",
    "supermercato": "supermercato", "alimentari": "alimentari", "polizia": "polizia / carabinieri",
    "vigili_fuoco": "vigili del fuoco", "municipio": "municipio", "ufficio_postale": "ufficio postale",
    "banca": "banca", "distributore": "distributore carburante",
}
HAZARD_LAYERS = ["idro_P3", "idro_P2", "idro_P1", "frana_P4", "frana_P3", "frana_P2", "frana_P1", "frana_AA"]


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " ".join(s.replace("'", " ").replace("-", " ").split())


def _r(v, d=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), d)


def _pos(v):
    return v if v is not None and v > 0 else None


def _mid(a, b):
    a, b = _pos(a), _pos(b)
    return (a + b) / 2 if a is not None and b is not None else None


class ToolError(Exception):
    pass


class Data:
    """Carica tutto una volta all'avvio del server."""

    def __init__(self):
        self.com = pd.read_csv(DER / "lazio_comuni_indicatori.csv")
        self.com["key"] = self.com["nome"].map(_norm)
        self.by_cat = self.com.set_index("catasto")
        # confini e punto di riferimento (municipio OSM se dentro il comune)
        g = json.load(open(DER / "osm_comuni_lazio.geojson", encoding="utf-8"))
        cats = [f["properties"]["catasto"] for f in g["features"]]
        geoms = [shapely.geometry.shape(f["geometry"]) for f in g["features"]]
        self.geom = dict(zip(cats, geoms))
        tree = shapely.STRtree(geoms)
        svc = pd.read_csv(DER / "osm_servizi_lazio.csv")
        pts = shapely.points(svc.lon.values, svc.lat.values)
        pi, gi = tree.query(pts, predicate="within")
        svc["catasto"] = None
        svc.loc[svc.index[pi], "catasto"] = [cats[i] for i in gi]
        self.svc = svc
        self.ref = {}
        th = svc[(svc.categoria == "municipio") & svc.catasto.notna()]
        for c, geom in self.geom.items():
            t = th[th.catasto == c]
            p = (t.lon.iloc[0], t.lat.iloc[0]) if len(t) else (geom.representative_point().x, geom.representative_point().y)
            self.ref[c] = p
        self.bounds = {c: [round(v, 5) for v in geom.bounds] for c, geom in self.geom.items()}
        # zone OMI: perimetri per lo zoom
        self.zone_bounds = {}
        zg = WEB / "zones.geojson"
        if zg.exists():
            for f in json.load(open(zg))["features"]:
                self.zone_bounds[f["properties"]["k"]] = [round(v, 5) for v in shapely.geometry.shape(f["geometry"]).bounds]
        # cluster k=6
        cz = WEB / "cluster_zone.json"
        self.cluster = json.load(open(cz)) if cz.exists() else None
        # previsioni (pipeline/build_previsioni.py): f[h-1] = [mediana, lo80, hi80, lo95, hi95]
        pv = WEB / "previsioni.json"
        self.prev = json.load(open(pv)) if pv.exists() else None
        # semestri completi
        con = self.db()
        sems = [r[0] for r in con.execute("SELECT DISTINCT sem FROM quotes ORDER BY sem")]
        self.complete = []
        for s in sems:
            need = con.execute("SELECT COUNT(*) FROM avail WHERE sem=?", (s,)).fetchone()[0]
            got = con.execute("SELECT COUNT(*) FROM quotes_done WHERE sem=?", (s,)).fetchone()[0]
            if need and got >= need:
                self.complete.append(s)
        self.sems = sems
        self.last = self.complete[-1] if self.complete else sems[-1]
        self.tipologie = [r[0] for r in con.execute("SELECT DISTINCT tipologia FROM quotes ORDER BY 1")]
        self.zone_names = {(c, z): n for c, z, n in con.execute(
            "SELECT codcom, zona, nome_zona FROM zone WHERE sem=(SELECT MAX(sem) FROM zone)")}
        self._price_cache = {}

    @staticmethod
    def db():
        return sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)

    # ---------------------------------------------------------------- risoluzione nomi
    def comune(self, q):
        if q is None or str(q).strip() == "":
            raise ToolError("specifica un comune")
        s = str(q).strip()
        if s.upper() in self.by_cat.index:
            return s.upper()
        k = _norm(s)
        hit = self.com[self.com.key == k]
        if len(hit):
            return hit.catasto.iloc[0]
        close = difflib.get_close_matches(k, self.com.key.tolist(), n=3, cutoff=0.75)
        if len(close) == 1 or (close and difflib.SequenceMatcher(None, k, close[0]).ratio() > 0.9):
            return self.com[self.com.key == close[0]].catasto.iloc[0]
        sugg = [self.com[self.com.key == c].nome.iloc[0] for c in close] or \
               self.com[self.com.key.str.contains(k[:5], regex=False)].nome.head(5).tolist()
        raise ToolError(f"comune '{q}' non trovato nel Lazio" + (f"; forse: {', '.join(sugg)}" if sugg else ""))

    def tipologia(self, t):
        if not t:
            return "Abitazioni civili"
        k = _norm(t)
        for x in self.tipologie:
            if _norm(x) == k:
                return x
        for x in self.tipologie:
            if k in _norm(x) or _norm(x).startswith(k[:6]):
                return x
        close = difflib.get_close_matches(k, [_norm(x) for x in self.tipologie], n=1, cutoff=0.5)
        if close:
            return next(x for x in self.tipologie if _norm(x) == close[0])
        raise ToolError(f"tipologia '{t}' sconosciuta; disponibili: {', '.join(self.tipologie)}")

    def sem(self, s):
        if not s:
            return self.last
        s = str(s).replace(" ", "").upper().replace("S", "")
        if len(s) == 5 and s in self.sems:
            return s
        raise ToolError(f"semestre '{s}' non disponibile; formato AAAAN (es. 20261), dal {self.sems[0]} al {self.sems[-1]}")

    def name(self, cat):
        r = self.by_cat.loc[cat]
        return f"{r['nome']} ({r['prov']})"

    # ---------------------------------------------------------------- prezzi
    def zone_rows(self, sem, tip, codcom=None):
        """Una riga per zona (stato prevalente se c'e'): {(codcom, zona): dict}."""
        con = self.db()
        q = """SELECT codcom, zona, stato, compr_min, compr_max, compr_sup, loc_min, loc_max, loc_sup, fascia_desc, zona_desc
               FROM quotes WHERE sem=? AND tipologia=?""" + (" AND codcom=?" if codcom else "")
        out = {}
        for r in con.execute(q, (sem, tip, codcom) if codcom else (sem, tip)):
            key = (r[0], r[1])
            prev = (r[2] or "").strip().isupper()
            if key in out and not (prev and not out[key]["prevalente"]):
                continue
            out[key] = {"codcom": r[0], "zona": r[1], "stato": (r[2] or "").strip().capitalize(), "prevalente": prev,
                        "vendita_min": _pos(r[3]), "vendita_max": _pos(r[4]), "vendita": _mid(r[3], r[4]), "sup": r[5],
                        "affitto_min": _pos(r[6]), "affitto_max": _pos(r[7]), "affitto": _mid(r[6], r[7]),
                        "fascia": r[9], "zona_desc": r[10]}
        return out

    def comune_prices(self, sem, tip):
        key = (sem, tip)
        if key not in self._price_cache:
            rows = self.zone_rows(sem, tip)
            by = {}
            for (c, _), r in rows.items():
                by.setdefault(c, {"v": [], "a": []})
                if r["vendita"]:
                    by[c]["v"].append(r["vendita"])
                if r["affitto"]:
                    by[c]["a"].append(r["affitto"])
            self._price_cache[key] = {c: {"vendita": statistics.median(d["v"]) if d["v"] else None,
                                          "affitto": statistics.median(d["a"]) if d["a"] else None,
                                          "zone": len(d["v"])} for c, d in by.items()}
        return self._price_cache[key]

    def base_sem(self, anni):
        i = self.sems.index(self.last) - 2 * int(anni)
        return self.sems[max(i, 0)]


D = None


def data():
    global D
    if D is None:
        D = Data()
    return D


# ==================================================================== tool implementations
def trova_comune(nome):
    d = data()
    k = _norm(nome)
    m = d.com[d.com.key.str.contains(k, regex=False)]
    if m.empty:
        close = difflib.get_close_matches(k, d.com.key.tolist(), n=5, cutoff=0.6)
        m = d.com[d.com.key.isin(close)]
    return {"risultati": [{"comune": r.nome, "provincia": r.prov, "codice_catastale": r.catasto, "istat": int(r.istat)}
                          for r in m.head(10).itertuples()], "fonte": "ISTAT/OSM confini comunali"}


def prezzi_comune(comune, tipologia=None, semestre=None):
    d = data()
    c, tip, sem = d.comune(comune), d.tipologia(tipologia), d.sem(semestre)
    rows = sorted(d.zone_rows(sem, tip, c).values(), key=lambda r: r["zona"])
    zone = [{"zona": r["zona"], "nome_zona": d.zone_names.get((c, r["zona"]), r["zona_desc"]), "fascia": r["fascia"],
             "stato": r["stato"], "vendita_eur_m2": [_r(r["vendita_min"], 0), _r(r["vendita_max"], 0)],
             "affitto_eur_m2_mese": [_r(r["affitto_min"], 2), _r(r["affitto_max"], 2)]} for r in rows]
    v = [r["vendita"] for r in rows if r["vendita"]]
    a = [r["affitto"] for r in rows if r["affitto"]]
    return {"comune": d.name(c), "tipologia": tip, "semestre": sem,
            "mediana_vendita_eur_m2": _r(statistics.median(v), 0) if v else None,
            "mediana_affitto_eur_m2_mese": _r(statistics.median(a), 2) if a else None,
            "zone": zone[:40], "zone_totali": len(zone),
            "nota": "valori OMI min-max per zona; mediana = mediana dei valori medi delle zone. Non sono prezzi di compravendita.",
            "fonte": SRC_OMI}


def storico_prezzi(comune, zona=None, tipologia=None):
    d = data()
    c, tip = d.comune(comune), d.tipologia(tipologia)
    serie = []
    for s in d.sems:
        rows = d.zone_rows(s, tip, c)
        if zona:
            r = rows.get((c, zona.upper()))
            v, a = (r["vendita"], r["affitto"]) if r else (None, None)
        else:
            vs = [r["vendita"] for r in rows.values() if r["vendita"]]
            as_ = [r["affitto"] for r in rows.values() if r["affitto"]]
            v = statistics.median(vs) if vs else None
            a = statistics.median(as_) if as_ else None
        if v or a:
            serie.append({"semestre": s, "vendita": _r(v, 0), "affitto": _r(a, 2), "completo": s in d.complete})
    var = None
    if len(serie) >= 2 and serie[0]["vendita"] and serie[-1]["vendita"]:
        var = _r((serie[-1]["vendita"] / serie[0]["vendita"] - 1) * 100)
    return {"comune": d.name(c), "zona": zona, "tipologia": tip, "serie": serie,
            "variazione_vendita_pct_periodo": var, "fonte": SRC_OMI}


def classifica_prezzi(tipologia=None, metrica="vendita", ordine="desc", provincia=None, livello="comune", limite=10, anni=5):
    d = data()
    tip = d.tipologia(tipologia)
    limite = max(1, min(int(limite or 10), 50))
    if metrica not in ("vendita", "affitto", "rendimento", "variazione"):
        raise ToolError("metrica: vendita | affitto | rendimento | variazione")
    items = []
    if livello == "zona":
        cur = d.zone_rows(d.last, tip)
        base = d.zone_rows(d.base_sem(anni), tip) if metrica == "variazione" else {}
        for k, r in cur.items():
            items.append((r["codcom"], k[1], r, base.get(k)))
    else:
        cur = d.comune_prices(d.last, tip)
        base = d.comune_prices(d.base_sem(anni), tip) if metrica == "variazione" else {}
        for c, r in cur.items():
            items.append((c, None, r, base.get(c)))
    out = []
    for c, z, r, b in items:
        if c not in d.by_cat.index or (provincia and d.by_cat.loc[c, "prov"] != provincia.upper()):
            continue
        if metrica == "vendita":
            v = r["vendita"]
        elif metrica == "affitto":
            v = r["affitto"]
        elif metrica == "rendimento":
            v = r["affitto"] * 12 / r["vendita"] * 100 if r["affitto"] and r["vendita"] else None
        else:
            v = (r["vendita"] / b["vendita"] - 1) * 100 if b and b.get("vendita") and r["vendita"] else None
        if v is None:
            continue
        e = {"comune": d.name(c), "valore": _r(v, 2 if metrica != "vendita" else 0)}
        if z:
            e["zona"] = z
            e["nome_zona"] = d.zone_names.get((c, z), "")
        out.append(e)
    out.sort(key=lambda e: e["valore"], reverse=(ordine != "asc"))
    unit = {"vendita": "€/m²", "affitto": "€/m²/mese", "rendimento": "% lordo annuo",
            "variazione": f"% variazione vendita {d.base_sem(anni)}→{d.last}"}[metrica]
    return {"tipologia": tip, "semestre": d.last, "metrica": metrica, "unita": unit, "livello": livello,
            "provincia": provincia, "classifica": out[:limite], "totale": len(out), "fonte": SRC_OMI}


def _hazard_block(row):
    return {
        "zona_sismica": row["zona_sismica"], "zona_sismica_piu_alta": row["zona_sismica_max"],
        "km_da_comune_in_zona_sismica_1": _r(row["km_sisma_1"]),
        "alluvione": {cls: {"pct_superficie": _r(row[f"pct_idro_{cls}"], 2), "km_area_piu_vicina": _r(row[f"km_idro_{cls}"], 2),
                            "n_aree": int(row[f"n_idro_{cls}"])} for cls in ["P3", "P2", "P1"]},
        "frana": {cls: {"pct_superficie": _r(row[f"pct_frana_{cls}"], 2), "km_area_piu_vicina": _r(row[f"km_frana_{cls}"], 2),
                        "n_aree": int(row[f"n_frana_{cls}"])} for cls in ["P4", "P3", "P2", "P1", "AA"]},
    }


def rischi_comune(comune):
    d = data()
    c = d.comune(comune)
    row = d.by_cat.loc[c]
    return {"comune": d.name(c), **_hazard_block(row),
            "legenda": "sismica: 1 = pericolosità più alta, 3B = più bassa. Alluvione P3 = elevata, P1 = bassa. "
                       "Frana P4 = molto elevata, AA = aree di attenzione. Distanze dal municipio; 0 = il municipio è dentro l'area.",
            "fonte": [SRC_SISMA, SRC_ISPRA_I, SRC_ISPRA_F]}


def classifica_rischio(tipo, ordine="desc", provincia=None, limite=10):
    d = data()
    limite = max(1, min(int(limite or 10), 50))
    df = d.com.copy()
    if provincia:
        df = df[df.prov == provincia.upper()]
    if tipo == "frana":
        df["valore"] = df.pct_frana_P4 + df.pct_frana_P3
        unit, src = "% superficie in frana P4+P3", SRC_ISPRA_F
    elif tipo == "alluvione":
        df["valore"] = df.pct_idro_P3
        unit, src = "% superficie in alluvione P3 (elevata)", SRC_ISPRA_I
    elif tipo == "sisma":
        df["valore"] = df.zona_sismica_max.map(lambda z: 5 - SISMA_ORDER.index(z) if z in SISMA_ORDER else None)
        unit, src = "classe sismica (5 = zona 1, 1 = zona 3B)", SRC_SISMA
    else:
        raise ToolError("tipo: frana | alluvione | sisma")
    df = df.sort_values(["valore", "area_km2"], ascending=[ordine == "asc", False])
    out = [{"comune": f"{r.nome} ({r.prov})", "valore": _r(r.valore, 2),
            **({"zona_sismica": r.zona_sismica} if tipo == "sisma" else {})} for r in df.head(limite).itertuples()]
    return {"tipo": tipo, "unita": unit, "classifica": out, "fonte": src}


def servizi_comune(comune, categoria=None):
    d = data()
    c = d.comune(comune)
    row = d.by_cat.loc[c]
    res = {"comune": d.name(c), "fonte": SRC_OSM,
           "nota": "conteggi = servizi mappati in OSM dentro il comune; distanze dal municipio al più vicino (anche fuori comune)."}
    if categoria:
        cat = _svc_cat(categoria)
        sub = d.svc[(d.svc.catasto == c) & (d.svc.categoria == cat)]
        res.update({"categoria": SVC_LABEL[cat], "numero": int(row.get(f"n_{cat}", len(sub))),
                    "km_piu_vicino": _r(row.get(f"km_{cat}"), 2),
                    "elenco": [{"nome": n if isinstance(n, str) else "(senza nome)", "lat": la, "lon": lo}
                               for n, la, lo in zip(sub.nome.head(30), sub.lat.head(30), sub.lon.head(30))]})
    else:
        res["servizi"] = {SVC_LABEL[k]: {"numero": int(row[f"n_{k}"]), "km_piu_vicino": _r(row[f"km_{k}"], 2)}
                          for k in SVC_LABEL if f"n_{k}" in row and k != "municipio"}
    return res


def _svc_cat(q):
    k = _norm(q).replace(" ", "_")
    if k in SVC_LABEL:
        return k
    alias = {"ospedali": "ospedale", "pronto_soccorso": "pronto_soccorso", "ps": "pronto_soccorso", "medico": "clinica_medico",
             "clinica": "clinica_medico", "farmacie": "farmacia", "scuole": "scuola", "asilo": "scuola_infanzia", "nido": "scuola_infanzia",
             "stazione": "stazione_treno", "treno": "stazione_treno", "bus": "fermata_bus", "autobus": "fermata_bus",
             "supermercati": "supermercato", "posta": "ufficio_postale", "carabinieri": "polizia", "pompieri": "vigili_fuoco",
             "benzinaio": "distributore", "universita": "universita", "banche": "banca", "defibrillatori": "defibrillatore"}
    for a, v in alias.items():
        if a in k:
            return v
    close = difflib.get_close_matches(k, list(SVC_LABEL), n=1, cutoff=0.5)
    if close:
        return close[0]
    raise ToolError(f"categoria '{q}' sconosciuta; disponibili: {', '.join(SVC_LABEL)}")


def servizi_vicini(categoria, comune=None, lat=None, lon=None, limite=5):
    d = data()
    cat = _svc_cat(categoria)
    if lat is not None and lon is not None:
        lo0, la0, where = float(lon), float(lat), f"punto {lat}, {lon}"
    else:
        c = d.comune(comune)
        lo0, la0 = d.ref[c]
        where = f"municipio di {d.name(c)}"
    sub = d.svc[d.svc.categoria == cat]
    la, lo = np.radians(sub.lat.values), np.radians(sub.lon.values)
    a = np.sin((la - math.radians(la0)) / 2) ** 2 + np.cos(la) * math.cos(math.radians(la0)) * np.sin((lo - math.radians(lo0)) / 2) ** 2
    km = 2 * 6371 * np.arcsin(np.sqrt(a))
    idx = np.argsort(km)[:max(1, min(int(limite or 5), 20))]
    out = []
    for i in idx:
        r = sub.iloc[i]
        out.append({"nome": r.nome if isinstance(r.nome, str) else "(senza nome)", "km_linea_aria": _r(km[i], 2),
                    "comune": d.name(r.catasto) if isinstance(r.catasto, str) else "fuori Lazio", "lat": r.lat, "lon": r.lon})
    return {"categoria": SVC_LABEL[cat], "da": where, "risultati": out,
            "nota": "distanze in linea d'aria", "fonte": SRC_OSM}


def cerca_comuni(prezzo_max=None, prezzo_min=None, tipologia=None, provincia=None, zona_sismica_minima=None,
                 max_pct_frana=None, max_pct_alluvione=None, max_km_ospedale=None, max_km_pronto_soccorso=None,
                 max_km_scuola=None, max_km_stazione=None, max_km_supermercato=None, max_km_farmacia=None,
                 ordina_per="prezzo", limite=15):
    """Ricerca multi-criterio sui comuni."""
    d = data()
    tip = d.tipologia(tipologia)
    pr = d.comune_prices(d.last, tip)
    df = d.com.copy()
    df["prezzo"] = df.catasto.map(lambda c: pr.get(c, {}).get("vendita"))
    df["frana"] = df.pct_frana_P4 + df.pct_frana_P3
    crit = []
    if provincia:
        df = df[df.prov == provincia.upper()]; crit.append(f"provincia {provincia.upper()}")
    if prezzo_max is not None:
        df = df[df.prezzo <= float(prezzo_max)]; crit.append(f"prezzo ≤ {prezzo_max} €/m²")
    if prezzo_min is not None:
        df = df[df.prezzo >= float(prezzo_min)]; crit.append(f"prezzo ≥ {prezzo_min} €/m²")
    if zona_sismica_minima:
        z = str(zona_sismica_minima).upper()
        if z not in SISMA_ORDER:
            raise ToolError("zona_sismica_minima: 1 | 2A | 2B | 3A | 3B (il comune non deve essere più pericoloso di questa)")
        df = df[df.zona_sismica_max.map(lambda x: x in SISMA_ORDER and SISMA_ORDER.index(x) >= SISMA_ORDER.index(z))]
        crit.append(f"sismicità non oltre la zona {z}")
    for arg, col, lab in [(max_pct_frana, "frana", "% frana P4+P3"), (max_pct_alluvione, "pct_idro_P3", "% alluvione P3"),
                          (max_km_ospedale, "km_ospedale", "km ospedale"), (max_km_pronto_soccorso, "km_pronto_soccorso", "km pronto soccorso"),
                          (max_km_scuola, "km_scuola", "km scuola"), (max_km_stazione, "km_stazione_treno", "km stazione"),
                          (max_km_supermercato, "km_supermercato", "km supermercato"), (max_km_farmacia, "km_farmacia", "km farmacia")]:
        if arg is not None:
            df = df[df[col] <= float(arg)]; crit.append(f"{lab} ≤ {arg}")
    sort = {"prezzo": ("prezzo", True), "prezzo_desc": ("prezzo", False), "ospedale": ("km_ospedale", True),
            "frana": ("frana", True), "alluvione": ("pct_idro_P3", True), "stazione": ("km_stazione_treno", True)}.get(ordina_per, ("prezzo", True))
    df = df.sort_values(sort[0], ascending=sort[1], na_position="last")
    limite = max(1, min(int(limite or 15), 50))
    out = [{"comune": f"{r.nome} ({r.prov})", "codice": r.catasto, "prezzo_eur_m2": _r(r.prezzo, 0), "zona_sismica": r.zona_sismica,
            "pct_frana_P4P3": _r(r.frana, 2), "pct_alluvione_P3": _r(r.pct_idro_P3, 2), "km_ospedale": _r(r.km_ospedale, 1),
            "km_pronto_soccorso": _r(r.km_pronto_soccorso, 1), "km_stazione": _r(r.km_stazione_treno, 1),
            "km_scuola": _r(r.km_scuola, 1)} for r in df.head(limite).itertuples()]
    return {"criteri": crit or ["nessuno"], "tipologia_prezzo": tip, "semestre": d.last, "trovati": len(df),
            "risultati": out, "fonte": [SRC_OMI, SRC_ISPRA_I, SRC_ISPRA_F, SRC_SISMA, SRC_OSM]}


def cluster(comune=None, zona=None, id=None):
    d = data()
    cl = d.cluster
    if not cl:
        raise ToolError("cluster non generati (make cluster)")
    def prof(p):
        return {"cluster": p["id"] + 1, "etichetta": p["label"], "n_zone": p["n"],
                "mediane": {k: _r(v, 2) for k, v in p["mediane"].items() if v is not None}}
    if comune:
        c = d.comune(comune)
        keys = [k for k in cl["assign"] if k.startswith(c + "|") and (not zona or k == f"{c}|{zona.upper()}")]
        if not keys:
            raise ToolError("nessuna zona clusterizzata per questo comune/zona")
        zs = [{"zona": k.split("|")[1], "nome_zona": d.zone_names.get((c, k.split("|")[1]), ""),
               "cluster": cl["assign"][k][0] + 1 if cl["assign"][k][0] >= 0 else None} for k in keys]
        used = sorted({z["cluster"] for z in zs if z["cluster"]})
        return {"comune": d.name(c), "zone": zs[:60], "cluster_presenti": [prof(cl["clusters"][u - 1]) for u in used],
                "fonte": "k-means su prezzi OMI + rischi ISPRA/sismica + servizi OSM (k=6)"}
    if id is not None:
        return prof(cl["clusters"][int(id) - 1])
    return {"k": cl["k"], "cluster": [prof(p) for p in cl["clusters"]],
            "metodo": "k-means su 3 blocchi di uguale peso: prezzi (livello, rendimento, crescita 5 anni), "
                      "rischi (alluvione, frana, sisma), servizi (distanze); unità = zone OMI"}


def _prev_entry(pv, series, anni):
    h = max(1, min(int(anni or 1), len(pv["futuri"]) // 2)) * 2
    last = next((v for v in reversed(series["s"]) if v), None)
    f = series["f"][h - 1]
    return h, last, f


def previsione_prezzi(comune, zona=None, anni=1):
    d = data()
    pv = d.prev
    if not pv:
        raise ToolError("previsioni non generate (make previsioni)")
    c = d.comune(comune)
    if zona:
        key = f"{c}|{zona.upper()}"
        series = pv["zone"].get(key)
        if not series:
            raise ToolError(f"nessuna previsione per la zona {zona} di {d.name(c)}")
    else:
        series = pv["comuni"].get(c)
        if not series:
            raise ToolError(f"nessuna previsione per {d.name(c)}")
    h, last, f = _prev_entry(pv, series, anni)
    bt = next((r for r in pv.get("backtest", {}).get("risultati", []) if r["h"] == h), None)
    return {"comune": d.name(c), "zona": zona, "tipologia": pv["tipologia"],
            "ultimo_valore_eur_m2": last, "ultimo_semestre": pv["semestri"][-1],
            "previsto_semestre": pv["futuri"][h - 1], "anni": h // 2,
            "previsione_eur_m2": f[0], "variazione_pct": _r((f[0] / last - 1) * 100) if last else None,
            "banda_80": [f[1], f[2]], "banda_95": [f[3], f[4]],
            "traiettoria": [{"semestre": pv["futuri"][i], "mediana": x[0]} for i, x in enumerate(series["f"][:h])],
            "affidabilita_backtest": ({"errore_medio_pct": bt["mape"], "copertura_banda_80_pct": bt["copertura80"]} if bt else None),
            "modello": pv["modello"], "fonte": f"{SRC_OMI}; previsione del modello del progetto (non un dato ufficiale)"}


def classifica_previsioni(anni=1, ordine="desc", provincia=None, livello="comune", limite=10):
    d = data()
    pv = d.prev
    if not pv:
        raise ToolError("previsioni non generate (make previsioni)")
    out = []
    for key, series in pv["zone" if livello == "zona" else "comuni"].items():
        c = key.split("|")[0]
        if c not in d.by_cat.index or (provincia and d.by_cat.loc[c, "prov"] != provincia.upper()):
            continue
        h, last, f = _prev_entry(pv, series, anni)
        if not last:
            continue
        e = {"comune": d.name(c), "oggi_eur_m2": last, "previsto_eur_m2": f[0], "variazione_pct": _r((f[0] / last - 1) * 100),
             "banda_80": [f[1], f[2]]}
        if livello == "zona":
            e["zona"] = key.split("|")[1]
        out.append(e)
    out.sort(key=lambda e: e["variazione_pct"], reverse=(ordine != "asc"))
    return {"anni": int(anni or 1), "tipologia": pv["tipologia"], "livello": livello, "classifica": out[:max(1, min(int(limite or 10), 50))],
            "fonte": f"{SRC_OMI}; previsione del modello del progetto"}


def mostra_sulla_mappa(comuni=None, zone=None, servizi=None, rischi=None, modalita=None, _actions=None):
    """Registra azioni per il browser; i nomi vengono risolti qui."""
    d = data()
    acts = _actions if _actions is not None else []
    done = []
    if comuni:
        cats = [d.comune(c) for c in comuni][:30]
        acts.append({"type": "comuni", "codes": cats, "bounds": _union([d.bounds[c] for c in cats])})
        done.append(f"evidenziati {len(cats)} comuni")
    if zone:
        keys = []
        for z in zone[:30]:
            if "|" in str(z):
                c, zz = str(z).split("|", 1)
            else:
                parts = str(z).rsplit(" ", 1)
                if len(parts) != 2:
                    raise ToolError("zone nel formato 'Comune ZONA' (es. 'Roma B12') o 'H501|B12'")
                c, zz = parts
            keys.append(f"{d.comune(c)}|{zz.upper()}")
        b = [d.zone_bounds[k] for k in keys if k in d.zone_bounds]
        acts.append({"type": "zone", "keys": keys, "bounds": _union(b) if b else None})
        done.append(f"evidenziate {len(keys)} zone")
    if servizi:
        cats = [_svc_cat(s) for s in servizi]
        acts.append({"type": "servizi", "cats": cats})
        done.append("servizi accesi: " + ", ".join(SVC_LABEL[c] for c in cats))
    if rischi:
        bad = [r for r in rischi if r not in HAZARD_LAYERS]
        if bad:
            raise ToolError(f"layer rischio sconosciuti {bad}; disponibili {HAZARD_LAYERS}")
        acts.append({"type": "rischi", "ids": list(rischi)})
        done.append("layer rischio accesi: " + ", ".join(rischi))
    if modalita:
        if modalita not in ("zone", "cluster_zone", "comune", "none"):
            raise ToolError("modalita: zone | cluster_zone | comune | none")
        acts.append({"type": "mode", "mode": modalita})
        done.append(f"mappa in modalità {modalita}")
    return {"ok": True, "fatto": done}


def _union(bs):
    bs = [b for b in bs if b]
    if not bs:
        return None
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


# ==================================================================== schemas (formato OpenAI / DeepSeek / Ollama)
def _fn(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}


S = {"type": "string"}
N = {"type": "number"}
I = {"type": "integer"}
PROV_P = {"type": "string", "enum": list(PROV), "description": "sigla provincia"}
TIP_P = {"type": "string", "description": "tipologia OMI, es. 'Abitazioni civili' (default), 'Ville e Villini', 'Box', 'Negozi', 'Uffici', 'Capannoni industriali', 'Capannoni tipici', 'Laboratori', 'Magazzini'"}
CAT_P = {"type": "string", "enum": list(SVC_LABEL), "description": "categoria di servizio"}

SCHEMAS = [
    _fn("trova_comune", "Cerca comuni del Lazio per nome (anche parziale). Usalo se non sei sicuro del nome.", {"nome": S}, ["nome"]),
    _fn("prezzi_comune", "Quotazioni OMI (vendita €/m² e affitto €/m²/mese, min-max) per tutte le zone di un comune, con mediana comunale.",
        {"comune": S, "tipologia": TIP_P, "semestre": {"type": "string", "description": "AAAAN, es. 20261; default ultimo completo"}}, ["comune"]),
    _fn("storico_prezzi", "Serie storica semestrale dei prezzi di un comune (mediana delle zone) o di una zona OMI.",
        {"comune": S, "zona": {"type": "string", "description": "codice zona OMI, es. B1, C3, D10"}, "tipologia": TIP_P}, ["comune"]),
    _fn("classifica_prezzi", "Classifica di comuni o zone OMI per prezzo di vendita, affitto, rendimento lordo o variazione di prezzo negli ultimi N anni.",
        {"tipologia": TIP_P, "metrica": {"type": "string", "enum": ["vendita", "affitto", "rendimento", "variazione"]},
         "ordine": {"type": "string", "enum": ["desc", "asc"]}, "provincia": PROV_P,
         "livello": {"type": "string", "enum": ["comune", "zona"]}, "limite": I, "anni": I}),
    _fn("rischi_comune", "Rischi naturali di un comune: zona sismica, % superficie e distanza da aree di pericolosità idraulica (alluvione) e da frana.",
        {"comune": S}, ["comune"]),
    _fn("classifica_rischio", "Classifica dei comuni per rischio frana, alluvione o sismicità.",
        {"tipo": {"type": "string", "enum": ["frana", "alluvione", "sisma"]}, "ordine": {"type": "string", "enum": ["desc", "asc"]},
         "provincia": PROV_P, "limite": I}, ["tipo"]),
    _fn("servizi_comune", "Servizi essenziali di un comune (OSM): numero e distanza dal più vicino per ogni categoria; con 'categoria' restituisce anche l'elenco con i nomi.",
        {"comune": S, "categoria": CAT_P}, ["comune"]),
    _fn("servizi_vicini", "I servizi di una categoria più vicini a un comune (dal municipio) o a un punto lat/lon, con distanza.",
        {"categoria": CAT_P, "comune": S, "lat": N, "lon": N, "limite": I}, ["categoria"]),
    _fn("cerca_comuni", "Ricerca multi-criterio di comuni: fascia di prezzo, provincia, sismicità massima, rischio frana/alluvione massimo, distanza massima da servizi.",
        {"prezzo_max": N, "prezzo_min": N, "tipologia": TIP_P, "provincia": PROV_P,
         "zona_sismica_minima": {"type": "string", "enum": SISMA_ORDER, "description": "il comune non deve essere più pericoloso di questa classe (es. '3A' esclude 1, 2A, 2B)"},
         "max_pct_frana": N, "max_pct_alluvione": N, "max_km_ospedale": N, "max_km_pronto_soccorso": N, "max_km_scuola": N,
         "max_km_stazione": N, "max_km_supermercato": N, "max_km_farmacia": N,
         "ordina_per": {"type": "string", "enum": ["prezzo", "prezzo_desc", "ospedale", "frana", "alluvione", "stazione"]}, "limite": I}),
    _fn("cluster", "Cluster (k=6) delle zone OMI per prezzi+rischi+servizi: senza argomenti descrive tutti i cluster; con 'comune' (ed eventualmente 'zona') dice a quale cluster appartengono le zone; con 'id' descrive un cluster.",
        {"comune": S, "zona": S, "id": I}),
    _fn("previsione_prezzi", "Previsione del prezzo di vendita al m² (abitazioni civili) a 1-5 anni per un comune o una zona OMI, con bande di incertezza 80%/95% e affidabilità misurata.",
        {"comune": S, "zona": S, "anni": {"type": "integer", "minimum": 1, "maximum": 5}}, ["comune"]),
    _fn("classifica_previsioni", "Classifica di comuni o zone OMI per variazione di prezzo prevista a 1-5 anni (dove si prevede che salga o scenda di più).",
        {"anni": {"type": "integer", "minimum": 1, "maximum": 5}, "ordine": {"type": "string", "enum": ["desc", "asc"]},
         "provincia": PROV_P, "livello": {"type": "string", "enum": ["comune", "zona"]}, "limite": I}),
    _fn("mostra_sulla_mappa", "Muove e aggiorna la mappa del sito: evidenzia e inquadra comuni o zone, accende layer di servizi o di rischio, cambia modalità di colorazione. Usalo quando la risposta riguarda luoghi.",
        {"comuni": {"type": "array", "items": S, "description": "nomi dei comuni"},
         "zone": {"type": "array", "items": S, "description": "zone OMI come 'Comune ZONA', es. 'Roma B12'"},
         "servizi": {"type": "array", "items": CAT_P},
         "rischi": {"type": "array", "items": {"type": "string", "enum": HAZARD_LAYERS}},
         "modalita": {"type": "string", "enum": ["zone", "cluster_zone", "comune", "none"]}}),
]

FUNCS = {"trova_comune": trova_comune, "prezzi_comune": prezzi_comune, "storico_prezzi": storico_prezzi,
         "classifica_prezzi": classifica_prezzi, "rischi_comune": rischi_comune, "classifica_rischio": classifica_rischio,
         "servizi_comune": servizi_comune, "servizi_vicini": servizi_vicini, "cerca_comuni": cerca_comuni,
         "cluster": cluster, "previsione_prezzi": previsione_prezzi, "classifica_previsioni": classifica_previsioni,
         "mostra_sulla_mappa": mostra_sulla_mappa}


def run_tool(name, args, actions):
    f = FUNCS.get(name)
    if not f:
        return {"errore": f"tool sconosciuto {name}"}
    args = {k: v for k, v in (args or {}).items() if v is not None and v != ""}
    try:
        if name == "mostra_sulla_mappa":
            return f(**args, _actions=actions)
        return f(**args)
    except ToolError as e:
        return {"errore": str(e)}
    except TypeError as e:
        return {"errore": f"argomenti non validi: {e}"}
