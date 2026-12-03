#!/usr/bin/env python3
"""
Indicatori territoriali per comune (e per zona OMI) del Lazio:
  - classificazione sismica (zona + distanza / numero di comuni per classe)
  - pericolosita' idraulica ISPRA 2020 (P3 elevata, P2 media, P1 bassa)
  - pericolosita' da frana PAI ISPRA 2024 (P4, P3, P2, P1, AA)
  - servizi essenziali da OSM (vedi scripts/extract_osm_lazio.py)

Per ogni unita' (comune o zona OMI) e per ogni classe/categoria:
  n_<x>        numero di poligoni / servizi che toccano l'unita'
  km_<x>       distanza in km dal punto di riferimento dell'unita' all'elemento piu' vicino
               (0 se il punto e' dentro un'area a rischio; i servizi fuori unita' contano)
  pct_<x>      (solo rischi) % della superficie dell'unita' coperta dalla classe
Punto di riferimento: il municipio OSM se cade nel comune, altrimenti un punto interno al poligono.
Per le zone OMI: un punto interno al poligono della zona.

Scrive:
  dataset/derived/lazio_comuni_indicatori.csv
  dataset/derived/lazio_zone_omi_indicatori.csv
  webapp/data/layers/*.geojson   (layer semplificati per la mappa)
  webapp/data/territorio.json    (indicatori compatti per la web app)

Uso:  .venv/bin/python scripts/build_territorio.py
"""
import csv
import glob
import json
import sqlite3
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "dataset"
DER = DS / "derived"
WEB = ROOT / "webapp" / "data"
LAYERS = WEB / "layers"
CRS = 32633                        # UTM 33N, metri
LAZIO_LL = (11.4, 40.7, 14.1, 42.9)
SIMPLIFY_WEB_M = 12

FLOOD = [("idro_P3", "HPH", "Idraulica elevata (P3)"),
         ("idro_P2", "MPH", "Idraulica media (P2)"),
         ("idro_P1", "LPH", "Idraulica bassa (P1)")]
FRANA = [("frana_P4", "Molto elevata P4", "Frana molto elevata (P4)"),
         ("frana_P3", "Elevata P3", "Frana elevata (P3)"),
         ("frana_P2", "Media P2", "Frana media (P2)"),
         ("frana_P1", "Moderata P1", "Frana moderata (P1)"),
         ("frana_AA", "Aree di Attenzione AA", "Frana – aree di attenzione")]
SISMA = ["1", "2A", "2B", "3A", "3B"]     # dalla piu' pericolosa


def log(t0, msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def bbox_in(crs):
    t = Transformer.from_crs(4326, crs, always_xy=True)
    xs, ys = zip(*[t.transform(x, y) for x in LAZIO_LL[::2] for y in LAZIO_LL[1::2]])
    return min(xs), min(ys), max(xs), max(ys)


def read_hazard(path, crs_native, layer=None, where=None):
    df = pyogrio.read_dataframe(path, layer=layer, bbox=bbox_in(crs_native), where=where)
    df = df.to_crs(CRS)
    df["geometry"] = shapely.make_valid(df.geometry.values)
    return df


def load_units():
    com = gpd.read_file(DER / "osm_comuni_lazio.geojson").to_crs(CRS)
    com["istat"] = com["istat"].astype(int)
    sis = pd.read_csv(DS / "classificazione_sismica_lazio_2025.csv", sep=";", encoding="utf-8-sig")
    sis = sis.rename(columns={"COD_ISTAT_COMUNE": "istat", "ZONA_SISMICA": "zona_sismica",
                              "SIGLA_PROV": "prov"})[["istat", "prov", "zona_sismica"]]
    sis["zona_sismica"] = sis["zona_sismica"].astype(str).str.strip().str.upper()
    com = com.merge(sis, on="istat", how="left")
    return com


def hazard_metrics(units, ref_pts, hz, name, unit_area):
    """n, pct, km per una classe di pericolosita'."""
    geoms = hz.geometry.values
    tree = shapely.STRtree(geoms)
    ug = units.geometry.values
    # numero di poligoni che toccano l'unita'
    ui, gi = tree.query(ug, predicate="intersects")
    n = np.bincount(ui, minlength=len(units))
    # superficie coperta: unione dei poligoni che toccano l'unita', intersecata con l'unita'
    pct = np.zeros(len(units))
    order = np.argsort(ui, kind="stable")
    ui_s, gi_s = ui[order], gi[order]
    bounds = np.searchsorted(ui_s, np.arange(len(units) + 1))
    for k in range(len(units)):
        idx = gi_s[bounds[k]:bounds[k + 1]]
        if len(idx):
            inter = shapely.intersection(shapely.union_all(geoms[idx]), ug[k])
            pct[k] = 100.0 * inter.area / unit_area[k]
    # distanza dal punto di riferimento
    _, d = tree.query_nearest(ref_pts, return_distance=True, all_matches=False)
    km = np.full(len(units), np.nan)
    pi, gj = _
    km[pi] = d / 1000.0
    return {f"n_{name}": n, f"pct_{name}": np.round(pct, 2), f"km_{name}": np.round(km, 3)}


def service_metrics(units, ref_pts, svc):
    out = {}
    ug = units.geometry.values
    for cat, sub in svc.groupby("categoria"):
        pts = sub.geometry.values
        tree = shapely.STRtree(pts)
        ui, _ = tree.query(ug, predicate="contains")
        out[f"n_{cat}"] = np.bincount(ui, minlength=len(units))
        (pi, _), d = tree.query_nearest(ref_pts, return_distance=True)
        km = np.full(len(units), np.nan)
        km[pi] = d / 1000.0
        out[f"km_{cat}"] = np.round(km, 3)
    return out


def seismic_metrics(com, ref_pts, radius_km=20):
    out = {}
    ug = com.geometry.values
    for cls in SISMA:
        # Roma e pochi altri hanno piu' classi per sottozona (es. "2A-3A-3B"): il comune conta per ognuna
        has = com["zona_sismica"].fillna("").str.split("-").apply(lambda xs: cls in xs)
        sel = com[has].geometry.values
        if not len(sel):
            continue
        tree = shapely.STRtree(sel)
        (pi, _), d = tree.query_nearest(ug, return_distance=True)   # distanza tra confini
        km = np.full(len(com), np.nan)
        km[pi] = d / 1000.0
        ui, _ = tree.query(shapely.buffer(ref_pts, radius_km * 1000), predicate="intersects")
        out[f"km_sisma_{cls}"] = np.round(km, 3)
        out[f"n_comuni_sisma_{cls}_{radius_km}km"] = np.bincount(ui, minlength=len(com))
    return out


def to_web_layer(gdf, path, props, tol=SIMPLIFY_WEB_M):
    g = gdf.copy()
    g["geometry"] = shapely.simplify(g.geometry.values, tol, preserve_topology=True)
    g = g[~g.geometry.is_empty]
    g = g.to_crs(4326)
    g["geometry"] = shapely.set_precision(g.geometry.values, 1e-5)
    g = g[~g.geometry.is_empty]
    g[props + ["geometry"]].to_file(path, driver="GeoJSON", COORDINATE_PRECISION=5)
    return path.stat().st_size / 1e6


def main():
    t0 = time.time()
    LAYERS.mkdir(parents=True, exist_ok=True)

    com = load_units()
    lazio = shapely.union_all(com.geometry.values)
    log(t0, f"comuni: {len(com)} (senza classe sismica: {com.zona_sismica.isna().sum()})")

    svc = pd.read_csv(DER / "osm_servizi_lazio.csv")
    svc = gpd.GeoDataFrame(svc, geometry=gpd.points_from_xy(svc.lon, svc.lat), crs=4326).to_crs(CRS)
    log(t0, f"servizi OSM: {len(svc)}")

    # punto di riferimento comune: municipio dentro il comune, altrimenti punto interno
    ref = com.geometry.representative_point().values.copy()
    th = svc[svc.categoria == "municipio"]
    j = gpd.sjoin(th, com[["istat", "geometry"]], predicate="within")
    # piu' municipi in un comune (sedi distaccate): quello col nome che contiene "Comune"/"Municipio" o il primo
    for istat, grp in j.groupby("istat"):
        k = com.index[com.istat == istat][0]
        ref[k] = grp.geometry.iloc[0]
    log(t0, f"punto di riferimento = municipio OSM per {j.istat.nunique()} comuni")

    # zone OMI (perimetri dell'ultimo semestre)
    con = sqlite3.connect(f"file:{DS / 'omi_lazio' / 'omi.sqlite'}?mode=ro", uri=True, timeout=60)
    gsem = con.execute("SELECT MAX(sem) FROM geom").fetchone()[0]
    zrows = con.execute("SELECT codcom, zona, geometry FROM geom WHERE sem=?", (gsem,)).fetchall()
    zon = gpd.GeoDataFrame(
        {"codcom": [r[0] for r in zrows], "zona": [r[1] for r in zrows]},
        geometry=[shapely.from_geojson(r[2]) for r in zrows], crs=4326).to_crs(CRS)
    zon["geometry"] = shapely.make_valid(zon.geometry.values)
    zon_ref = zon.geometry.representative_point().values
    log(t0, f"zone OMI ({gsem}): {len(zon)}")

    res_c = {"istat": com.istat.values, "nome": com.nome.values, "catasto": com.catasto.values,
             "prov": com.prov.values, "zona_sismica": com.zona_sismica.values,
             "area_km2": np.round(com.geometry.area.values / 1e6, 3)}
    res_z = {"codcom": zon.codcom.values, "zona": zon.zona.values,
             "area_km2": np.round(zon.geometry.area.values / 1e6, 4)}
    # la zona OMI eredita la classe sismica del suo comune
    cat2sis = dict(zip(com.catasto, com.zona_sismica))
    res_z["zona_sismica"] = [cat2sis.get(c) for c in zon.codcom]
    a_c, a_z = com.geometry.area.values, zon.geometry.area.values

    # classe piu' pericolosa presente nel comune (per comuni con sottozone)
    worst = com["zona_sismica"].fillna("").str.split("-").apply(
        lambda xs: min((x for x in xs if x in SISMA), key=SISMA.index, default=None))
    com["zona_sismica_max"] = worst.values
    res_c["zona_sismica_max"] = worst.values
    res_z["zona_sismica_max"] = [dict(zip(com.catasto, worst.values)).get(c) for c in zon.codcom]
    res_c.update(seismic_metrics(com, ref))
    log(t0, "sismica fatto")

    layer_meta = []
    # --- idraulica
    for key, prefix, label in FLOOD:
        shp = glob.glob(str(DS / "Mosaicatura_ISPRA_2020_aree_pericolosita_idraulica" / f"{prefix}_*.shp"))[0]
        hz = read_hazard(shp, 3035)
        hz = hz[shapely.intersects(hz.geometry.values, lazio)].reset_index(drop=True)
        res_c.update(hazard_metrics(com, ref, hz, key, a_c))
        res_z.update(hazard_metrics(zon, zon_ref, hz, key, a_z))
        hz["geometry"] = shapely.intersection(hz.geometry.values, lazio)
        mb = to_web_layer(hz, LAYERS / f"{key}.geojson", [])
        layer_meta.append({"id": key, "label": label, "group": "idraulica", "n": len(hz), "mb": round(mb, 2)})
        log(t0, f"{label}: {len(hz)} poligoni nel Lazio, layer {mb:.1f} MB")

    # --- frane
    gdb = str(DS / "Mosaicatura_ISPRA_2024_pericolosita_frana_PAI" / "Mosaicatura_ISPRA_2024_pericolosita_frana_PAI.gdb")
    fr_all = read_hazard(gdb, 32632)
    fr_all = fr_all[shapely.intersects(fr_all.geometry.values, lazio)].reset_index(drop=True)
    log(t0, f"frane nel Lazio: {len(fr_all)}")
    for key, val, label in FRANA:
        hz = fr_all[fr_all.per_fr_ita == val].reset_index(drop=True)
        if hz.empty:
            continue
        res_c.update(hazard_metrics(com, ref, hz, key, a_c))
        res_z.update(hazard_metrics(zon, zon_ref, hz, key, a_z))
        hz["geometry"] = shapely.intersection(hz.geometry.values, lazio)
        mb = to_web_layer(hz, LAYERS / f"{key}.geojson", [])
        layer_meta.append({"id": key, "label": label, "group": "frana", "n": len(hz), "mb": round(mb, 2)})
        log(t0, f"{label}: {len(hz)} poligoni, layer {mb:.1f} MB")

    # --- servizi
    res_c.update(service_metrics(com, ref, svc))
    res_z.update(service_metrics(zon, zon_ref, svc))
    log(t0, "servizi fatto")

    dc = pd.DataFrame(res_c).sort_values("istat")
    dz = pd.DataFrame(res_z).sort_values(["codcom", "zona"])
    dc.to_csv(DER / "lazio_comuni_indicatori.csv", index=False)
    dz.to_csv(DER / "lazio_zone_omi_indicatori.csv", index=False)
    log(t0, f"CSV: {len(dc)} comuni x {dc.shape[1]} colonne, {len(dz)} zone x {dz.shape[1]} colonne")

    # --- layer web: comuni con classe sismica, servizi, punti di riferimento
    props = ["istat", "catasto", "nome", "prov", "zona_sismica", "zona_sismica_max"]
    cw = com[props + ["geometry"]].copy()
    mb = to_web_layer(cw, LAYERS / "comuni.geojson", props, tol=25)
    layer_meta.append({"id": "comuni", "label": "Comuni – zona sismica", "group": "sismica", "n": len(cw), "mb": round(mb, 2)})
    sv = svc.to_crs(4326)
    cats = sorted(sv.categoria.unique())
    svc_json = {"cats": cats,
                "pts": [[cats.index(c), round(x, 5), round(y, 5), nm if isinstance(nm, str) else ""]
                        for c, x, y, nm in zip(sv.categoria, sv.geometry.x, sv.geometry.y, sv.nome)]}
    with open(LAYERS / "servizi.json", "w", encoding="utf-8") as fh:
        json.dump(svc_json, fh, separators=(",", ":"), ensure_ascii=False)

    def records(df, keycols):
        cols = [c for c in df.columns if c not in keycols]
        rows = {}
        for r in df.itertuples(index=False):
            d = r._asdict()
            k = "|".join(str(d[c]) for c in keycols)
            rows[k] = [None if (isinstance(d[c], float) and np.isnan(d[c])) else
                       (d[c].item() if hasattr(d[c], "item") else d[c]) for c in cols]
        return {"cols": cols, "rows": rows}

    terr = {"generated": time.strftime("%Y-%m-%d %H:%M"),
            "sources": {"sisma": "Regione Lazio – classificazione sismica 2025",
                        "idraulica": "ISPRA – Mosaicatura pericolosità idraulica 2020",
                        "frana": "ISPRA – Mosaicatura pericolosità frana PAI 2024",
                        "servizi": "© OpenStreetMap contributors (ODbL)"},
            "layers": layer_meta, "serviceCats": cats, "sisma": SISMA,
            "comuni": records(dc, ["catasto"]), "zone": records(dz, ["codcom", "zona"])}
    with open(WEB / "territorio.json", "w", encoding="utf-8") as fh:
        json.dump(terr, fh, separators=(",", ":"), ensure_ascii=False)
    log(t0, "web: territorio.json + layers/ scritti")
    for m in layer_meta:
        print(f"  {m['id']:10s} {m['n']:6d} {m['mb']:6.2f} MB")


if __name__ == "__main__":
    main()
