#!/usr/bin/env python3
"""
Estrae da un estratto OSM (.osm.pbf) i confini comunali del Lazio e i servizi essenziali.

Scrive in dataset/derived/:
  osm_comuni_lazio.geojson   confini comunali (admin_level=8, ref:ISTAT 056-060), EPSG:4326
  osm_servizi_lazio.csv      un punto per servizio (nodi + centroidi di aree), con un margine
                             attorno al Lazio, cosi' le distanze dei comuni di confine
                             vedono anche i servizi appena fuori regione

Uso:
  .venv/bin/python scripts/extract_osm_lazio.py                       # usa dataset/italy-*.osm.pbf (o centro-*)
  .venv/bin/python scripts/extract_osm_lazio.py --pbf dataset/centro-261201.osm.pbf   # piu' veloce, ma senza Ventotene
"""
import argparse
import csv
import glob
import json
import time
from pathlib import Path

import osmium
from shapely import wkb
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parent.parent
LAZIO_PROV_ISTAT = ("056", "057", "058", "059", "060")   # VT RI RM LT FR
BBOX = (11.2, 40.5, 14.4, 43.1)                          # Lazio + ~20 km di margine

# categoria -> lista di (chiave, valori ammessi); la prima che corrisponde vince
SERVICES = {
    "ospedale":          [("amenity", {"hospital"})],
    "pronto_soccorso":   [("emergency", {"emergency_ward_entrance"}), ("healthcare", {"emergency"})],
    "clinica_medico":    [("amenity", {"clinic", "doctors"}), ("healthcare", {"clinic", "doctor", "centre"})],
    "farmacia":          [("amenity", {"pharmacy"}), ("healthcare", {"pharmacy"})],
    "scuola_infanzia":   [("amenity", {"kindergarten", "childcare"})],
    "scuola":            [("amenity", {"school"})],
    "universita":        [("amenity", {"university", "college"})],
    "polizia":           [("amenity", {"police"})],
    "vigili_fuoco":      [("amenity", {"fire_station"})],
    "ufficio_postale":   [("amenity", {"post_office"})],
    "supermercato":      [("shop", {"supermarket"})],
    "alimentari":        [("shop", {"convenience", "greengrocer", "bakery", "butcher"})],
    "banca":             [("amenity", {"bank"})],
    "stazione_treno":    [("railway", {"station", "halt"})],
    "fermata_bus":       [("highway", {"bus_stop"}), ("public_transport", {"platform"})],
    "distributore":      [("amenity", {"fuel"})],
    "defibrillatore":    [("emergency", {"defibrillator"})],
    "municipio":         [("amenity", {"townhall"})],
}
KEYS = sorted({k for rules in SERVICES.values() for k, _ in rules})


def classify(tags):
    for cat, rules in SERVICES.items():
        for k, vals in rules:
            v = tags.get(k)
            if v in vals:
                # public_transport=platform conta solo se e' una fermata bus
                if k == "public_transport" and tags.get("bus") != "yes":
                    continue
                if k == "railway" and tags.get("station") == "subway":
                    continue
                return cat
    return None


def in_bbox(lon, lat):
    return BBOX[0] <= lon <= BBOX[2] and BBOX[1] <= lat <= BBOX[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", default=None)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "derived"))
    a = ap.parse_args()
    # Italia intera di default: l'estratto "centro" taglia Abruzzo/Campania (servizi oltre confine) e Ventotene
    pbf = a.pbf or (sorted(glob.glob(str(ROOT / "dataset" / "italy-*.osm.pbf")))
                    or sorted(glob.glob(str(ROOT / "dataset" / "centro-*.osm.pbf"))))[-1]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"lettura {pbf}")

    fab = osmium.geom.WKBFactory()
    comuni, services = [], []
    n = 0
    area_filter = osmium.filter.KeyFilter("boundary", *KEYS)
    fp = (osmium.FileProcessor(pbf)
          .with_locations()
          .with_areas(area_filter)
          .with_filter(osmium.filter.KeyFilter("boundary", *KEYS)))

    for o in fp:
        n += 1
        if n % 2_000_000 == 0:
            print(f"  {n:,} oggetti, {len(services):,} servizi, {len(comuni)} comuni, {time.time()-t0:.0f}s")
        tags = o.tags
        if o.is_node():
            cat = classify(tags)
            if cat and o.location.valid():
                lon, lat = o.location.lon, o.location.lat
                if in_bbox(lon, lat):
                    services.append((cat, tags.get("name", ""), "n", o.id, round(lon, 6), round(lat, 6)))
                    if cat == "ospedale" and tags.get("emergency") == "yes":   # ospedale con PS
                        services.append(("pronto_soccorso", tags.get("name", ""), "n", o.id, round(lon, 6), round(lat, 6)))
        elif o.is_area():
            # comuni
            if (tags.get("boundary") == "administrative" and tags.get("admin_level") == "8"
                    and tags.get("ref:ISTAT", "")[:3] in LAZIO_PROV_ISTAT):
                try:
                    g = wkb.loads(fab.create_multipolygon(o), hex=True)
                except Exception as e:  # noqa: BLE001 - geometria OSM rotta: la segnaliamo e andiamo avanti
                    print(f"  confine non costruibile {tags.get('name')}: {e}")
                    continue
                comuni.append({"istat": tags.get("ref:ISTAT"), "nome": tags.get("name", ""),
                               "catasto": tags.get("ref:catasto", ""), "geom": g})
                continue
            cat = classify(tags)
            if not cat:
                continue
            try:
                g = wkb.loads(fab.create_multipolygon(o), hex=True)
            except Exception:  # noqa: BLE001
                continue
            c = g.representative_point()
            if in_bbox(c.x, c.y):
                kind = "w" if o.from_way() else "r"
                services.append((cat, tags.get("name", ""), kind, o.orig_id(), round(c.x, 6), round(c.y, 6)))
                if cat == "ospedale" and tags.get("emergency") == "yes":
                    services.append(("pronto_soccorso", tags.get("name", ""), kind, o.orig_id(), round(c.x, 6), round(c.y, 6)))

    # dedup: un nodo-POI dentro un'area con la stessa categoria lo contiamo una volta sola
    # (succede spesso con ospedali/scuole mappati sia come punto che come edificio).
    services = dedup(services)

    feats = [{"type": "Feature",
              "properties": {"istat": c["istat"], "nome": c["nome"], "catasto": c["catasto"]},
              "geometry": mapping(c["geom"])} for c in comuni]
    with open(out / "osm_comuni_lazio.geojson", "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": feats}, fh, ensure_ascii=False)
    with open(out / "osm_servizi_lazio.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["categoria", "nome", "osm_type", "osm_id", "lon", "lat"])
        w.writerows(services)

    from collections import Counter
    print(f"comuni Lazio: {len(comuni)}")
    for k, v in sorted(Counter(s[0] for s in services).items()):
        print(f"  {k:18s} {v:6d}")
    print(f"fatto in {time.time()-t0:.0f}s -> {out}")


def dedup(services, tol_deg=0.0015):
    """Rimuove punti della stessa categoria piu' vicini di ~150 m con lo stesso nome (o senza nome)."""
    out, by_cat = [], {}
    for s in services:
        by_cat.setdefault(s[0], []).append(s)
    for cat, items in by_cat.items():
        # aree prima dei nodi: teniamo il centroide dell'edificio
        items.sort(key=lambda s: 0 if s[2] != "n" else 1)
        grid = {}
        for s in items:
            gx, gy = int(s[4] / tol_deg), int(s[5] / tol_deg)
            dup = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for t in grid.get((gx + dx, gy + dy), ()):
                        if (abs(t[4] - s[4]) < tol_deg and abs(t[5] - s[5]) < tol_deg
                                and (not s[1] or not t[1] or s[1].lower() == t[1].lower())):
                            dup = True
                            break
                    if dup:
                        break
                if dup:
                    break
            # le fermate bus sono davvero fitte (due lati della strada): non deduplicarle
            if dup and cat not in ("fermata_bus", "defibrillatore"):
                continue
            grid.setdefault((gx, gy), []).append(s)
            out.append(s)
    return out


if __name__ == "__main__":
    main()
