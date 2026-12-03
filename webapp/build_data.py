#!/usr/bin/env python3
"""
Prepara i dati per il visualizzatore OMI Lazio leggendo dataset/omi_lazio/omi.sqlite
in sola lettura (si puo' lanciare anche mentre il download e' in corso).

Scrive:
  webapp/data/zones.geojson   perimetri delle zone OMI (ultimo semestre con perimetri), semplificati
  webapp/data/omi.json        tutte le quotazioni in forma compatta

Uso:
  python3 webapp/build_data.py
  python3 -m http.server 8765 -d webapp      # poi apri http://localhost:8765
"""
import json
import math
import sqlite3
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "dataset" / "omi_lazio" / "omi.sqlite"
OUT = HERE / "data"
USES = {"R": "Residenziale", "C": "Commerciale", "T": "Terziaria", "P": "Produttiva"}
FASCE = {"B": "Centrale", "C": "Semicentrale", "D": "Periferica", "E": "Suburbana", "R": "Extraurbana/rurale"}
SIMPLIFY_M = 4.0      # tolleranza Douglas-Peucker in metri
DECIMALS = 5          # ~1 m


def simplify(ring, eps_deg, kx):
    """Douglas-Peucker iterativo; kx = cos(lat) per scalare le longitudini."""
    n = len(ring)
    if n <= 4:
        return ring
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        ax, ay = ring[a][0] * kx, ring[a][1]
        bx, by = ring[b][0] * kx, ring[b][1]
        dx, dy = bx - ax, by - ay
        norm = math.hypot(dx, dy)
        best, idx = -1.0, -1
        for i in range(a + 1, b):
            px, py = ring[i][0] * kx, ring[i][1]
            if norm == 0:
                d = math.hypot(px - ax, py - ay)
            else:
                d = abs(dy * px - dx * py + bx * ay - by * ax) / norm
            if d > best:
                best, idx = d, i
        if idx >= 0 and best > eps_deg:
            keep[idx] = True
            stack.append((a, idx))
            stack.append((idx, b))
    out = [p for p, k in zip(ring, keep) if k]
    return out if len(out) >= 4 else ring


def clean_geometry(g):
    eps = SIMPLIFY_M / 111_320.0

    def ring_fn(ring):
        lat = sum(p[1] for p in ring) / max(len(ring), 1)
        r = simplify(ring, eps, math.cos(math.radians(lat)))
        return [[round(x, DECIMALS), round(y, DECIMALS)] for x, y in r]

    if g["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": [ring_fn(r) for r in g["coordinates"]]}
    if g["type"] == "MultiPolygon":
        return {"type": "MultiPolygon", "coordinates": [[ring_fn(r) for r in p] for p in g["coordinates"]]}
    return g


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    q = lambda s, *a: con.execute(s, a).fetchall()  # noqa: E731

    comuni = {c: (p, n) for p, c, n in q("SELECT prov, codcom, nome FROM comuni")}

    # semestri con quotazioni e loro completezza (download in corso => parziali)
    sems = [r[0] for r in q("SELECT DISTINCT sem FROM quotes ORDER BY sem")]
    complete = {}
    for s in sems:
        need = q("SELECT COUNT(*) FROM avail WHERE sem=?", s)[0][0]
        done = q("SELECT COUNT(*) FROM quotes_done WHERE sem=?", s)[0][0]
        complete[s] = round(done / need, 3) if need else 0.0
    sem_idx = {s: i for i, s in enumerate(sems)}

    # anagrafica zone: nome/fascia dal semestre piu' recente in cui la zona compare
    zones = {}
    for codcom, sem, zona, link, fascia, nome in q(
            "SELECT codcom, sem, zona, link_zona, fascia, nome_zona FROM zone ORDER BY sem"):
        prov, cnome = comuni.get(codcom, ("", codcom))
        zones[f"{codcom}|{zona}"] = {"c": codcom, "z": zona, "m": cnome, "p": prov,
                                     "f": fascia, "n": (nome or "").strip()}

    # quotazioni compatte
    tips, tip_idx = [], {}
    stati, stato_idx = [], {}
    rows = {}
    n = 0
    for codcom, sem, zona, uso, tip, stato, cmin, cmax, csup, lmin, lmax, lsup in con.execute(
            """SELECT codcom, sem, zona, uso, tipologia, stato, compr_min, compr_max, compr_sup,
                      loc_min, loc_max, loc_sup FROM quotes ORDER BY codcom, zona, sem"""):
        key = f"{codcom}|{zona}"
        if key not in zones:
            prov, cnome = comuni.get(codcom, ("", codcom))
            zones[key] = {"c": codcom, "z": zona, "m": cnome, "p": prov, "f": zona[:1], "n": ""}
        tk = (uso, tip)
        if tk not in tip_idx:
            tip_idx[tk] = len(tips)
            tips.append([uso, tip])
        st_norm = (stato or "").strip()
        prevalent = 1 if st_norm.isupper() else 0      # OMI: MAIUSCOLO = stato prevalente nella zona
        sk = st_norm.capitalize()
        if sk not in stato_idx:
            stato_idx[sk] = len(stati)
            stati.append(sk)
        # OMI pubblica 0 dove la tipologia non e' quotabile (es. Amatrice/Accumoli dopo il sisma):
        # non e' un prezzo, lo trattiamo come "non quotato"
        pos = lambda v: v if v is not None and v > 0 else None  # noqa: E731
        rows.setdefault(key, []).append([sem_idx[sem], tip_idx[tk], stato_idx[sk], prevalent,
                                         pos(cmin), pos(cmax), csup or "", pos(lmin), pos(lmax), lsup or ""])
        n += 1

    # perimetri: ultimo semestre disponibile
    gsem = q("SELECT MAX(sem) FROM geom")[0][0]
    feats = []
    if gsem:
        for codcom, zona, geom in q("SELECT codcom, zona, geometry FROM geom WHERE sem=?", gsem):
            key = f"{codcom}|{zona}"
            feats.append({"type": "Feature", "properties": {"k": key},
                          "geometry": clean_geometry(json.loads(geom))})
    with open(OUT / "zones.geojson", "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": feats}, fh, separators=(",", ":"))

    # ordina tipologie per uso e frequenza (per i menu)
    freq = {}
    for rs in rows.values():
        for r in rs:
            freq[r[1]] = freq.get(r[1], 0) + 1

    data = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "source": "Agenzia delle Entrate – OMI (CC BY 4.0)",
        "geomSem": gsem,
        "sems": sems,
        "complete": [complete[s] for s in sems],
        "uses": USES,
        "fasce": FASCE,
        "tips": tips,
        "tipFreq": [freq.get(i, 0) for i in range(len(tips))],
        "stati": stati,
        "zones": zones,
        "rows": rows,
    }
    with open(OUT / "omi.json", "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"), ensure_ascii=False)

    sz = lambda p: (OUT / p).stat().st_size / 1e6  # noqa: E731
    print(f"semestri: {', '.join(f'{s}({complete[s]:.0%})' for s in sems)}")
    print(f"zone: {len(zones)}  perimetri ({gsem}): {len(feats)}  righe quotazioni: {n}")
    print(f"scritti data/omi.json ({sz('omi.json'):.1f} MB), data/zones.geojson ({sz('zones.geojson'):.1f} MB)"
          f" in {time.time() - t0:.1f}s")
    print("avvia:  python3 -m http.server 8765 -d webapp   ->  http://localhost:8765")


if __name__ == "__main__":
    main()
