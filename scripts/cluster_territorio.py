#!/usr/bin/env python3
"""
Clustering di zone OMI e comuni del Lazio su tre blocchi di variabili:
  prezzi   log prezzo vendita residenziale, rendimento lordo, crescita annua 5 anni
  rischi   % superficie alluvione P3/P1 e frana P4/P3, distanza da alluvione P3 e frana P4, classe sismica
  servizi  distanza (log) da ospedale, PS, farmacia, scuola, supermercato, alimentari, stazione, bus, posta

Ogni variabile e' winsorizzata (1-99 percentile) e standardizzata; ogni blocco pesa uguale
(diviso per sqrt(n. variabili del blocco)) moltiplicato per --w-prezzi/--w-rischi/--w-servizi.
K-means con k scelto per silhouette in [--kmin, --kmax] (oppure --k fisso).

Prezzo residenziale per zona: "Abitazioni civili" (stato prevalente). Se manca, "Abitazioni di
tipo economico" o "Ville e Villini" riportate alla scala delle civili con il rapporto mediano
osservato nelle zone che hanno entrambe; se manca tutto, mediana delle zone dello stesso comune.
Le unita' imputate sono marcate (colonna prezzo_imputato).

Input:  dataset/omi_lazio/omi.sqlite, dataset/derived/lazio_{comuni,zone_omi}_indicatori.csv
Output: dataset/derived/cluster_{zone,comuni}.csv, dataset/derived/cluster_{zone,comuni}_profili.csv,
        webapp/data/cluster_{zone,comuni}.json

Uso:  .venv/bin/python scripts/cluster_territorio.py [--k 6] [--w-prezzi 1.5] [--anni 5]
"""
import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
DER = ROOT / "dataset" / "derived"
WEB = ROOT / "webapp" / "data"
SISMA_ORD = {"1": 4, "2A": 3, "2B": 2, "3A": 1, "3B": 0}

PRICE = ["log_vendita", "rendimento", "crescita_annua"]
RISK = ["pct_idro_P3", "pct_idro_P1", "pct_frana_P4", "pct_frana_P3",
        "lkm_idro_P3", "lkm_frana_P4", "sisma"]
SVC = ["lkm_ospedale", "lkm_pronto_soccorso", "lkm_farmacia", "lkm_scuola", "lkm_supermercato",
       "lkm_alimentari", "lkm_stazione_treno", "lkm_fermata_bus", "lkm_ufficio_postale"]
# segno per leggere i blocchi: + = "piu' rischio" / "piu' accessibile"
RISK_SIGN = {"pct_idro_P3": 1, "pct_idro_P1": 1, "pct_frana_P4": 1, "pct_frana_P3": 1,
             "lkm_idro_P3": -1, "lkm_frana_P4": -1, "sisma": 1}
# variabili leggibili mostrate nei profili (valori originali, mediane)
PROFILE = ["vendita", "affitto", "rendimento", "crescita_annua", "pct_idro_P3", "pct_idro_P1",
           "pct_frana_P4", "pct_frana_P3", "km_idro_P3", "km_frana_P4", "sisma",
           "km_ospedale", "km_pronto_soccorso", "km_farmacia", "km_scuola", "km_supermercato",
           "km_stazione_treno", "km_fermata_bus"]


def zone_prices(con, years):
    sems = [r[0] for r in con.execute("SELECT DISTINCT sem FROM quotes ORDER BY sem")]
    done = {}
    for s in sems:
        need = con.execute("SELECT COUNT(*) FROM avail WHERE sem=?", (s,)).fetchone()[0]
        got = con.execute("SELECT COUNT(*) FROM quotes_done WHERE sem=?", (s,)).fetchone()[0]
        done[s] = need and got >= need
    complete = [s for s in sems if done[s]]
    last = complete[-1]
    i = sems.index(last) - 2 * years
    base = sems[i] if i >= 0 and done.get(sems[i]) else complete[0]
    q = pd.read_sql_query(
        """SELECT codcom, zona, sem, tipologia, stato, compr_min, compr_max, loc_min, loc_max
           FROM quotes WHERE uso='R' AND sem IN (?, ?)
             AND tipologia IN ('Abitazioni civili','Abitazioni di tipo economico','Ville e Villini')""",
        con, params=(last, base))
    for c in ["compr_min", "compr_max", "loc_min", "loc_max"]:
        q.loc[q[c] <= 0, c] = np.nan                       # 0 = non quotato
    q["sale"] = (q.compr_min + q.compr_max) / 2
    q["rent"] = (q.loc_min + q.loc_max) / 2
    q["prev"] = q.stato.fillna("").str.strip().str.isupper()
    # una riga per zona/sem/tipologia: lo stato prevalente se c'e', altrimenti la media
    q = q.sort_values("prev", ascending=False)
    g = q.groupby(["codcom", "zona", "sem", "tipologia"]).agg(
        sale=("sale", "first"), rent=("rent", "first"), prev=("prev", "first")).reset_index()
    piv = g.pivot_table(index=["codcom", "zona", "sem"], columns="tipologia", values=["sale", "rent"])
    piv.columns = [f"{a}|{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    civ = "Abitazioni civili"
    ratios = {}
    for alt in ["Abitazioni di tipo economico", "Ville e Villini"]:
        for m in ["sale", "rent"]:
            a, b = piv.get(f"{m}|{civ}"), piv.get(f"{m}|{alt}")
            if a is None or b is None:
                continue
            ok = a.notna() & b.notna()
            ratios[(m, alt)] = float(np.median(a[ok] / b[ok])) if ok.sum() > 20 else 1.0
    out = piv[["codcom", "zona", "sem"]].copy()
    for m in ["sale", "rent"]:
        v = piv.get(f"{m}|{civ}", pd.Series(np.nan, index=piv.index)).copy()
        src = pd.Series(np.where(v.notna(), "civili", ""), index=piv.index)
        for alt in ["Abitazioni di tipo economico", "Ville e Villini"]:
            col = f"{m}|{alt}"
            if col in piv:
                fill = v.isna() & piv[col].notna()
                v[fill] = piv.loc[fill, col] * ratios.get((m, alt), 1.0)
                src[fill] = alt
        out[m] = v
        if m == "sale":
            out["fonte_prezzo"] = src
    cur = out[out["sem"] == last].drop(columns="sem")
    old = out[out["sem"] == base][["codcom", "zona", "sale"]].rename(columns={"sale": "sale_base"})
    cur = cur.merge(old, on=["codcom", "zona"], how="left")
    span = (int(str(last)[:4]) + (int(str(last)[4]) - 1) / 2) - (int(str(base)[:4]) + (int(str(base)[4]) - 1) / 2)
    cur["crescita_annua"] = ((cur.sale / cur.sale_base) ** (1 / span) - 1) * 100 if span > 0 else np.nan
    return cur, last, base, ratios


def winsor_std(X):
    lo, hi = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
    X = np.clip(X, lo, hi)
    mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    sd[sd == 0] = 1
    return (X - mu) / sd


def fill_by(df, col, groups):
    """Riempie i NaN di col con la mediana del primo gruppo che ce l'ha (es. comune, poi provincia)."""
    miss0 = df[col].isna()
    for g in groups:
        miss = df[col].isna()
        if not miss.any():
            break
        df.loc[miss, col] = df.groupby(g)[col].transform("median")[miss]
    df.loc[df[col].isna(), col] = df[col].median()
    return miss0


def add_derived(df, groups):
    df["rendimento"] = df["affitto"] * 12 / df["vendita"] * 100
    # affitto non quotato in molte zone piccole/rurali: rendimento mediano del comune/provincia
    imp = fill_by(df, "rendimento", groups) & df["vendita"].notna()
    df.loc[df["affitto"].isna() & df["vendita"].notna(), "affitto"] = df["vendita"] * df["rendimento"] / 1200
    imp |= fill_by(df, "crescita_annua", groups)
    df["imputato"] = df["imputato"] | imp
    df["log_vendita"] = np.log(df["vendita"])
    df["sisma"] = df["zona_sismica_max"].map(SISMA_ORD)
    for c in [c for c in df.columns if c.startswith("km_")]:
        df["l" + c] = np.log1p(df[c])
    return df


def build_units(unit, con, years):
    zp, last, base, ratios = zone_prices(con, years)
    if unit == "zone":
        ind = pd.read_csv(DER / "lazio_zone_omi_indicatori.csv")
        df = ind.merge(zp, on=["codcom", "zona"], how="left")
        df["key"] = df.codcom + "|" + df.zona
        names = dict(con.execute("SELECT codcom, nome FROM comuni").fetchall())
        df["nome"] = df.codcom.map(names).str.title() + " · " + df.zona
        df["imputato"] = df.fonte_prezzo.fillna("").ne("civili")
        # comune median for zones still without price
        for c in ["sale", "rent", "crescita_annua"]:
            med = df.groupby("codcom")[c].transform("median")
            miss = df[c].isna()
            df.loc[miss, c] = med[miss]
    else:
        ind = pd.read_csv(DER / "lazio_comuni_indicatori.csv")
        # prezzo comunale: mediana delle zone del comune (le zone rurali e periferiche pesano come le centrali)
        agg = zp.groupby("codcom").agg(sale=("sale", "median"), rent=("rent", "median"),
                                       crescita_annua=("crescita_annua", "median"),
                                       n_civili=("fonte_prezzo", lambda s: (s == "civili").sum())).reset_index()
        df = ind.merge(agg, left_on="catasto", right_on="codcom", how="left")
        df["key"] = df.catasto
        df["imputato"] = df.n_civili.fillna(0).eq(0)
    df = df.rename(columns={"sale": "vendita", "rent": "affitto"})
    df["prov"] = df["codcom"].map(dict(con.execute("SELECT codcom, prov FROM comuni").fetchall())) if unit == "zone" else df["prov"]
    groups = [["codcom"], ["prov"]] if unit == "zone" else [["prov"]]
    return add_derived(df, groups), last, base, ratios


def label_cluster(zb):
    # crescita: soglia assoluta sulla mediana (%/anno), piu' leggibile di uno z-score
    p, s_, g = zb["prezzi"], zb["servizi"], zb["crescita_med"]
    parts = ["prezzi alti" if p > 0.5 else "prezzi bassi" if p < -0.5 else "prezzi medi"]
    if g is not None and g > 1:
        parts.append("in crescita")
    elif g is not None and g < -1:
        parts.append("in calo")
    parts.append("servizi vicini" if s_ > 0.5 else "servizi lontani" if s_ < -0.5 else "servizi nella media")
    # rischio: la componente piu' marcata (una media diluirebbe un rischio forte di un solo tipo)
    rd = zb["rischi_dett"]
    names = {"alluvione": "rischio alluvione", "frana": "rischio frana", "sisma": "sismicità alta"}
    high = [names[k] for k, v in sorted(rd.items(), key=lambda kv: -kv[1]) if v > 0.4]
    if high:
        parts.append(" + ".join(high[:2]))
    elif max(rd.values()) < -0.3:
        parts.append("rischio basso")
    return " · ".join(parts)


def run(unit, args, con):
    t0 = time.time()
    df, last, base, ratios = build_units(unit, con, args.anni)
    feats = PRICE + RISK + SVC
    ok = df[feats].notna().all(axis=1)
    X = winsor_std(df.loc[ok, feats].to_numpy(float))
    w = np.array([args.w_prezzi / np.sqrt(len(PRICE))] * len(PRICE)
                 + [args.w_rischi / np.sqrt(len(RISK))] * len(RISK)
                 + [args.w_servizi / np.sqrt(len(SVC))] * len(SVC))
    Xw = X * w

    sil = {}
    ks = [args.k] if args.k else range(args.kmin, args.kmax + 1)
    models = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(Xw)
        models[k] = km
        sil[k] = float(silhouette_score(Xw, km.labels_, sample_size=min(3000, len(Xw)), random_state=0))
    k = args.k or max(sil, key=sil.get)
    km = models[k]

    # ordina i cluster per prezzo mediano (0 = piu' caro): numerazione stabile e leggibile
    lab = km.labels_
    order = np.argsort([-np.median(df.loc[ok, "vendita"].to_numpy()[lab == c]) for c in range(k)])
    remap = {old: new for new, old in enumerate(order)}
    lab = np.array([remap[c] for c in lab])
    df["cluster"] = -1
    df.loc[ok, "cluster"] = lab

    # profili
    Z = pd.DataFrame(X, columns=feats)
    Z["cluster"] = lab
    profiles = []
    for c in range(k):
        zc = Z[Z.cluster == c]
        risk_d = {"alluvione": float(np.mean([zc[f].mean() * RISK_SIGN[f] for f in ["pct_idro_P3", "pct_idro_P1", "lkm_idro_P3"]])),
                  "frana": float(np.mean([zc[f].mean() * RISK_SIGN[f] for f in ["pct_frana_P4", "pct_frana_P3", "lkm_frana_P4"]])),
                  "sisma": float(zc["sisma"].mean())}
        zb = {"prezzi": float(zc["log_vendita"].mean()),
              "crescita": float(zc["crescita_annua"].mean()),
              "rischi": float(np.mean([zc[f].mean() * RISK_SIGN[f] for f in RISK])),
              "servizi": float(-zc[SVC].mean().mean()),
              "rischi_dett": risk_d}
        sub = df[df.cluster == c]
        med = {f: (None if sub[f].isna().all() else round(float(sub[f].median()), 3)) for f in PROFILE}
        zb["crescita_med"] = med["crescita_annua"]
        profiles.append({"id": c, "label": label_cluster(zb), "n": int(len(sub)),
                         "imputati": int(sub.imputato.sum()), "z": {k2: round(v, 2) for k2, v in zb.items() if k2 not in ("rischi_dett", "crescita_med")},
                         "zRischi": {k2: round(v, 2) for k2, v in risk_d.items()}, "mediane": med})

    pca = PCA(n_components=2, random_state=0).fit(Xw)
    P = pca.transform(Xw)
    df.loc[ok, "pc1"], df.loc[ok, "pc2"] = P[:, 0], P[:, 1]

    keep = ["key", "nome", "cluster", "imputato"] + PROFILE + (["fonte_prezzo"] if unit == "zone" else [])
    df[keep].to_csv(DER / f"cluster_{unit}.csv", index=False)
    pd.DataFrame([{"cluster": p["id"], "etichetta": p["label"], "n": p["n"], **p["z"],
                   **{f"med_{f}": v for f, v in p["mediane"].items()}} for p in profiles]
                 ).to_csv(DER / f"cluster_{unit}_profili.csv", index=False)

    out = {"unit": unit, "k": int(k), "silhouette": {str(a): round(b, 3) for a, b in sil.items()},
           "semestre": last, "semestreBase": base, "pesi": {"prezzi": args.w_prezzi, "rischi": args.w_rischi, "servizi": args.w_servizi},
           "features": {"prezzi": PRICE, "rischi": RISK, "servizi": SVC}, "profileCols": PROFILE,
           "pcaVar": [round(float(v), 3) for v in pca.explained_variance_ratio_],
           "clusters": profiles,
           "assign": {r.key: [int(r.cluster), bool(r.imputato),
                              None if np.isnan(r.pc1) else round(float(r.pc1), 3),
                              None if np.isnan(r.pc2) else round(float(r.pc2), 3)]
                      for r in df[["key", "cluster", "imputato", "pc1", "pc2"]].itertuples()},
           "values": {r[0]: [None if pd.isna(v) else round(float(v), 3) for v in r[1:]]
                      for r in df[["key"] + PROFILE].itertuples(index=False)}}
    with open(WEB / f"cluster_{unit}.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"), ensure_ascii=False)

    print(f"\n== {unit}: {ok.sum()}/{len(df)} unita' clusterizzate (escluse per dati mancanti: {(~ok).sum()}), "
          f"prezzi {last} vs {base}, {time.time() - t0:.1f}s")
    print("silhouette: " + ", ".join(f"k={a}: {b:.3f}" for a, b in sil.items()) + f"  -> k={k}")
    for p in profiles:
        m = p["mediane"]
        print(f"  [{p['id']}] n={p['n']:4d}  {p['label']:55s} vendita {m['vendita'] or 0:6.0f}  "
              f"cresc {m['crescita_annua'] or 0:+5.1f}%/a  km osp {m['km_ospedale'] or 0:5.1f}  km staz {m['km_stazione_treno'] or 0:5.1f}  "
              f"frP4 {m['pct_frana_P4'] or 0:4.1f}%  idP3 {m['pct_idro_P3'] or 0:4.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=["zone", "comuni", "both"], default="both")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--kmax", type=int, default=8)   # 8 = slot categoriali disponibili nella mappa
    ap.add_argument("--anni", type=int, default=5, help="orizzonte della crescita annua dei prezzi")
    ap.add_argument("--w-prezzi", type=float, default=1.0)
    ap.add_argument("--w-rischi", type=float, default=1.0)
    ap.add_argument("--w-servizi", type=float, default=1.0)
    a = ap.parse_args()
    con = sqlite3.connect(f"file:{ROOT / 'dataset' / 'omi_lazio' / 'omi.sqlite'}?mode=ro", uri=True, timeout=60)
    for u in (["zone", "comuni"] if a.unit == "both" else [a.unit]):
        run(u, a, con)


if __name__ == "__main__":
    main()
