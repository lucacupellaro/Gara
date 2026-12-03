"""Previsione del prezzo al m² (OMI, abitazioni civili, stato normale) per zona OMI e per Comune.

Modello: gradient boosting con regressione quantile (quantili 2,5 / 10 / 50 / 90 / 97,5%)
sulla variazione logaritmica del prezzo a h semestri, con bande calibrate con il metodo
conformal (CQR). Le variabili sono il prezzo attuale, il trend, l'orizzonte e le
caratteristiche statiche del territorio (rischi, sismicità, distanze dai servizi).

Input:  webapp/data/omi.json, webapp/data/territorio.json (dataset aggregati)
Output: webapp/data/previsioni.json

Uso:    python pipeline/build_previsioni.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "webapp" / "data" / "previsioni.json"

H_MAX = 10                       # 10 semestri = 5 anni
H = range(1, H_MAX + 1)
QUANT = (0.025, 0.1, 0.5, 0.9, 0.975)
SERVIZI = ["ospedale", "pronto_soccorso", "farmacia", "scuola", "supermercato",
           "stazione_treno", "fermata_bus", "ufficio_postale", "universita"]
RISCHI = ["pct_idro_P3", "pct_idro_P1", "pct_frana_P4", "pct_frana_P3"]
LIV_SISMA = {"1": 5, "2A": 4, "2B": 3, "3A": 2, "3B": 1}


def log(msg):
    print(f"[previsioni] {msg}", flush=True)


def load():
    o = json.loads((ROOT / "webapp/data/omi.json").read_text())
    t = json.loads((ROOT / "webapp/data/territorio.json").read_text())
    tips, stati, sems = o["tips"], o["stati"], o["sems"]
    rec = [(k, s, (a + b) / 2) for k, rs in o["rows"].items()
           for s, ti, st, _pr, a, b, *_ in rs
           if tips[ti][1] == "Abitazioni civili" and stati[st] == "Normale" and a and b]
    P = pd.DataFrame(rec, columns=["z", "s", "p"]).pivot_table(index="z", columns="s", values="p")
    P = P.reindex(columns=range(len(sems)))
    info = pd.DataFrame.from_dict(o["zones"], orient="index")
    Z = pd.DataFrame.from_dict(t["zone"]["rows"], orient="index", columns=t["zone"]["cols"])
    C = pd.DataFrame.from_dict(t["comuni"]["rows"], orient="index", columns=t["comuni"]["cols"])

    feat = pd.DataFrame(index=P.index)
    for c in SERVIZI:
        feat["lkm_" + c] = np.log1p(pd.to_numeric(Z["km_" + c], errors="coerce"))
    for c in RISCHI:
        feat[c] = pd.to_numeric(Z[c], errors="coerce")
    feat["sisma"] = Z["zona_sismica_max"].map(lambda z: max(LIV_SISMA.get(x, 0) for x in str(z).split("-")))
    feat["fascia"] = info["f"].map({"B": 0, "C": 1, "D": 2, "E": 3, "R": 4})
    feat["prov"] = info["p"].map({"VT": 0, "RI": 1, "RM": 2, "LT": 3, "FR": 4})
    feat["roma"] = (info["c"] == "H501").astype(int)
    return np.log(P), feat, info, C, sems, o["source"]


def drift(L, upto):
    d = L.loc[:, :upto].diff(axis=1).iloc[:, 1:]
    return d.mean(axis=1)


def rows(L, feat, origins, max_t, min_t=-1):
    """Righe di addestramento: per ogni origine o e orizzonte h, y = log p(o+h) - log p(o)."""
    X, Y = [], []
    for o_ in origins:
        m, d4 = drift(L, o_), (L[o_] - L[o_ - 4]) / 4
        for h in H:
            if not (min_t < o_ + h <= max_t):
                continue
            f = feat.copy()
            f["h"], f["lvl"], f["drift"], f["drift4"] = h, L[o_], m, d4
            y = L[o_ + h] - L[o_]
            ok = f.lvl.notna() & y.notna()
            X.append(f[ok]); Y.append(y[ok])
    return pd.concat(X), pd.concat(Y)


def features_at(L, feat, t, h, cols):
    f = feat.copy()
    f["h"], f["lvl"], f["drift"], f["drift4"] = h, L[t], drift(L, t), (L[t] - L[t - 4]) / 4
    return f[f.lvl.notna()][cols]


def fit_q(X, Y):
    return {a: HistGradientBoostingRegressor(loss="quantile", quantile=a, max_iter=300,
                                             learning_rate=0.05, max_depth=4, random_state=0).fit(X, Y)
            for a in QUANT}


def cqr(L, feat, T):
    """Modelli finali sui dati fino a T + correzioni conformal per orizzonte (80% e 95%)."""
    X_all, Y_all = rows(L, feat, range(4, T), T)
    q_final = fit_q(X_all, Y_all)
    Xa, Ya = rows(L, feat, range(4, T), T - 4)
    Xc, Yc = rows(L, feat, range(4, T), T, T - 4)
    q_cal = fit_q(Xa, Ya)
    hc = Xc["h"].to_numpy()
    corr = {}
    for lev, lo_q, hi_q in ((0.8, 0.1, 0.9), (0.95, 0.025, 0.975)):
        sc = np.maximum(q_cal[lo_q].predict(Xc) - Yc, Yc - q_cal[hi_q].predict(Xc)).to_numpy()
        for h in H:
            s, hcal = (sc[hc == h], h) if (hc == h).sum() > 50 else (sc, hc.mean())
            Q = np.quantile(s, min(1.0, lev * (1 + 1 / len(s))))
            corr[(lev, h)] = float(Q * np.sqrt(h / hcal))
    return q_final, corr, list(X_all.columns)


def predict(L, feat, T, q, corr, cols):
    """Per ogni zona e orizzonte: prezzo mediano e bande 80% / 95% in €/m²."""
    out = {}
    for h in H:
        f = features_at(L, feat, T, h, cols)
        base = L[T][f.index]
        p = {a: base + q[a].predict(f) for a in QUANT}
        r = pd.DataFrame({
            "p": np.exp(p[0.5]),
            "lo80": np.exp(np.minimum(p[0.1] - corr[(0.8, h)], p[0.5])),
            "hi80": np.exp(np.maximum(p[0.9] + corr[(0.8, h)], p[0.5])),
            "lo95": np.exp(np.minimum(p[0.025] - corr[(0.95, h)], p[0.5])),
            "hi95": np.exp(np.maximum(p[0.975] + corr[(0.95, h)], p[0.5])),
        })
        out[h] = r
    return out


def backtest(L, feat, T0=12):
    """Stima fino a T0, verifica sui semestri successivi conosciuti."""
    q, corr, cols = cqr(L, feat, T0)
    pr = predict(L, feat, T0, q, corr, cols)
    res = []
    for h in H:
        if T0 + h >= L.shape[1]:
            break
        y = np.exp(L[T0 + h]).dropna()
        r = pr[h].loc[pr[h].index.intersection(y.index)]
        yy = y[r.index]
        res.append({
            "h": h,
            "mape": round(float((abs(r.p - yy) / yy).mean() * 100), 1),
            "copertura80": round(float(((yy >= r.lo80) & (yy <= r.hi80)).mean() * 100), 1),
            "copertura95": round(float(((yy >= r.lo95) & (yy <= r.hi95)).mean() * 100), 1),
            "zone": int(len(yy)),
        })
    return res


def sem_label(s):
    return f"{s[:4]}-S{s[4]}"


def main():
    L, feat, info, C, sems, fonte = load()
    T = len(sems) - 1
    log(f"{L.shape[0]} zone, semestri {sem_label(sems[0])}..{sem_label(sems[T])}")

    bt = backtest(L, feat)
    log("backtest: " + ", ".join(f"h{r['h']} MAPE {r['mape']}% cop80 {r['copertura80']}%" for r in bt))

    q, corr, cols = cqr(L, feat, T)
    pr = predict(L, feat, T, q, corr, cols)
    future = []
    y, s = int(sems[T][:4]), int(sems[T][4])
    for _ in H:
        y, s = (y, 2) if s == 1 else (y + 1, 1)
        future.append(f"{y}{s}")

    P = np.exp(L)

    def pack(hist, fc):
        """storico in €/m² e previsione come [p, lo80, hi80, lo95, hi95] per orizzonte"""
        return {"s": [None if pd.isna(v) else round(float(v)) for v in hist],
                "f": [[round(float(fc[h][k])) for k in ("p", "lo80", "hi80", "lo95", "hi95")] for h in H]}

    # zone OMI (chiave "catasto|zona"), solo nei Comuni presenti in territorio.json
    zone, comuni = {}, {}
    for z in pr[1].index:
        cat = info.loc[z, "c"]
        if cat not in C.index:
            continue
        zone[z] = pack(P.loc[z], {h: pr[h].loc[z] for h in H})
        comuni.setdefault(cat, []).append(z)

    # Comune: mediana delle zone, semestre per semestre (stessa regola per storico e previsione).
    # Solo le zone con la serie completa: se l'insieme di zone cambia nel tempo
    # (nel 2017-S1 OMI copre il 71% delle zone) la mediana salta senza che i prezzi cambino.
    agg = {}
    for cat, zs in comuni.items():
        full = [z for z in zs if P.loc[z].notna().all()]
        base = full if len(full) >= max(1, len(zs) // 2) else zs
        agg[cat] = {"n": len(base), **pack(P.loc[base].median(axis=0), {h: pr[h].loc[base].median(axis=0) for h in H})}

    WEB.write_text(json.dumps({
        "semestri": [sem_label(s) for s in sems], "futuri": [sem_label(s) for s in future],
        "tipologia": "abitazioni civili, stato normale", "modello": "gradient boosting quantile con bande conformal (CQR)",
        "backtest": {"origine": sem_label(sems[12]), "risultati": bt}, "fonte": fonte,
        "zone": zone, "comuni": agg,
    }, ensure_ascii=False, separators=(",", ":")))
    log(f"scritto webapp/data/{WEB.name}: {len(agg)} Comuni, {len(zone)} zone, {WEB.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
