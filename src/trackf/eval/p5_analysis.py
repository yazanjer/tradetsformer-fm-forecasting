"""Pilot P5 analysis (validation only unless --phase test): three modifications of TradeTSFormer-FM (ens-half).

M1 ens-learned: combination weights over {FM-c2-cov-xl, FM-c2-xl, AutoETS, AutoARIMA}, one simplex weight
   vector (grid step 0.1) per series group (imports, exports, totals) x horizon bucket (1-3, 4-6, 7-12),
   chosen to minimise mean scaled absolute error on a preceding year (validation: backtest phase 'bt',
   targets in 2022, scale to 2021-12; test: validation forecasts, targets in 2023, scale to 2022-12).
M2 ens-thief: ens-half base forecasts at k = 1, 3, 12 (block sums), reconciled per series and origin with
   structural-scaling WLS (THieF); the monthly reconciled forecasts are scored.
M3 ens-mctx: ens-half with the Chronos-2 member replaced by the mean of context lengths 36, 72, 120.
Gate (pilot log, P5): MASE <= 0.98 x ens-half and Holm-adjusted DM-HLN p < 0.05 vs ens-half.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import metrics, summarise, scored, seasonal_scale
from trackf.eval.final import load_forecasts, ensemble, scaled_errors, dm_test, holm, ENSEMBLES, MAIN, K

ROOT = Path(__file__).resolve().parents[3]
MEMBERS = ["FM-c2-cov-xl", "FM-c2-xl", "AutoETS", "AutoARIMA"]
BUCKETS = [(1, 3), (4, 6), (7, 12)]


def groups(meta):
    return meta.set_index("unique_id").apply(lambda r: "total" if r.kind == "TOTAL" else ("imports" if r.flow == "X" else "exports"), axis=1)


def bucket(h):
    return np.select([h <= 3, h <= 6], ["b1", "b2"], "b3")


def fit_weights(fcs_fit, panel, ph_fit, meta, step=0.1):
    """Grid search on the simplex per group x bucket. fcs_fit: {member: fc} scored on the fitting year."""
    base = None
    for m in MEMBERS:
        f = fcs_fit[m].set_index(K).yhat.rename(m)
        base = f.to_frame() if base is None else base.join(f, how="inner")
    base = base.reset_index()
    act = panel.set_index(["unique_id", "ds"]).y
    base["y"] = act.reindex(list(zip(base.unique_id, base.ds))).values
    base["scale"] = base.unique_id.map(seasonal_scale(panel, ph_fit["train_end"]))
    base = base[np.isfinite(base.scale) & (base.scale > 0) & base.y.notna()]
    base["g"] = base.unique_id.map(groups(meta)); base["b"] = bucket(base.h.values)
    n = int(round(1 / step))
    grid = np.array([c for c in itertools.product(range(n + 1), repeat=len(MEMBERS)) if sum(c) == n], float) / n
    W = {}
    for (g, b), d in base.groupby(["g", "b"]):
        P = d[MEMBERS].values  # rows x members
        err = np.abs(P @ grid.T - d.y.values[:, None]) / d.scale.values[:, None]   # rows x grid
        loss = pd.DataFrame(err).groupby(d.unique_id.values).mean().mean(0).values   # mean over series of per-series mean
        W[(g, b)] = grid[int(np.argmin(loss))]
    return W


def apply_weights(fcs, W, meta):
    base = None
    for m in MEMBERS:
        f = fcs[m].set_index(K).yhat.rename(m)
        base = f.to_frame() if base is None else base.join(f, how="inner")
    base = base.reset_index()
    g = base.unique_id.map(groups(meta)).values; b = bucket(base.h.values)
    w = np.vstack([W[(gi, bi)] for gi, bi in zip(g, b)])
    base["yhat"] = (base[MEMBERS].values * w).sum(1)
    return base[K + ["yhat"]]


def reconcile(thief_dir, phase, ph):
    """Structural-scaling WLS reconciliation of ens-half base forecasts at k = 1, 3, 12."""
    wts = ENSEMBLES[MAIN]
    member_file = {"FM-c2-cov-xl": "FM", "AutoETS": "AutoETS", "AutoARIMA": "AutoARIMA"}
    lv = {}
    for k in (1, 3, 12):
        parts = []
        for m, w in wts.items():
            f = pd.read_parquet(Path(thief_dir) / f"fc_{phase}_thief_k{k}_{member_file[m]}.parquet").set_index(["unique_id", "origin", "block"]).yhat
            parts.append(w * f)
        lv[k] = sum(parts).unstack("block")  # rows (uid, origin) x blocks
    # S: annual (1), quarterly (4), monthly (12) rows over 12 bottom months
    S = np.vstack([np.ones((1, 12)), np.kron(np.eye(4), np.ones((1, 3))), np.eye(12)])
    lam = S.sum(1)
    G = np.linalg.solve(S.T @ (S / lam[:, None]), (S / lam[:, None]).T)   # 12 x 17
    m = lv[1]
    full = m.join(lv[3].add_prefix("q"), how="left").join(lv[12].add_prefix("a"), how="left")
    Y = full[[f"a{1}"] + [f"q{j}" for j in range(1, 5)] + list(range(1, 13))].values
    miss = np.isnan(Y[:, :5]).any(1)          # series too short for aggregates: keep monthly base
    rec = Y @ G.T
    rec[miss] = Y[miss, 5:]
    rec = np.clip(rec, 0, None)
    out = pd.DataFrame(rec, index=full.index, columns=range(1, 13)).stack().rename("yhat").reset_index().rename(columns={"level_2": "h"})
    out.columns = ["unique_id", "origin", "h", "yhat"]
    out["origin"] = pd.to_datetime(out.origin)
    out["ds"] = [o + pd.DateOffset(months=int(h)) for o, h in zip(out.origin, out.h)]
    return scored(out[K + ["yhat"]], ph), int(miss.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="val"); ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--fc-dirs", nargs="+", required=True, help="dirs with phase forecasts of the members and ctx variants")
    ap.add_argument("--fit-dirs", nargs="+", required=True, help="dirs with forecasts of the members on the fitting year")
    ap.add_argument("--fit-phase", default="bt"); ap.add_argument("--thief-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())
    ph = proto["phases"][a.phase]; ph_fit = proto["phases"][a.fit_phase]
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    fcs = {k[0]: v for k, v in load_forecasts(a.fc_dirs, a.phase).items()}   # deterministic members: one file each
    fit = {k[0]: v for k, v in load_forecasts(a.fit_dirs, a.fit_phase).items()}
    cand = {}
    cand[MAIN] = ensemble({(m, None): fcs[m] for m in ENSEMBLES[MAIN]}, ENSEMBLES[MAIN])
    W = fit_weights(fit, panel, ph_fit, meta)
    cand["M1 ens-learned"] = apply_weights(fcs, W, meta)
    cand["M2 ens-thief"], n_miss = reconcile(a.thief_dir, a.phase, ph)
    fm = sum(fcs[v].set_index(K).yhat for v in ("FM-c2-cov-xl-ctx36", "FM-c2-cov-xl-ctx72", "FM-c2-cov-xl")) / 3
    cand["M3 ens-mctx"] = (0.5 * fm + 0.25 * fcs["AutoETS"].set_index(K).yhat + 0.25 * fcs["AutoARIMA"].set_index(K).yhat).rename("yhat").reset_index().dropna()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    emain = scaled_errors(cand[MAIN], panel, ph)
    per_main = metrics(cand[MAIN], panel, ph, proto["report_h"])[0].set_index("unique_id").MASE
    for name, fc in cand.items():
        per, _ = metrics(fc, panel, ph, proto["report_h"]); s = summarise(per, meta)
        r = s[s.group == "all"].iloc[0][["MASE", "MASE_h1", "MASE_h3", "MASE_h12", "sMAPE", "DirAcc"]].to_dict()
        r["median_MASE"] = per.MASE[np.isfinite(per.MASE)].median(); r["model"] = name; r["n_rows"] = len(fc)
        if name != MAIN:
            dbar, dm, p, T = dm_test(scaled_errors(fc, panel, ph), emain)   # positive = candidate better
            diff = (per_main - per.set_index("unique_id").MASE).replace([np.inf, -np.inf], np.nan).dropna()
            r.update(DM_HLN=dm, DM_p=p, wins=int((diff > 0).sum()), n_series=len(diff), rel_to_main=r["MASE"] / rows[0]["MASE"])
        rows.append(r)
        safe = name.split()[-1]
        fc.to_parquet(out / f"fc_{a.phase}_P5-{safe}.parquet", index=False)
    t = pd.DataFrame(rows)
    m = t.model != MAIN
    t.loc[m, "DM_p_holm"] = holm(t.loc[m, "DM_p"].values)
    t["GO"] = m & (t.MASE <= 0.98 * t.MASE.iloc[0]) & (t.DM_p_holm < 0.05) & (t.DM_HLN > 0)
    t.to_csv(out / f"p5_{a.phase}.csv", index=False)
    json.dump({f"{g}|{b}": dict(zip(MEMBERS, map(float, w))) for (g, b), w in W.items()}, open(out / f"p5_{a.phase}_weights.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(t.round(4).to_string()); print("series without aggregates (monthly base kept):", n_miss)


if __name__ == "__main__":
    main()
