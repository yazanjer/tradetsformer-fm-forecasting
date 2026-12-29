"""Base forecasts for temporal-hierarchy reconciliation (THieF; Athanasopoulos et al., 2017) of the F-I hybrid.

For every origin o, each series is aggregated into non-overlapping blocks of k months that end at o
(k = 1, 3, 12; original scale, sums). Each member of the hybrid forecasts the next 12/k blocks from the
aggregated history only (no information after o):
  - AutoETS and AutoARIMA (statsforecast, season length 12/k; non-seasonal at k = 12);
  - Chronos-2 with cross-learning (calendar and Brent covariates at k = 1 only).
Models work on log1p of the block sums; forecasts are inverted with expm1 and clipped at 0.
Output: fc_{phase}_thief_k{k}_{member}.parquet with unique_id, origin, block (1..12/k), yhat; unscored, all horizons.
Reconciliation is done in trackf.eval.p5_analysis.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import month, origins
from trackf.models import tsfm_run
from trackf.models.tts_run import load_brent

ROOT = Path(__file__).resolve().parents[3]
H = 12


def aggregate(hist, o, k):
    """hist: unique_id, ds, y up to o. Returns unique_id, ds (synthetic monthly index ending at o), y (block sums)."""
    out = []
    for uid, g in hist.groupby("unique_id"):
        y = g.sort_values("ds").y.clip(lower=0).values
        n = (len(y) // k) * k
        if n < 2 * k:
            continue
        b = y[len(y) - n:].reshape(-1, k).sum(axis=1)
        ds = pd.date_range(end=o, periods=len(b), freq="MS")  # synthetic regular index; only the order matters
        out.append(pd.DataFrame({"unique_id": uid, "ds": ds, "y": b}))
    return pd.concat(out, ignore_index=True)


def stat_level(name, agg, k, n_jobs):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, AutoARIMA, Naive
    m = 12 // k
    mdl = {"AutoETS": AutoETS(season_length=m), "AutoARIMA": AutoARIMA(season_length=m)}[name]
    d = agg.copy(); d["y"] = np.log1p(d.y)
    sf = StatsForecast(models=[mdl], freq="MS", n_jobs=n_jobs, fallback_model=Naive())
    fc = sf.forecast(df=d, h=H // k).reset_index()
    col = [c for c in fc.columns if c not in ("unique_id", "ds", "index")][0]
    fc["block"] = fc.groupby("unique_id").cumcount() + 1
    fc["yhat"] = np.clip(np.expm1(fc[col].values), 0, None)
    return fc[["unique_id", "block", "yhat"]]


def chronos_level(pipe, agg, k, ctx):
    df = agg.copy(); df["target"] = np.log1p(df.y)
    df = df.drop(columns="y").rename(columns={"unique_id": "item_id", "ds": "timestamp"})
    p = pipe.predict_df(df, future_df=None, id_column="item_id", timestamp_column="timestamp", target="target",
                        prediction_length=H // k, quantile_levels=[0.5], context_length=ctx, batch_size=128, cross_learning=True)
    col = "predictions" if "predictions" in p.columns else "0.5"
    p = p.rename(columns={"item_id": "unique_id"})
    p["block"] = p.groupby("unique_id").cumcount() + 1
    p["yhat"] = np.clip(np.expm1(p[col].values), 0, None)
    return p[["unique_id", "block", "yhat"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--aux", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="val"); ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--series-limit", type=int, default=None); ap.add_argument("--levels", default="1,3,12")
    a = ap.parse_args()
    import torch
    from chronos import Chronos2Pipeline
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())
    cfg = json.loads((ROOT / "configs/gate3/tsfm.json").read_text())
    phase = proto["phases"][a.phase]
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    if a.series_limit:
        keep = meta.unique_id.tolist()[: a.series_limit]; panel = panel[panel.unique_id.isin(keep)]; meta = meta[meta.unique_id.isin(keep)]
    last = month(phase["origins"][1])
    panel = panel[panel.ds <= last][["unique_id", "ds", "y"]]
    cal = pd.read_csv(ROOT / "data_static/calendar_monthly.csv", parse_dates=["ds"])
    brent = load_brent(a.aux); brent = brent[brent.ds <= last]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pipe = Chronos2Pipeline.from_pretrained(cfg["model_id"], device_map="cpu", torch_dtype=torch.float32)
    log = []
    for k in [int(x) for x in a.levels.split(",")]:
        res = {"AutoETS": [], "AutoARIMA": [], "FM": []}
        t0 = time.time()
        if k == 1:  # monthly members exactly as in the main hybrid (FM with covariates and cross-learning)
            from trackf.models.baselines import run_statistical
            for name in ("AutoETS", "AutoARIMA"):
                f = run_statistical(name, panel, phase, H, a.n_jobs)
                res[name] = [f.rename(columns={"h": "block"})[["unique_id", "origin", "block", "yhat"]]]
            f = tsfm_run.run("c2-cov-xl", 0, panel, meta, cal, brent, phase, cfg)
            res["FM"] = [f.rename(columns={"h": "block"})[["unique_id", "origin", "block", "yhat"]]]
        else:
            for o in origins(phase):
                agg = aggregate(panel[panel.ds <= o], o, k)
                for name in ("AutoETS", "AutoARIMA"):
                    res[name].append(stat_level(name, agg, k, a.n_jobs).assign(origin=o))
                res["FM"].append(chronos_level(pipe, agg, k, cfg["context_length"]).assign(origin=o))
        for name, parts in res.items():
            pd.concat(parts, ignore_index=True).to_parquet(out / f"fc_{a.phase}_thief_k{k}_{name}.parquet", index=False)
        log.append({"k": k, "sec": round(time.time() - t0, 1)}); print("LEVEL", log[-1], flush=True)
    pd.DataFrame(log).to_csv(out / f"thief_{a.phase}_log.csv", index=False)


if __name__ == "__main__":
    main()
