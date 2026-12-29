"""P7 runs: TimesFM (second foundation model) and quantile forecasts for the probabilistic evaluation.

For one phase, writes (scored to the phase year; original scale; columns unique_id, ds, origin, h, yhat, q0.1..q0.9):
  fc_{phase}_TimesFM.parquet         TimesFM 2.0 (google/timesfm-2.0-500m-pytorch via transformers), median as point
  fc_{phase}_Q-FM-c2-cov-xl.parquet  Chronos-2 with covariates and cross-learning, quantiles 0.1..0.9
  fc_{phase}_Q-AutoETS.parquet, fc_{phase}_Q-AutoARIMA.parquet, fc_{phase}_Q-SeasonalNaive.parquet
      statsforecast prediction intervals at levels 20/40/60/80 mapped to quantiles 0.1..0.9 (point forecast as 0.5)
All models use log1p(y) and data up to each origin only; forecasts are inverted with expm1 and clipped at 0.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import month, origins, scored
from trackf.models import tsfm_run
from trackf.models.tts_run import load_brent

ROOT = Path(__file__).resolve().parents[3]
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
H = 12


def h_of(ds, o):
    return ((ds.dt.year - o.year) * 12 + ds.dt.month - o.month).astype(int)


def timesfm(panel, phase, ctx=512, model_id="google/timesfm-2.0-500m-pytorch"):
    import torch
    from transformers import TimesFmModelForPrediction
    m = TimesFmModelForPrediction.from_pretrained(model_id, torch_dtype=torch.float32).eval()
    qlev = list(m.config.quantiles)
    rows = []
    for o in origins(phase):
        hist = panel[panel.ds <= o].sort_values(["unique_id", "ds"])
        ids, xs = [], []
        for uid, g in hist.groupby("unique_id"):
            ids.append(uid); xs.append(torch.tensor(np.log1p(g.y.clip(lower=0).values[-ctx:]), dtype=torch.float32))
        with torch.no_grad():
            out = m(past_values=xs, freq=torch.ones(len(xs), dtype=torch.long), return_dict=True)
        full = out.full_predictions[:, :H, :].numpy()   # [series, horizon, 1 + n_quantiles]; index 0 = mean
        fut = pd.date_range(o + pd.DateOffset(months=1), periods=H, freq="MS")
        for i, uid in enumerate(ids):
            d = pd.DataFrame({"unique_id": uid, "ds": fut, "origin": o})
            d["h"] = h_of(d.ds, o)
            for q in QS:
                d[f"q{q}"] = np.clip(np.expm1(full[i, :, 1 + qlev.index(q)]), 0, None)
            d["yhat"] = d["q0.5"]
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def stat_quantiles(name, panel, phase, n_jobs):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, AutoARIMA, SeasonalNaive
    mdl = {"AutoETS": AutoETS(season_length=12), "AutoARIMA": AutoARIMA(season_length=12), "SeasonalNaive": SeasonalNaive(season_length=12)}[name]
    lg = panel[["unique_id", "ds", "y"]].copy(); lg["y"] = np.log1p(lg.y.clip(lower=0))
    rows = []
    for o in origins(phase):
        sf = StatsForecast(models=[mdl], freq="MS", n_jobs=n_jobs)
        f = sf.forecast(df=lg[lg.ds <= o], h=H, level=[20, 40, 60, 80]).reset_index()
        mp = {0.1: f"{name}-lo-80", 0.2: f"{name}-lo-60", 0.3: f"{name}-lo-40", 0.4: f"{name}-lo-20", 0.5: name,
              0.6: f"{name}-hi-20", 0.7: f"{name}-hi-40", 0.8: f"{name}-hi-60", 0.9: f"{name}-hi-80"}
        d = f[["unique_id", "ds"]].copy(); d["origin"] = o; d["h"] = h_of(d.ds, o)
        for q, c in mp.items():
            d[f"q{q}"] = np.clip(np.expm1(f[c].values), 0, None)
        d["yhat"] = d["q0.5"]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--aux", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--phase", default="val"); ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--parts", default="timesfm,chronos,stat"); ap.add_argument("--series-limit", type=int, default=None)
    a = ap.parse_args()
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text()); phase = proto["phases"][a.phase]
    cfg = json.loads((ROOT / "configs/gate3/tsfm.json").read_text())
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    if a.series_limit:
        keep = meta.unique_id.tolist()[: a.series_limit]; panel = panel[panel.unique_id.isin(keep)]; meta = meta[meta.unique_id.isin(keep)]
    last = month(phase["origins"][1]); panel = panel[panel.ds <= last]
    cal = pd.read_csv(ROOT / "data_static/calendar_monthly.csv", parse_dates=["ds"])
    brent = load_brent(a.aux); brent = brent[brent.ds <= last]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []
    parts = a.parts.split(",")
    if "timesfm" in parts:
        t = time.time(); f = scored(timesfm(panel, phase), phase)
        f.to_parquet(out / f"fc_{a.phase}_TimesFM.parquet", index=False); log.append(("TimesFM", round(time.time() - t, 1)))
    if "chronos" in parts:
        t = time.time(); f = scored(tsfm_run.run("c2-cov-xl", 0, panel, meta, cal, brent, phase, cfg, quantiles=QS), phase)
        f.to_parquet(out / f"fc_{a.phase}_Q-FM-c2-cov-xl.parquet", index=False); log.append(("Q-FM-c2-cov-xl", round(time.time() - t, 1)))
    if "stat" in parts:
        for name in ("AutoETS", "AutoARIMA", "SeasonalNaive"):
            t = time.time(); f = scored(stat_quantiles(name, panel, phase, a.n_jobs), phase)
            f.to_parquet(out / f"fc_{a.phase}_Q-{name}.parquet", index=False); log.append((f"Q-{name}", round(time.time() - t, 1)))
    pd.DataFrame(log, columns=["part", "sec"]).to_csv(out / f"prob_{a.phase}_log.csv", index=False)
    print("DONE", log, flush=True)


if __name__ == "__main__":
    main()
