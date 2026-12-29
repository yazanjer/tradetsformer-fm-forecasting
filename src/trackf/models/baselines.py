"""Gate 2 baselines on the panel under the rolling-origin protocol.

Statistical models are refitted at every origin on data up to the origin. Deep (global) models are trained
once on data up to train_end and then forecast from every origin with inputs ending at that origin.
All models work on log1p(y); forecasts are inverted and clipped at zero before scoring.
"""
import argparse, json, os, time, logging, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import month, origins, scored, metrics, summarise

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)


def to_log(df):
    d = df[["unique_id", "ds", "y"]].copy(); d["y"] = np.log1p(d.y.clip(lower=0)); return d


def inv(x):
    return np.clip(np.expm1(x), 0, None)


def run_statistical(name, panel, phase, H, n_jobs):
    from statsforecast import StatsForecast
    from statsforecast.models import SeasonalNaive, AutoETS, AutoARIMA
    lg = to_log(panel)
    out = []
    for o in origins(phase):
        tr = lg[lg.ds <= o]
        if name == "Prophet":
            fc = run_prophet(tr, H, n_jobs)
        else:
            mdl = {"SeasonalNaive": SeasonalNaive(season_length=12), "AutoETS": AutoETS(season_length=12),
                   "AutoARIMA": AutoARIMA(season_length=12)}[name]
            sf = StatsForecast(models=[mdl], freq="MS", n_jobs=n_jobs)
            fc = sf.forecast(df=tr, h=H).reset_index()
            fc = fc.rename(columns={[c for c in fc.columns if c not in ("unique_id", "ds", "index")][0]: "yhat_log"})
        fc["origin"] = o
        out.append(fc[["unique_id", "ds", "origin", "yhat_log"]])
    fc = pd.concat(out)
    fc["h"] = ((fc.ds.dt.year - fc.origin.dt.year) * 12 + fc.ds.dt.month - fc.origin.dt.month).astype(int)
    fc["yhat"] = inv(fc.yhat_log)
    return fc


def _prophet_one(args):
    uid, g, H = args
    from prophet import Prophet
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(g[["ds", "y"]])
    fut = m.make_future_dataframe(periods=H, freq="MS").tail(H)
    p = m.predict(fut)
    return pd.DataFrame({"unique_id": uid, "ds": p.ds.values, "yhat_log": p.yhat.values})


def run_prophet(tr, H, n_jobs):
    from multiprocessing import Pool
    jobs = [(u, g, H) for u, g in tr.groupby("unique_id")]
    with Pool(n_jobs) as pool:
        res = pool.map(_prophet_one, jobs)
    return pd.concat(res)


def build_deep(name, kw, common, H, seed, n_series):
    name = name.split("@")[0]
    import neuralforecast.models as M
    from neuralforecast.losses.pytorch import MAE, DistributionLoss
    base = dict(h=H, random_seed=seed, enable_progress_bar=False, enable_model_summary=False, logger=False,
                accelerator="cpu", **common)
    prm = {**base, **dict(kw)}  # entries of the model config override the common settings
    if name == "DeepAR":
        prm["scaler_type"] = "robust"
        return M.DeepAR(loss=DistributionLoss("StudentT", level=[80]), **prm)
    if name == "iTransformer":
        return M.iTransformer(n_series=n_series, loss=MAE(), **prm)
    return getattr(M, name)(loss=MAE(), **prm)


def run_deep(name, kw, common, panel, phase, H, seed):
    kw = dict(kw); val_size = kw.pop("val_size", 0)
    from neuralforecast import NeuralForecast
    lg = to_log(panel)
    multivariate = name.split("@")[0] == "iTransformer"
    if multivariate:  # align all series on one calendar; months before a partner's start are masked
        full = pd.MultiIndex.from_product([lg.unique_id.unique(), pd.date_range(lg.ds.min(), lg.ds.max(), freq="MS")], names=["unique_id", "ds"])
        lg = lg.set_index(["unique_id", "ds"]).reindex(full).reset_index()
        lg["available_mask"] = lg.y.notna().astype(float)
        lg["y"] = lg.y.fillna(0.0)
    tr = lg[lg.ds <= month(phase["train_end"])]
    nf = NeuralForecast(models=[build_deep(name, kw, common, H, seed, lg.unique_id.nunique())], freq="MS")
    nf.fit(df=tr, val_size=val_size)  # val_size > 0: early stopping on the last months up to train_end
    out = []
    for o in origins(phase):
        fc = nf.predict(df=lg[lg.ds <= o]).reset_index()
        col = [c for c in fc.columns if c not in ("unique_id", "ds", "index") and "-lo-" not in c and "-hi-" not in c][0]
        fc = fc.rename(columns={col: "yhat_log"})
        fc["origin"] = o
        out.append(fc[["unique_id", "ds", "origin", "yhat_log"]])
    fc = pd.concat(out)
    fc["h"] = ((fc.ds.dt.year - fc.origin.dt.year) * 12 + fc.ds.dt.month - fc.origin.dt.month).astype(int)
    fc["yhat"] = inv(fc.yhat_log)
    return fc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="val")
    ap.add_argument("--models", default="all")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="override for smoke tests")
    ap.add_argument("--series-limit", type=int, default=None, help="smoke tests only")
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[3]
    proto = json.loads((root / "configs/gate2/protocol.json").read_text())
    bcfg = json.loads((root / os.environ.get("BASELINES_CFG", "configs/gate2/baselines.json")).read_text())
    phase = proto["phases"][a.phase]; H = proto["h"]
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    if a.series_limit:
        keep = meta.unique_id.tolist()[: a.series_limit]; panel = panel[panel.unique_id.isin(keep)]; meta = meta[meta.unique_id.isin(keep)]
    end_needed = month(phase["origins"][1])
    panel_in = panel[panel.ds <= end_needed]  # nothing after the last origin is ever passed to a model
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else bcfg["seeds"]
    names = bcfg["statistical"] + list(bcfg["deep"]) if a.models == "all" else a.models.split(",")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = []
    for name in names:
        reps = [None] if name in bcfg["statistical"] else seeds
        for seed in reps:
            t0 = time.time()
            if seed is None:
                fc = run_statistical(name, panel_in, phase, H, a.n_jobs)
            else:
                kw = dict(bcfg["deep"][name])
                if a.max_steps: kw["max_steps"] = a.max_steps
                fc = run_deep(name, kw, bcfg["common"], panel_in, phase, H, seed)
            fc = scored(fc, phase)
            per, _ = metrics(fc, panel, phase, proto["report_h"])
            summ = summarise(per, meta)
            tag = f"{name}" + (f"_s{seed}" if seed is not None else "")
            fc.to_parquet(out / f"fc_{a.phase}_{tag}.parquet", index=False)
            per.to_csv(out / f"per_series_{a.phase}_{tag}.csv", index=False)
            row = summ[summ.group == "all"].iloc[0].to_dict()
            row.update({"model": name, "seed": seed, "phase": a.phase, "sec": round(time.time() - t0, 1)})
            runs.append(row)
            summ.assign(model=name, seed=seed).to_csv(out / f"summary_{a.phase}_{tag}.csv", index=False)
            print("RUN", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            pd.DataFrame(runs).to_csv(out / f"runs_{a.phase}__{a.models.replace(',', '-')}__s{a.seeds or 'cfg'}.csv", index=False)


if __name__ == "__main__":
    main()
