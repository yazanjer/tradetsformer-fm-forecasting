"""TradeTSFormer-FM: Chronos-2 adapted to the panel under the rolling-origin protocol.

Target: log1p(y). Known-future covariates: Hijri/fiscal calendar features. Past-only covariate: log Brent
(monthly mean), available up to the origin only. Optional cross-learning across all series, and optional
LoRA fine-tuning on windows that end by train_end. Forecasts (median) are inverted with expm1 and clipped at 0.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import month, origins, scored, metrics, summarise
from trackf.models.tradetsformer import CAL_COLS
from trackf.models.tts_run import load_brent

ROOT = Path(__file__).resolve().parents[3]


BRENT_COLS = ["brent_log"]
ROUTE2_COLS = ["brent_d3", "brent_d12"]


def is_export(item_ids):
    return pd.Series(item_ids).str.split("_").str[1].eq("M").values


def frames(panel, cal, brent, upto, covariates):
    """covariates: False | True (calendar + Brent for all series) | "route" (calendar only for import series,
    Brent only for export series; the other block set to 0) | "route2" ("route" plus 3- and 12-month log Brent changes)."""
    d = panel[panel.ds <= upto][["unique_id", "ds", "y"]].copy()
    d["target"] = np.log1p(d.y.clip(lower=0)); d = d.drop(columns="y")
    if covariates:
        d = d.merge(cal[["ds"] + CAL_COLS], on="ds", how="left")
        b = brent.sort_values("ds").copy(); b["brent_log"] = np.log(b.brent)
        b["brent_d3"] = b.brent_log - b.brent_log.shift(3); b["brent_d12"] = b.brent_log - b.brent_log.shift(12)
        bc = BRENT_COLS + (ROUTE2_COLS if covariates == "route2" else [])
        d = d.merge(b[["ds"] + bc], on="ds", how="left")
        for c in bc:
            d[c] = d.groupby("unique_id")[c].ffill().fillna(0.0)
        if covariates in ("route", "route2"):
            ex = is_export(d.unique_id)
            d.loc[~ex, bc] = 0.0
            d.loc[ex, CAL_COLS] = 0.0
    return d.rename(columns={"unique_id": "item_id", "ds": "timestamp"})


def future(panel_ids, cal, o, H, covariates=True):
    fut = pd.date_range(o + pd.DateOffset(months=1), periods=H, freq="MS")
    f = pd.MultiIndex.from_product([panel_ids, fut], names=["item_id", "timestamp"]).to_frame(index=False)
    f = f.merge(cal[["ds"] + CAL_COLS].rename(columns={"ds": "timestamp"}), on="timestamp", how="left")
    if covariates in ("route", "route2"):
        f.loc[is_export(f.item_id), CAL_COLS] = 0.0
    return f


def finetune(pipe, panel, cal, brent, phase, v, H, seed):
    import torch
    from chronos.chronos2.preprocess import from_data_frame
    torch.manual_seed(seed); np.random.seed(seed)
    tr = frames(panel, cal, brent, month(phase["train_end"]), True)
    inputs = from_data_frame(tr, target_columns=["target"], prediction_length=H, known_covariates_names=CAL_COLS,
                             id_column="item_id", timestamp_column="timestamp")
    return pipe.fit(inputs, prediction_length=H, finetune_mode=v["ft_mode"], learning_rate=v["lr"],
                    num_steps=v["steps"], batch_size=v["batch_size"], seed=seed,
                    output_dir=f"/tmp/c2ft_{seed}")


def run(variant, seed, panel, meta, cal, brent, phase, cfg, quantiles=None):
    """quantiles: optional list of levels; their forecasts are returned as columns q<level> (original scale)."""
    import torch
    from chronos import Chronos2Pipeline
    v = cfg["variants"][variant]; H = cfg["h"]
    pipe = Chronos2Pipeline.from_pretrained(cfg["model_id"], device_map="cpu", torch_dtype=torch.float32)
    if v["finetune"]:
        pipe = finetune(pipe, panel, cal, brent, phase, v, H, seed)
    ids = meta.unique_id.tolist()
    rows = []
    for o in origins(phase):
        df = frames(panel, cal, brent, o, v["covariates"])
        df = df[df.item_id.isin(ids)]
        fdf = future(df.item_id.unique(), cal, o, H, v["covariates"]) if v["covariates"] else None
        kw = dict(id_column="item_id", timestamp_column="timestamp", target="target", prediction_length=H,
                  quantile_levels=sorted(set([0.5] + list(quantiles or []))), context_length=v.get("context_length", cfg["context_length"]), batch_size=128)
        if v["cross_learning"] == "group":  # cross-learning within each partner-flow group
            grp = df.item_id.str.rsplit("_", n=1).str[0]
            parts = []
            for g in sorted(grp.unique()):
                ids_g = df.item_id[grp == g].unique()
                parts.append(pipe.predict_df(df[df.item_id.isin(ids_g)], future_df=None if fdf is None else fdf[fdf.item_id.isin(ids_g)],
                                             cross_learning=True, **kw))
            p = pd.concat(parts, ignore_index=True)
        else:
            p = pipe.predict_df(df, future_df=fdf, cross_learning=v["cross_learning"], **kw)
        col = "predictions" if "predictions" in p.columns else "0.5"
        p = p.rename(columns={"item_id": "unique_id", "timestamp": "ds"})
        p["origin"] = o
        p["h"] = ((p.ds.dt.year - o.year) * 12 + p.ds.dt.month - o.month).astype(int)
        p["yhat"] = np.clip(np.expm1(p[col].values), 0, None)
        qcols = []
        for q in quantiles or []:
            p[f"q{q}"] = np.clip(np.expm1(p[str(q)].values), 0, None); qcols.append(f"q{q}")
        rows.append(p[["unique_id", "ds", "origin", "h", "yhat"] + qcols])
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--aux", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="val"); ap.add_argument("--variant", required=True)
    ap.add_argument("--seeds", default="0"); ap.add_argument("--series-limit", type=int, default=None)
    a = ap.parse_args()
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())
    cfg = json.loads((ROOT / "configs/gate3/tsfm.json").read_text())
    phase = proto["phases"][a.phase]
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    if a.series_limit:
        keep = meta.unique_id.tolist()[: a.series_limit]; panel = panel[panel.unique_id.isin(keep)]; meta = meta[meta.unique_id.isin(keep)]
    last = month(phase["origins"][1])
    panel_in = panel[panel.ds <= last]
    cal = pd.read_csv(ROOT / "data_static/calendar_monthly.csv", parse_dates=["ds"])
    brent = load_brent(a.aux); brent = brent[brent.ds <= last]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        t0 = time.time()
        fc = scored(run(a.variant, seed, panel_in, meta, cal, brent, phase, cfg), phase)
        per, _ = metrics(fc, panel, phase, proto["report_h"]); summ = summarise(per, meta)
        tag = f"FM-{a.variant}_s{seed}"
        fc.to_parquet(out / f"fc_{a.phase}_{tag}.parquet", index=False); per.to_csv(out / f"per_series_{a.phase}_{tag}.csv", index=False)
        summ.assign(model=f"FM-{a.variant}", seed=seed).to_csv(out / f"summary_{a.phase}_{tag}.csv", index=False)
        row = summ[summ.group == "all"].iloc[0].to_dict(); row.update({"model": f"FM-{a.variant}", "seed": seed, "phase": a.phase, "sec": round(time.time() - t0, 1)})
        runs.append(row)
        print("RUN", json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()}), flush=True)
        pd.DataFrame(runs).to_csv(out / f"runs_{a.phase}__FM-{a.variant}__s{a.seeds}.csv", index=False)


if __name__ == "__main__":
    main()
