"""Precompute ETS prior forecasts (log1p scale) at every origin needed for training and evaluation.

For origin t, the prior for series i is AutoETS fitted on log1p(y_i) up to and including t, forecasting t+1..t+H.
Only data up to t enter each fit, so the prior carries no future information.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def compute(panel, origins, H, n_jobs, min_len=36):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS
    lg = panel[["unique_id", "ds", "y"]].copy(); lg["y"] = np.log1p(lg.y.clip(lower=0))
    out = []
    for o in origins:
        tr = lg[lg.ds <= o]
        n = tr.groupby("unique_id").size(); keep = n[n >= min_len].index
        tr = tr[tr.unique_id.isin(keep)]
        if tr.empty:
            continue
        fc = StatsForecast(models=[AutoETS(season_length=12)], freq="MS", n_jobs=n_jobs).forecast(df=tr, h=H).reset_index()
        fc = fc.rename(columns={"AutoETS": "prior"}); fc["origin"] = o
        out.append(fc[["unique_id", "origin", "ds", "prior"]])
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    import json, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--last-origin", required=True); ap.add_argument("--first-origin", default="2004-12")
    ap.add_argument("--h", type=int, default=12); ap.add_argument("--n-jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    p = pd.read_parquet(a.panel)
    last = pd.Timestamp(a.last_origin + "-01")
    p = p[p.ds <= last]
    origins = pd.date_range(pd.Timestamp(a.first_origin + "-01"), last, freq="MS")
    pr = compute(p, origins, a.h, a.n_jobs)
    pr.to_parquet(a.out, index=False)
    print("prior rows", len(pr), "origins", pr.origin.nunique())
