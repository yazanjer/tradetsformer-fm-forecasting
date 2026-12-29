"""Rolling-origin evaluation protocol and metrics for ."""
import numpy as np
import pandas as pd


def month(s):
    return pd.Timestamp(s + "-01")


def origins(phase_cfg):
    a, b = phase_cfg["origins"]
    return list(pd.date_range(month(a), month(b), freq="MS"))


def scored(fc, phase_cfg):
    """Keep forecasts whose target month lies in the scoring year. fc: unique_id, origin, ds, h, yhat (original scale)."""
    return fc[fc.ds.dt.year == phase_cfg["score_year"]].copy()


def seasonal_scale(panel, train_end, m=12):
    tr = panel[panel.ds <= month(train_end)].sort_values(["unique_id", "ds"])
    sc = tr.groupby("unique_id")["y"].apply(lambda s: np.mean(np.abs(s.values[m:] - s.values[:-m])) if len(s) > m else np.nan)
    return sc.rename("scale")


def metrics(fc, panel, phase_cfg, report_h=(1, 3, 12), m=12):
    """Per-series metrics. fc must already be restricted to the scoring year."""
    act = panel.set_index(["unique_id", "ds"])["y"]
    d = fc.copy()
    d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values
    d["y_lag"] = act.reindex(list(zip(d.unique_id, d.ds - pd.DateOffset(months=m)))).values
    d["ae"] = (d.y - d.yhat).abs()
    d["se"] = (d.y - d.yhat) ** 2
    d["smape"] = np.where((d.y.abs() + d.yhat.abs()) > 0, 2 * d.ae / (d.y.abs() + d.yhat.abs()), 0.0)
    d["ape"] = np.where(d.y > 0, d.ae / d.y.where(d.y > 0), np.nan)
    tol = 1e-6 * (d.y_lag.abs() + 1.0)  # forecasts equal to last year's value carry no direction
    fd = np.where((d.yhat - d.y_lag).abs() <= tol, 0.0, np.sign(d.yhat - d.y_lag))
    d["dir"] = (fd == np.sign(d.y - d.y_lag)).astype(float)
    sc = seasonal_scale(panel, phase_cfg["train_end"], m)
    g = d.groupby("unique_id")
    out = pd.DataFrame({"MAE": g.ae.mean(), "RMSE": np.sqrt(g.se.mean()), "sMAPE": g.smape.mean(),
                        "MAPE": g.ape.mean(), "DirAcc": g.dir.mean(), "n": g.size()})
    out = out.join(sc)
    out["MASE"] = out.MAE / out.scale
    for h in report_h:
        gh = d[d.h == h].groupby("unique_id").ae.mean()
        out[f"MASE_h{h}"] = gh / out.scale
    return out.reset_index(), d


def summarise(per_series, meta):
    x = per_series.merge(meta[["unique_id", "partner", "flow", "kind"]], on="unique_id")
    x = x[np.isfinite(x.MASE)]
    x["group"] = np.where(x.kind == "TOTAL", "total", np.where(x.flow == "X", "imports_series", "exports_series"))
    cols = ["MASE", "MASE_h1", "MASE_h3", "MASE_h12", "sMAPE", "MAPE", "DirAcc"]
    allr = x[cols].mean().to_dict(); allr["group"] = "all"; allr["n_series"] = len(x)
    rows = [allr]
    for gname, gg in x.groupby("group"):
        r = gg[cols].mean().to_dict(); r["group"] = gname; r["n_series"] = len(gg); rows.append(r)
    r = x[cols].median().to_dict(); r["group"] = "all_median"; r["n_series"] = len(x); rows.append(r)
    return pd.DataFrame(rows)
