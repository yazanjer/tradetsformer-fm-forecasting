"""Final F-I analysis: per-model tables (mean +/- SD over seeds), ensembles, ablations,
Diebold-Mariano tests (Harvey-Leybourne-Newbold correction, Newey-West variance) and series-level paired tests."""
import argparse, glob, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from trackf.eval.protocol import metrics, summarise, seasonal_scale

ROOT = Path(__file__).resolve().parents[3]
K = ["unique_id", "ds", "origin", "h"]
ENSEMBLES = {  # name: {component model: weight}
    "Comb-ETS-ARIMA": {"AutoETS": 0.5, "AutoARIMA": 0.5},
    "TradeTSFormer-FM (ens-half)": {"FM-c2-cov-xl": 0.5, "AutoETS": 0.25, "AutoARIMA": 0.25},
    "ens3": {"FM-c2-cov-xl": 1 / 3, "AutoETS": 1 / 3, "AutoARIMA": 1 / 3},
    "ens-half w/o covariates": {"FM-c2-xl": 0.5, "AutoETS": 0.25, "AutoARIMA": 0.25},
    "ens-half w/o cross-learning": {"FM-c2-cov": 0.5, "AutoETS": 0.25, "AutoARIMA": 0.25},
}
MAIN = "TradeTSFormer-FM (ens-half)"


def load_forecasts(dirs, phase):
    fcs = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "**" / f"fc_{phase}_*.parquet"), recursive=True):
            tag = re.sub(rf"^fc_{phase}_", "", Path(f).stem)
            if tag.startswith(("diag", "Comb", "Q-")):
                continue
            m = re.match(r"(.+?)(?:_s(\d+))?$", tag)
            fcs[(m.group(1), int(m.group(2)) if m.group(2) else None)] = pd.read_parquet(f)[K + ["yhat"]]
    return fcs


def ensemble(fcs, weights):
    parts = []
    for comp, w in weights.items():
        keys = [k for k in fcs if k[0] == comp]
        if not keys:
            return None
        f = sum(fcs[k].set_index(K).yhat for k in keys) / len(keys)  # seed-mean if several seeds
        parts.append(w * f)
    out = sum(parts).rename("yhat").reset_index()
    return out.dropna()


def scaled_errors(fc, panel, phase_cfg):
    act = panel.set_index(["unique_id", "ds"]).y
    sc = seasonal_scale(panel, phase_cfg["train_end"])
    d = fc.copy()
    d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values
    d["se"] = (d.y - d.yhat).abs() / d.unique_id.map(sc)
    return d[np.isfinite(d.se)]


def dm_test(e1, e2, lag=2):
    """e1, e2: scaled absolute errors (main, other) aligned on K. Loss differential averaged by target month."""
    m = e1.merge(e2, on=K, suffixes=("_a", "_b"))
    d = (m.se_b - m.se_a).groupby(m.ds).mean().sort_index().values   # positive = main better
    T = len(d); dbar = d.mean()
    g = [np.mean((d[k:] - dbar) * (d[:T - k] - dbar)) for k in range(lag + 1)]
    v = (g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))) / T
    dm = dbar / np.sqrt(v) if v > 0 else np.nan
    h = 1
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(abs(hln), df=T - 1)
    return dbar, hln, p, T


def dm_fixed_m(e1, e2, m=None):
    """Diebold-Mariano test with fixed-m weighted periodogram variance (Coroneo and Iacone, 2020):
    sigma^2 = (2 pi / m) sum_{j=1..m} I(lambda_j), statistic sqrt(T) dbar / sigma ~ t(2m); m = floor(T^(1/3))."""
    mm = e1.merge(e2, on=K, suffixes=("_a", "_b"))
    d = (mm.se_b - mm.se_a).groupby(mm.ds).mean().sort_index().values
    T = len(d); m = m or max(1, int(np.floor(T ** (1 / 3)))); dbar = d.mean()
    t = np.arange(1, T + 1)
    I = [np.abs(np.sum((d - dbar) * np.exp(-1j * 2 * np.pi * j / T * t))) ** 2 / (2 * np.pi * T) for j in range(1, m + 1)]
    s2 = 2 * np.pi / m * np.sum(I)
    stat = np.sqrt(T) * dbar / np.sqrt(s2) if s2 > 0 else np.nan
    return stat, 2 * stats.t.sf(abs(stat), df=2 * m), m


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); n = len(ps); adj = np.empty(n); run = 0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (n - i) * ps[j])); adj[j] = run
    return adj


def run(dirs, phase, out):
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text()); ph = proto["phases"][phase]
    panel = pd.read_parquet(dirs["panel"]); meta = pd.read_csv(dirs["meta"])
    fcs = load_forecasts(dirs["fc"], phase)
    for name, w in ENSEMBLES.items():
        e = ensemble(fcs, w)
        if e is not None:
            fcs[(name, None)] = e
    rows, per_all = [], {}
    for (model, seed), fc in sorted(fcs.items(), key=lambda x: (x[0][0], x[0][1] or 0)):
        per, _ = metrics(fc, panel, ph, proto["report_h"]); s = summarise(per, meta)
        r = s[s.group == "all"].iloc[0].to_dict(); r["median_MASE"] = per.MASE[np.isfinite(per.MASE)].median()
        for g in ("imports_series", "exports_series", "total"):
            q = s[s.group == g]; r[f"MASE_{g}"] = float(q.MASE.iloc[0]) if len(q) else np.nan
        r.update(model=model, seed=seed); rows.append(r)
        per_all.setdefault(model, []).append(per.set_index("unique_id").MASE)
    runs = pd.DataFrame(rows)
    cols = ["MASE", "median_MASE", "MASE_h1", "MASE_h3", "MASE_h12", "sMAPE", "DirAcc", "MASE_imports_series", "MASE_exports_series", "MASE_total"]
    tab = runs.groupby("model").agg({**{c: ["mean", "std"] for c in cols}, "seed": "count"})
    tab.columns = [f"{a}_{b}" if b not in ("mean",) else a for a, b in tab.columns]
    tab = tab.rename(columns={"seed_count": "n_seeds"}).sort_values("MASE").reset_index()
    # significance vs main
    sig = []
    if (MAIN, None) in fcs:
        emain = scaled_errors(fcs[(MAIN, None)], panel, ph)
        main_ser = pd.concat(per_all[MAIN], axis=1).mean(axis=1)
        for model in tab.model:
            if model == MAIN:
                continue
            keys = [k for k in fcs if k[0] == model]
            other = sum(fcs[k].set_index(K).yhat for k in keys) / len(keys)
            eo = scaled_errors(other.rename("yhat").reset_index(), panel, ph)
            dbar, dm, p, T = dm_test(emain, eo)
            fm_stat, fm_p, fm_m = dm_fixed_m(emain, eo)
            os_ = pd.concat(per_all[model], axis=1).mean(axis=1)
            j = pd.concat([main_ser, os_], axis=1, keys=["a", "b"]).replace([np.inf, -np.inf], np.nan).dropna()
            diff = j.b - j.a
            w = stats.wilcoxon(diff) if (diff != 0).any() else None
            rng = np.random.default_rng(0)
            boot = [diff.sample(len(diff), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
            sig.append({"vs": model, "mean_loss_diff": dbar, "DM_HLN": dm, "DM_p": p, "T": T, "DM_fixedm": fm_stat, "DM_fixedm_p": fm_p, "fixedm_m": fm_m,
                        "series_MASE_diff_mean": diff.mean(), "boot_CI_low": np.percentile(boot, 2.5), "boot_CI_high": np.percentile(boot, 97.5),
                        "wins": int((diff > 0).sum()), "n_series": len(diff), "wilcoxon_p": w.pvalue if w else np.nan})
        sig = pd.DataFrame(sig)
        if len(sig):
            sig["DM_p_holm"] = holm(sig.DM_p.fillna(1).values); sig["DM_fixedm_p_holm"] = holm(sig.DM_fixedm_p.fillna(1).values); sig["wilcoxon_p_holm"] = holm(sig.wilcoxon_p.fillna(1).values)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / f"runs_{phase}_final.csv", index=False); tab.to_csv(out / f"table_{phase}.csv", index=False)
    if len(sig):
        sig.to_csv(out / f"significance_{phase}.csv", index=False)
    return tab, sig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True); ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--fc-dirs", nargs="+", required=True)
    a = ap.parse_args()
    t, s = run({"panel": a.panel, "meta": a.meta, "fc": a.fc_dirs}, a.phase, a.out)
    pd.set_option("display.width", 250)
    print(t[["model", "n_seeds", "MASE", "MASE_std", "median_MASE", "MASE_h1", "MASE_h12"]].round(4).to_string())
    if len(s): print(s[["vs", "DM_HLN", "DM_p", "DM_p_holm", "series_MASE_diff_mean", "boot_CI_low", "boot_CI_high", "wins", "wilcoxon_p_holm"]].round(4).to_string())
