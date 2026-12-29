"""P7 analysis: TimesFM baseline, gate for TimesFM ensembles (validation), probabilistic scores (both years).

Point part (phase given): T1 = 0.5 TimesFM + 0.25 AutoETS + 0.25 AutoARIMA; T2 = 0.25 Chronos-2 (cov., CL) + 0.25 TimesFM
+ 0.25 AutoETS + 0.25 AutoARIMA; compared with ens-half (DM-HLN, Holm over T1/T2; gate as pilot log P7).
--no-ensembles suppresses T1/T2 (used for the test year before GO and approval).
Probabilistic part: scaled quantile loss SQL = mean over levels q of 2 * pinball_q / scale (equals MASE for the median
alone), averaged per series over scored origin-horizon pairs, then over series; coverage of the [0.1, 0.9] interval.
TradeTSFormer-FM quantiles: weighted quantile averaging (0.5 / 0.25 / 0.25).
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import metrics, summarise, seasonal_scale
from trackf.eval.final import scaled_errors, dm_test, dm_fixed_m, holm, K

ROOT = Path(__file__).resolve().parents[3]
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load(d, phase, name):
    f = glob.glob(str(Path(d) / "**" / f"fc_{phase}_{name}.parquet"), recursive=True)
    return pd.read_parquet(f[0]) if f else None


def combo(parts):
    """parts: list of (weight, frame). Weighted average of yhat and of every q column present in all frames."""
    cols = ["yhat"] + [c for c in parts[0][1].columns if c.startswith("q")]
    cols = [c for c in cols if all(c in f.columns for _, f in parts)]
    out = None
    for w, f in parts:
        x = f.set_index(K)[cols] * w
        out = x if out is None else out.add(x, fill_value=np.nan)
    return out.dropna().reset_index()


def prob_scores(fc, panel, ph):
    act = panel.set_index(["unique_id", "ds"]).y
    sc = seasonal_scale(panel, ph["train_end"])
    d = fc.copy(); d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values; d["scale"] = d.unique_id.map(sc)
    d = d[np.isfinite(d.scale) & (d.scale > 0) & d.y.notna()]
    pl = 0
    for q in QS:
        e = d.y - d[f"q{q}"]; pl = pl + 2 * np.maximum(q * e, (q - 1) * e)
    d["sql"] = pl / len(QS) / d.scale
    d["cov80"] = ((d.y >= d["q0.1"]) & (d.y <= d["q0.9"])).astype(float)
    g = d.groupby("unique_id")
    per = pd.DataFrame({"SQL": g.sql.mean(), "cov80": g.cov80.mean()})
    return {"SQL": per.SQL.mean(), "median_SQL": per.SQL.median(), "coverage80": per.cov80.mean()}, per.SQL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True); ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--p7-dir", required=True); ap.add_argument("--fc-dirs", nargs="+", required=True, help="dirs with AutoETS, AutoARIMA, FM-c2-cov-xl point forecasts")
    ap.add_argument("--out", required=True); ap.add_argument("--no-ensembles", action="store_true")
    a = ap.parse_args()
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text()); ph = proto["phases"][a.phase]
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    pt = {}
    for n in ("AutoETS", "AutoARIMA"):
        pt[n] = next(f for d in a.fc_dirs if (f := load(d, a.phase, n)) is not None)
    pt["FM-c2-cov-xl"] = next(f for d in a.fc_dirs if (f := load(d, a.phase, "FM-c2-cov-xl_s1")) is not None)
    pt["TimesFM"] = load(a.p7_dir, a.phase, "TimesFM")
    main_fc = combo([(0.5, pt["FM-c2-cov-xl"]), (0.25, pt["AutoETS"]), (0.25, pt["AutoARIMA"])])
    cand = {"TimesFM": pt["TimesFM"]}
    if not a.no_ensembles:
        cand["T1 0.5 TimesFM + ETS + ARIMA"] = combo([(0.5, pt["TimesFM"]), (0.25, pt["AutoETS"]), (0.25, pt["AutoARIMA"])])
        cand["T2 Chronos-2 + TimesFM + ETS + ARIMA"] = combo([(0.25, pt["FM-c2-cov-xl"]), (0.25, pt["TimesFM"]), (0.25, pt["AutoETS"]), (0.25, pt["AutoARIMA"])])
    emain = scaled_errors(main_fc[K + ["yhat"]], panel, ph)
    rows = []
    for name, fc in [("TradeTSFormer-FM (ens-half)", main_fc)] + list(cand.items()):
        per, _ = metrics(fc[K + ["yhat"]], panel, ph, proto["report_h"]); s = summarise(per, meta)
        r = s[s.group == "all"].iloc[0][["MASE", "MASE_h1", "MASE_h3", "MASE_h12", "sMAPE", "DirAcc"]].to_dict()
        r["median_MASE"] = per.MASE[np.isfinite(per.MASE)].median(); r["model"] = name
        if name != "TradeTSFormer-FM (ens-half)":
            eo = scaled_errors(fc[K + ["yhat"]], panel, ph)
            _, dm, p, _ = dm_test(emain, eo)      # positive = ens-half better
            fs, fp, _ = dm_fixed_m(emain, eo)
            r.update(DM_HLN_vs_main=dm, DM_p=p, DM_fixedm_vs_main=fs, DM_fixedm_p=fp)
        rows.append(r)
    t = pd.DataFrame(rows)
    g = t.model.str.startswith("T1") | t.model.str.startswith("T2")
    if g.any():
        t.loc[g, "DM_p_holm"] = holm(t.loc[g, "DM_p"].values)
        t["GO"] = g & (t.MASE <= 0.98 * t.MASE.iloc[0]) & (t.DM_p_holm < 0.05) & (t.DM_HLN_vs_main < 0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t.to_csv(out / f"p7_point_{a.phase}.csv", index=False)
    # probabilistic
    q = {n: load(a.p7_dir, a.phase, f"Q-{n}") for n in ("FM-c2-cov-xl", "AutoETS", "AutoARIMA", "SeasonalNaive")}
    q["TimesFM"] = pt["TimesFM"]
    q["TradeTSFormer-FM (ens-half)"] = combo([(0.5, q["FM-c2-cov-xl"]), (0.25, q["AutoETS"]), (0.25, q["AutoARIMA"])])
    q["Comb-ETS-ARIMA"] = combo([(0.5, q["AutoETS"]), (0.5, q["AutoARIMA"])])
    prow, pser = [], {}
    for n, fc in q.items():
        r, ser = prob_scores(fc, panel, ph); r["model"] = n; prow.append(r); pser[n] = ser
    pr = pd.DataFrame(prow).sort_values("SQL")
    base = pser["TradeTSFormer-FM (ens-half)"]
    from scipy import stats
    for i, rr in pr.iterrows():
        if rr.model != "TradeTSFormer-FM (ens-half)":
            j = pd.concat([base, pser[rr.model]], axis=1).dropna(); dlt = j.iloc[:, 1] - j.iloc[:, 0]
            pr.loc[i, "wilcoxon_p"] = stats.wilcoxon(dlt).pvalue; pr.loc[i, "wins_main"] = int((dlt > 0).sum())
    m = pr.wilcoxon_p.notna(); pr.loc[m, "wilcoxon_p_holm"] = holm(pr.loc[m, "wilcoxon_p"].values)
    pr.to_csv(out / f"p7_prob_{a.phase}.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.round(4).to_string()); print(pr.round(4).to_string())


if __name__ == "__main__":
    main()
