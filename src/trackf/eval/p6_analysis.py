"""Pilot P6 analysis: ens-half with the Chronos-2 member replaced by a covariate-routing variant.

Candidates: R1 = 0.5 FM-c2-route-xl + 0.25 AutoETS + 0.25 AutoARIMA; R2 = same with FM-c2-route2-xl.
Gate (pilot log, P6): MASE <= 0.98 x ens-half and Holm-adjusted DM-HLN p < 0.05 (candidate better).
Also reported: each routed FM member against FM-c2-xl (no covariates) and FM-c2-cov-xl (all covariates).
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import metrics, summarise
from trackf.eval.final import load_forecasts, ensemble, scaled_errors, dm_test, holm, ENSEMBLES, MAIN, K

ROOT = Path(__file__).resolve().parents[3]
CANDS = {"R1 ens-route": "FM-c2-route-xl", "R2 ens-route2": "FM-c2-route2-xl"}


def score(fc, panel, ph, meta, proto):
    per, _ = metrics(fc, panel, ph, proto["report_h"]); s = summarise(per, meta)
    r = s[s.group == "all"].iloc[0][["MASE", "MASE_h1", "MASE_h3", "MASE_h12", "sMAPE", "DirAcc"]].to_dict()
    r["median_MASE"] = per.MASE[np.isfinite(per.MASE)].median()
    for g in ("imports_series", "exports_series", "total"):
        q = s[s.group == g]; r[f"MASE_{g}"] = float(q.MASE.iloc[0]) if len(q) else np.nan
    return r, per.set_index("unique_id").MASE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="val"); ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--fc-dirs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text()); ph = proto["phases"][a.phase]
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    fcs = {k[0]: v for k, v in load_forecasts(a.fc_dirs, a.phase).items() if k[1] in (None, 1)}
    cand = {MAIN: ensemble({(m, None): fcs[m] for m in ENSEMBLES[MAIN]}, ENSEMBLES[MAIN])}
    for name, fm in CANDS.items():
        cand[name] = ensemble({(m, None): fcs[m] for m in (fm, "AutoETS", "AutoARIMA")}, {fm: 0.5, "AutoETS": 0.25, "AutoARIMA": 0.25})
    for m in ("FM-c2-xl", "FM-c2-cov-xl", *CANDS.values()):
        cand[m] = fcs[m]
    rows = []
    rmain, pmain = score(cand[MAIN], panel, ph, meta, proto); rmain["model"] = MAIN; rows.append(rmain)
    emain = scaled_errors(cand[MAIN], panel, ph)
    for name in list(CANDS) + ["FM-c2-xl", "FM-c2-cov-xl", *CANDS.values()]:
        r, pser = score(cand[name], panel, ph, meta, proto); r["model"] = name
        if name in CANDS:
            dbar, dm, p, T = dm_test(scaled_errors(cand[name], panel, ph), emain)
            diff = (pmain - pser).replace([np.inf, -np.inf], np.nan).dropna()
            r.update(DM_HLN=dm, DM_p=p, wins=int((diff > 0).sum()), rel_to_main=r["MASE"] / rmain["MASE"])
        if name in CANDS.values():  # routed member vs the no-covariate member
            dbar, dm, p, T = dm_test(scaled_errors(cand[name], panel, ph), scaled_errors(cand["FM-c2-xl"], panel, ph))
            r.update(DM_vs_c2xl=dm, p_vs_c2xl=p)
        rows.append(r)
    t = pd.DataFrame(rows)
    m = t.model.isin(list(CANDS))
    t.loc[m, "DM_p_holm"] = holm(t.loc[m, "DM_p"].values)
    t["GO"] = m & (t.MASE <= 0.98 * rmain["MASE"]) & (t.DM_p_holm < 0.05) & (t.DM_HLN > 0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t.to_csv(out / f"p6_{a.phase}.csv", index=False)
    pd.set_option("display.width", 250); print(t.round(4).to_string())


if __name__ == "__main__":
    main()
