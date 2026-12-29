"""Aggregate run files into result tables (mean +/- SD over seeds) and pilot decisions."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["MASE", "MASE_h1", "MASE_h3", "MASE_h12", "sMAPE", "DirAcc"]


def table(runs):
    g = runs.groupby("model")
    rows = []
    for m, d in g:
        r = {"model": m, "n_seeds": d.seed.notna().sum() if d.seed.notna().any() else 0}
        for c in COLS:
            r[c] = d[c].mean(); r[c + "_sd"] = d[c].std(ddof=1) if len(d) > 1 else 0.0
        rows.append(r)
    return pd.DataFrame(rows).sort_values("MASE").reset_index(drop=True)


def to_markdown(t):
    lines = ["| Model | Seeds | MASE | MASE h=1 | MASE h=3 | MASE h=12 | sMAPE | DirAcc |", "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        f = lambda c: f"{r[c]:.3f}" + (f" ± {r[c + '_sd']:.3f}" if r["n_seeds"] > 1 else "")
        lines.append(f"| {r.model} | {int(r.n_seeds) or '-'} | {f('MASE')} | {f('MASE_h1')} | {f('MASE_h3')} | {f('MASE_h12')} | {f('sMAPE')} | {f('DirAcc')} |")
    return "\n".join(lines)


def pilot_decision(pilot_runs, baseline_table, factor=0.95):
    best = baseline_table.iloc[0]
    thr = factor * best.MASE
    per_seed = pilot_runs[["seed", "MASE"]].to_dict("records")
    go = all(r["MASE"] <= thr for r in per_seed)
    return {"comparator": best.model, "comparator_MASE": float(best.MASE), "threshold": float(thr),
            "pilot_MASE_by_seed": per_seed, "decision": "GO" if go else "NO-GO"}


if __name__ == "__main__":
    t = table(pd.read_csv(sys.argv[1])); print(to_markdown(t))
