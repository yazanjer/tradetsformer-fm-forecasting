"""Equal-weight combination of saved forecasts (arithmetic mean on the original scale)."""
import sys, json
from pathlib import Path
import pandas as pd
from trackf.eval.protocol import metrics, summarise

ROOT = Path(__file__).resolve().parents[3]


def combine(files, name, panel_path, meta_path, out_dir, phase="val"):
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())
    fcs = [pd.read_parquet(f)[["unique_id", "ds", "origin", "h", "yhat"]] for f in files]
    fc = fcs[0].copy()
    for i, f in enumerate(fcs[1:], 1):
        fc = fc.merge(f, on=["unique_id", "ds", "origin", "h"], suffixes=("", f"_{i}"))
    fc["yhat"] = fc[[c for c in fc.columns if c.startswith("yhat")]].mean(axis=1)
    fc = fc[["unique_id", "ds", "origin", "h", "yhat"]]
    panel = pd.read_parquet(panel_path); meta = pd.read_csv(meta_path)
    per, _ = metrics(fc, panel, proto["phases"][phase], proto["report_h"])
    summ = summarise(per, meta)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(out / f"fc_{phase}_{name}.parquet", index=False)
    per.to_csv(out / f"per_series_{phase}_{name}.csv", index=False)
    row = summ[summ.group == "all"].iloc[0].to_dict(); row.update({"model": name, "seed": None, "phase": phase})
    pd.DataFrame([row]).to_csv(out / f"runs_{phase}__{name}__scfg.csv", index=False)
    return row


if __name__ == "__main__":
    print(combine(sys.argv[5:], sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]))
