"""Build the monthly mirror panel from the Gate 1 Comtrade cache.

Series: partner x flow x {selected HS chapters, OTHER, TOTAL}. Chapters are selected per partner-flow as the
smallest set covering `value_share` of value over the selection window (start .. selection_end), so that
selection uses training data only. Within a reported month, an absent chapter is a zero flow.
"""
import json, glob
from pathlib import Path
import pandas as pd


def load_cache(cache_dir):
    rows = []
    for f in glob.glob(str(Path(cache_dir) / "raw" / "*.json")):
        r = json.loads(Path(f).read_text())
        p = r["params"]
        if r["freq"] != "M" or p.get("cmdCode") != "AG2" or r["status"] != 200:
            continue
        per = str(p["period"])
        d = r["data"] or []
        rows.append({"reporter": p["reporterCode"], "flow": p["flowCode"], "period": per, "reported": bool(d)})
        for x in d:
            rows.append({"reporter": p["reporterCode"], "flow": p["flowCode"], "period": per, "reported": True,
                         "chapter": x["cmdCode"], "value": float(x.get("primaryValue") or 0.0)})
    return pd.DataFrame(rows)


def build_panel(cache_dir, cfg):
    raw = load_cache(cache_dir)
    raw["ds"] = pd.to_datetime(raw["period"], format="%Y%m")
    end = pd.Timestamp(cfg["end"] + "-01")
    sel_end = pd.Timestamp(cfg["selection_end"] + "-01")
    out, meta = [], []
    for pname, pc in cfg["partners"].items():
        start = pd.Timestamp(pc["start"] + "-01")
        for fl in cfg["flows"]:
            sub = raw[(raw.reporter == pc["reporter"]) & (raw.flow == fl) & (raw.ds >= start) & (raw.ds <= end)]
            months = pd.date_range(start, end, freq="MS")
            reported = set(sub.loc[sub.reported, "ds"])
            missing = [m for m in months if m not in reported]
            if missing:
                raise ValueError(f"{pname}_{fl}: unreported months inside window: {[m.strftime('%Y-%m') for m in missing][:10]}")
            v = sub.dropna(subset=["chapter"]).pivot_table(index="ds", columns="chapter", values="value", aggfunc="sum")
            v = v.reindex(months).fillna(0.0)
            share = v.loc[:sel_end].sum().sort_values(ascending=False)
            cum = share.cumsum() / share.sum()
            chosen = list(cum.index[: int((cum < cfg["value_share"]).sum()) + 1])
            series = {f"{pname}_{fl}_HS{c}": v[c] for c in chosen}
            rest = [c for c in v.columns if c not in chosen]
            if cfg["include_other"] and rest:
                series[f"{pname}_{fl}_OTHER"] = v[rest].sum(axis=1)
            if cfg["include_total"]:
                series[f"{pname}_{fl}_TOTAL"] = v.sum(axis=1)
            for uid, s in series.items():
                out.append(pd.DataFrame({"unique_id": uid, "ds": s.index, "y": s.values}))
                kind = uid.split("_")[-1]
                meta.append({"unique_id": uid, "partner": pname, "flow": fl, "kind": kind,
                             "n_months": len(s), "zero_months": int((s == 0).sum()),
                             "sel_share": float(share.get(kind[2:], 0) / share.sum()) if kind.startswith("HS") else None})
    panel = pd.concat(out, ignore_index=True)
    return panel, pd.DataFrame(meta)


if __name__ == "__main__":
    import sys
    cfg = json.loads(Path(sys.argv[2]).read_text())
    p, m = build_panel(sys.argv[1], cfg)
    Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
    p.to_parquet(Path(sys.argv[3]) / "panel.parquet", index=False)
    m.to_csv(Path(sys.argv[3]) / "panel_meta.csv", index=False)
    print(len(m), "series;", len(p), "rows")
    print(m.groupby(["partner", "flow"]).size().to_string())
