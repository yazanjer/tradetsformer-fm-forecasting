"""Run TradeTSFormer variants under the rolling-origin protocol (same outputs as baselines.py)."""
import argparse, json, time, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import month, scored, metrics, summarise
from trackf.models.tradetsformer import train_and_forecast

ROOT = Path(__file__).resolve().parents[3]


def load_brent(aux_dir):
    b = pd.read_csv(Path(aux_dir) / "fred_DCOILBRENTEU.csv")
    b.columns = ["date", "brent"]
    b["brent"] = pd.to_numeric(b.brent, errors="coerce")
    b["ds"] = pd.to_datetime(b.date).dt.to_period("M").dt.to_timestamp()
    return b.dropna().groupby("ds", as_index=False).brent.mean()


def wdi_shares(panel, meta, aux_dir, train_end):
    """Coverage-adjusted annual targets for TOTAL series: mean (mirror/WDI) ratio over training years x WDI(year)."""
    tot = {}
    for fl, ind in (("X", "TM.VAL.MRCH.CD.WT"), ("M", "TX.VAL.MRCH.CD.WT")):
        j = json.loads((Path(aux_dir) / f"wdi_{ind}.json").read_text())
        tot[fl] = {int(x["date"]): x["value"] for x in j[1] if x["value"]}
    ty = int(train_end[:4])
    out = {}
    for _, r in meta[meta.kind == "TOTAL"].iterrows():
        s = panel[panel.unique_id == r.unique_id].copy(); s["yr"] = s.ds.dt.year
        ann = s.groupby("yr").y.agg(["sum", "size"]); ann = ann[ann["size"] == 12]["sum"]
        ratios = [ann[y] / tot[r.flow][y] for y in ann.index if y <= ty and y in tot[r.flow]]
        if not ratios:
            continue
        share = float(np.mean(ratios))
        for y in range(ann.index.min(), ty + 1):  # targets only for training years
            if y in tot[r.flow]:
                out[(r.unique_id, y)] = share * tot[r.flow][y]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--aux", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="val")
    ap.add_argument("--variant", default="full", help="name; overrides given with --set k=v,...")
    ap.add_argument("--set", default="")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--series-limit", type=int, default=None)
    ap.add_argument("--prior", default=None, help="parquet of ETS priors (stat_prior.py)")
    a = ap.parse_args()
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())
    cfg = json.loads((ROOT / "configs/gate3/tradetsformer.json").read_text())
    for kv in filter(None, a.set.split(",")):
        k, v = kv.split("="); cfg[k] = json.loads(v)
    if a.steps: cfg["steps"] = a.steps
    phase = proto["phases"][a.phase]
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    if a.series_limit:
        keep = meta.unique_id.tolist()[: a.series_limit]; panel = panel[panel.unique_id.isin(keep)]; meta = meta[meta.unique_id.isin(keep)]
    panel_in = panel[panel.ds <= month(phase["origins"][1])]
    cal = pd.read_csv(ROOT / "data_static/calendar_monthly.csv", parse_dates=["ds"])
    brent = load_brent(a.aux)
    brent = brent[brent.ds <= month(phase["origins"][1])]  # never pass Brent after the last origin
    share = wdi_shares(panel_in, meta, a.aux, phase["train_end"]) if cfg["lambda_agg"] > 0 else None
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else cfg["seeds"]
    prior = pd.read_parquet(a.prior) if (a.prior and cfg.get("use_prior")) else None
    if prior is not None:
        prior = prior[prior.origin <= month(phase["origins"][1])]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in seeds:
        t0 = time.time()
        fc = train_and_forecast(panel_in, meta, cal, brent, cfg, phase, seed, share, log=lambda m: print(f"[{a.variant} s{seed}] {m}", flush=True), prior=prior)
        fc = scored(fc, phase)
        per, _ = metrics(fc, panel, phase, proto["report_h"])
        summ = summarise(per, meta)
        tag = f"TTS-{a.variant}_s{seed}"
        fc.to_parquet(out / f"fc_{a.phase}_{tag}.parquet", index=False)
        per.to_csv(out / f"per_series_{a.phase}_{tag}.csv", index=False)
        summ.assign(model=f"TTS-{a.variant}", seed=seed).to_csv(out / f"summary_{a.phase}_{tag}.csv", index=False)
        row = summ[summ.group == "all"].iloc[0].to_dict()
        row.update({"model": f"TTS-{a.variant}", "seed": seed, "phase": a.phase, "sec": round(time.time() - t0, 1), "cfg": json.dumps(cfg)})
        runs.append(row)
        print("RUN", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "cfg"}), flush=True)
        pd.DataFrame(runs).to_csv(out / f"runs_{a.phase}__TTS-{a.variant}__s{a.seeds or 'cfg'}.csv", index=False)


if __name__ == "__main__":
    main()
