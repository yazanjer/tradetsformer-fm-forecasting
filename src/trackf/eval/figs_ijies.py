"""Additional result figures for the IJIES manuscript, built only from recorded forecasts and result CSVs.

Inputs: forecast directories of the test (and validation) phase, panel and meta, experiments/final/*.csv,
experiments/pilots/p7/p7_prob_*.csv. Outputs: manuscript_ijies/figures/fig_*.pdf and .png (300 dpi).
Usage: PYTHONPATH=src python -m trackf.eval.figs_ijies --panel P --meta M --val-dirs ... --test-dirs ...
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trackf.eval.protocol import metrics
from trackf.eval.final import load_forecasts, ensemble, ENSEMBLES, MAIN, K
from trackf.eval.gate5 import style, SINGLE, DOUBLE, PAL, lab

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "manuscript_ijies/figures"
FAM = {"fm": "#4a7c59", "stat": "#8c6d31", "deep": "#a05050", "deept": "#d08a7a", "main": "#1f4e79", "tts": "#6b4c7a", "tfm": "#5f8fb4"}


def family(m):
    if m == MAIN or m.startswith("ens"):
        return "main"
    if m.startswith("FM-"):
        return "fm"
    if m == "TimesFM":
        return "tfm"
    if m.startswith("TTS"):
        return "tts"
    if "@" in m:
        return "deept"
    if m in ("DLinear", "NBEATS", "DeepAR", "TFT", "PatchTST", "iTransformer"):
        return "deep"
    return "stat"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=300); plt.close(fig)


def series_mase(fcs, panel, ph, model):
    keys = [k for k in fcs if k[0] == model]
    per = [metrics(fcs[k], panel, ph)[0].set_index("unique_id").MASE for k in keys]
    return pd.concat(per, axis=1).mean(axis=1).replace([np.inf, -np.inf], np.nan)


def fig_series(fcs, panel, ph, meta):
    """(a) series-level scatter vs Comb-ETS-ARIMA; (b) distribution of series-level MASE per model."""
    models = [MAIN, "FM-c2-cov-xl", "TimesFM", "Comb-ETS-ARIMA", "AutoETS", "AutoARIMA", "DeepAR", "DeepAR@is24es"]
    S = {m: series_mase(fcs, panel, ph, m) for m in models}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, DOUBLE * 0.42), gridspec_kw=dict(width_ratios=[1, 1.5]))
    j = pd.concat([S[MAIN], S["Comb-ETS-ARIMA"]], axis=1, keys=["m", "c"]).dropna()
    lo, hi = j.min().min() * 0.85, j.max().max() * 1.15
    a1.plot([lo, hi], [lo, hi], color="#999999", lw=0.6, ls="--")
    win = j.m < j.c
    a1.scatter(j.c[win], j.m[win], s=8, color=PAL["main"], lw=0, label=f"TradeTSFormer-FM lower ({int(win.sum())})")
    a1.scatter(j.c[~win], j.m[~win], s=8, facecolor="none", edgecolor=PAL["comb"], lw=0.6, label=f"Comb-ETS-ARIMA lower ({int((~win).sum())})")
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlim(lo, hi); a1.set_ylim(lo, hi); a1.set_aspect("equal")
    a1.set_xlabel("MASE, Comb-ETS-ARIMA"); a1.set_ylabel("MASE, TradeTSFormer-FM"); a1.legend(frameon=False, loc="upper left")
    a1.set_title("(a) Series-level test MASE", loc="left")
    data = [S[m].dropna().values for m in models]
    bp = a2.boxplot(data, patch_artist=True, widths=0.6, showfliers=True, medianprops=dict(color="black", lw=0.9),
                    flierprops=dict(marker="o", ms=2, mfc="none", mec="#777777", mew=0.4), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for b, m in zip(bp["boxes"], models):
        b.set_facecolor(FAM[family(m)]); b.set_alpha(0.75); b.set_linewidth(0.5)
    for k, m in enumerate(models, 1):
        a2.plot(k, np.nanmean(S[m].values), marker="D", ms=3, color="white", mec="black", mew=0.5, zorder=5)
    a2.set_yscale("log"); a2.axhline(1.0, color="#999999", lw=0.6, ls=":")
    a2.set_xticks(range(1, len(models) + 1)); a2.set_xticklabels([lab(m).replace("@is24es", " (tuned)") for m in models], rotation=30, ha="right")
    a2.set_ylabel("Series-level MASE (log scale)"); a2.set_title("(b) Distribution over 101 series (diamond: mean)", loc="left")
    fig.tight_layout(); save(fig, "fig_series_test")
    # partner x flow means
    m = meta.set_index("unique_id")
    rows = []
    for mod in (MAIN, "FM-c2-cov-xl", "Comb-ETS-ARIMA"):
        df = pd.DataFrame({"mase": S[mod]}).join(m[["partner", "flow"]])
        g = df.groupby(["partner", "flow"]).mase.mean()
        for (p, f), v in g.items():
            rows.append(dict(model=mod, partner=p, flow=f, mase=v))
    return pd.DataFrame(rows)


def fig_partner(df):
    names = {"TR": "Türkiye", "CN": "China", "IN": "India", "US": "United States"}
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, DOUBLE * 0.3), sharey=False)
    cols = {MAIN: PAL["main"], "FM-c2-cov-xl": PAL["fm"], "Comb-ETS-ARIMA": PAL["comb"]}
    for ax, (flow, title) in zip(axs, (("X", "(a) Iraqi imports (partner exports)"), ("M", "(b) Iraqi exports (partner imports)"))):
        d = df[df.flow == flow]; parts = ["TR", "CN", "IN", "US"]; x = np.arange(len(parts)); w = 0.26
        for k, mod in enumerate(cols):
            v = [d[(d.model == mod) & (d.partner == p)].mase.mean() for p in parts]
            ax.bar(x + (k - 1) * w, v, w, color=cols[mod], label=lab(mod), lw=0)
        ax.set_xticks(x); ax.set_xticklabels([names[p] for p in parts]); ax.set_ylabel("Mean test MASE"); ax.set_title(title, loc="left")
        ax.axhline(1.0, color="#999999", lw=0.6, ls=":")
    axs[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.32))
    fig.tight_layout(); save(fig, "fig_partner_test")


def fig_robust():
    """(a) validation vs test MASE of all configurations; (b) seed-level test MASE of deep models, untuned vs tuned."""
    tv = pd.read_csv(ROOT / "experiments/final/table_val.csv").set_index("model").MASE
    tt = pd.read_csv(ROOT / "experiments/final/table_test.csv").set_index("model").MASE
    j = pd.concat([tv, tt], axis=1, keys=["v", "t"]).dropna()
    j = j[(j.v < 1.6) & (j.t < 1.6)]   # excludes Prophet and the diverging models (MASE > 1.6)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, DOUBLE * 0.4))
    for fam, lbl in (("main", "TradeTSFormer-FM and ablations"), ("fm", "Chronos-2 variants"), ("tfm", "TimesFM"), ("stat", "Statistical"),
                     ("deep", "Deep, untuned"), ("deept", "Deep, tuned"), ("tts", "TradeTSFormer (scratch)")):
        q = j[[family(m) == fam for m in j.index]]
        if len(q):
            a1.scatter(q.v, q.t, s=14, color=FAM[fam], label=lbl, lw=0, zorder=3)
    r = np.corrcoef(j.v, j.t)[0, 1]; from scipy.stats import spearmanr
    rho = spearmanr(j.v, j.t).correlation
    a1.annotate("TradeTSFormer-FM", (j.loc[MAIN, "v"], j.loc[MAIN, "t"]), xytext=(4, 10), textcoords="offset points", fontsize=6.5)
    a1.set_xlabel("Validation MASE (2023)"); a1.set_ylabel("Test MASE (2024)")
    a1.set_title(f"(a) Validation vs test ({len(j)} configurations, Spearman {rho:.2f})", loc="left")
    a1.legend(frameon=False, fontsize=6, loc="lower right")
    runs = pd.read_csv(ROOT / "experiments/final/runs_test_final.csv")
    base = ["DLinear", "NBEATS", "DeepAR", "TFT", "PatchTST", "iTransformer"]
    tuned = {"DLinear": "DLinear@is24es", "NBEATS": "NBEATS@is24es", "DeepAR": "DeepAR@is24es", "TFT": "TFT@is36es",
             "PatchTST": "PatchTST@is24es", "iTransformer": "iTransformer@is36es"}
    for k, b in enumerate(base):
        u = runs[runs.model == b].MASE.values; t = runs[runs.model == tuned[b]].MASE.values
        a2.scatter(np.full(len(u), k - 0.15), u, s=10, color=FAM["deep"], lw=0, label="untuned" if k == 0 else None)
        a2.scatter(np.full(len(t), k + 0.15), t, s=10, color=FAM["deept"], marker="s", lw=0, label="tuned (early stopping)" if k == 0 else None)
    for name, col, ls in (("AutoETS", PAL["ets"], "--"), ("Comb-ETS-ARIMA", PAL["comb"], ":"), (MAIN, PAL["main"], "-")):
        a2.axhline(tt[name], color=col, lw=0.7, ls=ls, label=lab(name))
    a2.set_yscale("log"); a2.set_xticks(range(len(base))); a2.set_xticklabels([lab(b) for b in base], rotation=25, ha="right")
    a2.set_ylabel("Test MASE per seed (log scale)"); a2.set_title("(b) Deep baselines, 5 seeds each", loc="left")
    a2.legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(); save(fig, "fig_robust")
    return r, rho, len(j)


def fig_prob():
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.75))
    for ph, mk in (("val", "o"), ("test", "s")):
        p = pd.read_csv(ROOT / f"experiments/pilots/p7/p7_prob_{ph}.csv")
        p = p[p.model != "SeasonalNaive"]
        for _, r in p.iterrows():
            c = FAM[family(r.model)] if r.model != "Comb-ETS-ARIMA" else PAL["comb"]
            ax.scatter(r.coverage80, r.median_SQL, marker=mk, s=22, color=c, lw=0, alpha=0.95 if ph == "test" else 0.55)
            if ph == "test":
                ax.annotate(lab(r.model), (r.coverage80, r.median_SQL), xytext=(4, 2), textcoords="offset points", fontsize=6)
    ax.axvline(0.8, color="#999999", lw=0.6, ls=":")
    ax.scatter([], [], marker="o", color="#777777", s=18, label="validation 2023"); ax.scatter([], [], marker="s", color="#777777", s=18, label="test 2024")
    ax.set_xlabel("Empirical coverage of the 80 % interval"); ax.set_ylabel("Median scaled quantile loss")
    ax.legend(frameon=False, loc="upper left"); fig.tight_layout(); save(fig, "fig_prob")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--test-dirs", nargs="+", required=True)
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True); style()
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    fcs = load_forecasts(a.test_dirs, "test")
    for n, w in ENSEMBLES.items():
        e = ensemble(fcs, w)
        if e is not None:
            fcs[(n, None)] = e
    part = fig_series(fcs, panel, proto["phases"]["test"], meta)
    part.to_csv(ROOT / "experiments/final/mase_by_partner_test.csv", index=False)
    fig_partner(part)
    r, rho, n = fig_robust(); fig_prob()
    json.dump(dict(val_test_pearson=r, val_test_spearman=rho, n_configs=n), open(ROOT / "experiments/final/val_test_rank.json", "w"), indent=1)
    print("done", r, rho, n)


if __name__ == "__main__":
    main()
