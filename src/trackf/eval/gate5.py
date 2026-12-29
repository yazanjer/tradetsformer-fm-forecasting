"""Gate 5: booktabs tables and journal figures for Paper F-I, built only from recorded outputs.

Inputs: experiments/final/*.csv, experiments/pilots/p5|p6/*.csv, forecast directories (val and test), panel and meta.
Outputs: manuscript/tables/*.tex, manuscript/figures/*.pdf and *.png (300 dpi), manuscript/gate5_preview.tex.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from trackf.eval.protocol import metrics
from trackf.eval.final import load_forecasts, ensemble, ENSEMBLES, MAIN

ROOT = Path(__file__).resolve().parents[3]
TAB = ROOT / "manuscript/tables"; FIG = ROOT / "manuscript/figures"
SINGLE, DOUBLE = 3.54, 7.48  # inches (90 mm, 190 mm)
PAL = {"main": "#1f4e79", "comb": "#8c6d31", "ets": "#7f7f7f", "arima": "#b0b0b0", "fm": "#4a7c59", "deep": "#a05050", "tts": "#6b4c7a"}
LABEL = {MAIN: "TradeTSFormer-FM", "Comb-ETS-ARIMA": "Comb-ETS-ARIMA", "FM-c2-cov-xl": "Chronos-2 (cov., CL)",
         "FM-c2-xl": "Chronos-2 (CL)", "FM-c2-cov": "Chronos-2 (cov.)", "FM-c2-zs": "Chronos-2 (zero-shot)",
         "FM-c2-ft-cov": "Chronos-2 (LoRA, cov.)", "ens-half w/o covariates": "TradeTSFormer-FM w/o covariates",
         "ens-half w/o cross-learning": "TradeTSFormer-FM w/o cross-learning", "ens3": "Equal-weight FM+ETS+ARIMA",
         "SeasonalNaive": "Seasonal naive", "NBEATS": "N-BEATS", "TTS-full": "TradeTSFormer (scratch)",
         "TTS-lite": "TradeTSFormer-lite", "TTS-prior": "TradeTSFormer-prior", "TTS-prior-lite": "TradeTSFormer-prior-lite",
         "TTS-sskip-lite": "TradeTSFormer-sskip-lite"}


def style():
    for f in font_manager.findSystemFonts():
        if "texgyretermes" in f.lower():
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=300); plt.close(fig)


def lab(m):
    return LABEL.get(m, m)


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def fp(p):
    return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def results_table(phase, caption, label):
    t = pd.read_csv(ROOT / f"experiments/final/table_{phase}.csv")
    s = pd.read_csv(ROOT / f"experiments/final/significance_{phase}.csv").set_index("vs")
    best = t.MASE.min()
    rows = []
    for _, r in t.iterrows():
        mase = f"{r.MASE:.3f}" + (f" $\\pm$ {r.MASE_std:.3f}" if pd.notna(r.MASE_std) and r.n_seeds > 1 else "")
        if r.MASE > 100:
            mase = f"{r.MASE:.0f}" + (f" $\\pm$ {r.MASE_std:.0f}" if pd.notna(r.MASE_std) else "")
        elif r.MASE > 10:
            mase = f"{r.MASE:.1f} $\\pm$ {r.MASE_std:.1f}" if pd.notna(r.MASE_std) else f"{r.MASE:.1f}"
        if r.MASE == best:
            mase = f"\\textbf{{{mase}}}"
        sg = s.loc[r.model] if r.model in s.index else None
        seeds = int(r.n_seeds) if r.n_seeds and r.n_seeds > 0 else "--"
        h = [f"{r[c]:.3f}" if r[c] < 100 else f"{r[c]:.0f}" for c in ("MASE_h1", "MASE_h3", "MASE_h12")]
        rows.append(f"{lab(r.model)} & {seeds} & {mase} & {r.median_MASE:.3f} & {h[0]} & {h[1]} & {h[2]} & {r.DirAcc:.3f} & "
                    + ("-- & -- & --" if sg is None else f"{fp(sg.DM_p_holm)} & {fp(sg.wilcoxon_p_holm)} & {int(sg.wins)}") + r" \\")
    body = "\n".join(rows)
    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{{caption}}}
\label{{{label}}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrlrrrrrrrr}}
\toprule
Model & Seeds & MASE & Median & $h{{=}}1$ & $h{{=}}3$ & $h{{=}}12$ & DirAcc & DM $p_\mathrm{{Holm}}$ & Wilcoxon $p_\mathrm{{Holm}}$ & Wins \\
\midrule
{body}
\bottomrule
\end{{tabular}}

\smallskip
\parbox{{\textwidth}}{{\scriptsize MASE: mean over the 101 series of the mean absolute error over all origin--horizon pairs with targets in the scoring year, scaled by the in-sample seasonal-naive MAE; mean $\pm$ SD over seeds where several seeds were run. Median: median over series. DirAcc: share of correctly predicted signs of the year-on-year change. Tests compare TradeTSFormer-FM with each model (Diebold--Mariano with Harvey--Leybourne--Newbold correction on target-month-averaged scaled absolute errors; Wilcoxon signed-rank over series), Holm-corrected within the table. Wins: series on which TradeTSFormer-FM has the lower MASE (of 101). Seeds ``--'': deterministic.}}
\end{{table*}}
"""
    (TAB / f"results_{phase}.tex").write_text(tex)


def ablation_table():
    rows_m = [MAIN, "ens-half w/o covariates", "ens-half w/o cross-learning", "ens3", "FM-c2-cov-xl", "FM-c2-xl", "FM-c2-cov", "FM-c2-zs", "Comb-ETS-ARIMA"]
    tv = pd.read_csv(ROOT / "experiments/final/table_val.csv").set_index("model"); tt = pd.read_csv(ROOT / "experiments/final/table_test.csv").set_index("model")
    sv = pd.read_csv(ROOT / "experiments/final/significance_val.csv").set_index("vs"); st = pd.read_csv(ROOT / "experiments/final/significance_test.csv").set_index("vs")
    lines = []
    for m in rows_m:
        pv = "--" if m == MAIN else fp(sv.loc[m].DM_p_holm); pt = "--" if m == MAIN else fp(st.loc[m].DM_p_holm)
        lines.append(f"{lab(m)} & {tv.loc[m].MASE:.3f} & {tv.loc[m].median_MASE:.3f} & {pv} & {tt.loc[m].MASE:.3f} & {tt.loc[m].median_MASE:.3f} & {pt} \\\\")
    tex = r"""\begin{table*}[t]
\centering
\caption{Ablation of TradeTSFormer-FM on the validation (2023) and test (2024) years.}
\label{tab:ablation}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{Validation 2023} & \multicolumn{3}{c}{Test 2024} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Configuration & MASE & Median & $p_\mathrm{Holm}$ & MASE & Median & $p_\mathrm{Holm}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\textwidth}{\scriptsize TradeTSFormer-FM: 0.5 Chronos-2 with covariates and cross-learning (CL) + 0.25 AutoETS + 0.25 AutoARIMA. $p_\mathrm{Holm}$: Diebold--Mariano test against TradeTSFormer-FM, Holm-corrected over all models of the respective year (Tables~\ref{tab:results_val} and~\ref{tab:results_test}).}
\end{table*}
"""
    (TAB / "ablation.tex").write_text(tex)


def group_table():
    tt = pd.read_csv(ROOT / "experiments/final/table_test.csv").set_index("model")
    ms = [MAIN, "Comb-ETS-ARIMA", "AutoETS", "AutoARIMA", "FM-c2-cov-xl", "DeepAR", "TFT", "PatchTST"]
    lines = [f"{lab(m)} & {tt.loc[m].MASE_imports_series:.3f} & {tt.loc[m].MASE_exports_series:.3f} & {tt.loc[m].MASE_total:.3f} \\\\" for m in ms]
    tex = r"""\begin{table}[t]
\centering
\caption{Test-year (2024) MASE by series group.}
\label{tab:groups}
\footnotesize
\begin{tabular}{lrrr}
\toprule
Model & Imports (HS) & Exports (HS) & Totals \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\columnwidth}{\scriptsize Imports: partner-reported exports to Iraq by HS chapter (incl. OTHER); exports: partner-reported imports from Iraq by HS chapter (incl. OTHER); totals: TOTAL series of each partner and flow. Deep models: mean over 5 seeds.}
\end{table}
"""
    (TAB / "groups.tex").write_text(tex)


def data_table(panel, meta):
    first = panel.groupby("unique_id").ds.min()
    m = meta.assign(first=meta.unique_id.map(first))
    name = {"TR": "T\\\"urkiye", "CN": "China", "IN": "India", "US": "United States"}
    lines = []
    for (p, f), g in m.groupby(["partner", "flow"], sort=False):
        hs = g[g.kind.str.startswith("HS")]
        lines.append(f"{name[p]} & {'Imports' if f == 'X' else 'Exports'} & {len(hs)} & {int((g.kind == 'OTHER').sum())} & {int((g.kind == 'TOTAL').sum())} & {g['first'].min():%Y-%m} & {int(g.n_months.max())} \\\\")
    tex = r"""\begin{table}[t]
\centering
\caption{Monthly mirror panel used in this study (101 series).}
\label{tab:panel}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llrrrlr}
\toprule
Partner & Iraqi flow & HS ch. & Other & Total & Start & Months \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\columnwidth}{\scriptsize Iraqi imports are partner-reported exports to Iraq; Iraqi exports are partner-reported imports from Iraq (UN Comtrade, reporter = partner, partner = Iraq). HS chapters: chapters that together cover 90\% of the training-period value of the partner-flow; the remainder is pooled as OTHER. China enters from 2016-01. Last month: 2024-12.}
\end{table}
"""
    (TAB / "panel.tex").write_text(tex)


def pilot_table():
    tv = pd.read_csv(ROOT / "experiments/final/table_val.csv").set_index("model")
    p5 = pd.read_csv(ROOT / "experiments/pilots/p5/p5_val.csv").set_index("model")
    p6 = pd.read_csv(ROOT / "experiments/pilots/p6/p6_val.csv").set_index("model")
    rows = [("P1", "TradeTSFormer (scratch), full", tv.loc["TTS-full"].MASE, "Comb-ETS-ARIMA", "NO-GO"),
            ("P2", "TradeTSFormer-sskip-lite (best of 4)", tv.loc["TTS-sskip-lite"].MASE, "Comb-ETS-ARIMA", "NO-GO"),
            ("P3", "Chronos-2 (cov., CL) (best of 4)", tv.loc["FM-c2-cov-xl"].MASE, "Comb-ETS-ARIMA", "NO-GO"),
            ("P4", "TradeTSFormer-FM (ens-half)", tv.loc[MAIN].MASE, "Comb-ETS-ARIMA", "GO"),
            ("P5", "Learned weights", p5.loc["M1 ens-learned"].MASE, "TradeTSFormer-FM", "NO-GO"),
            ("P5", "Temporal hierarchy (THieF)", p5.loc["M2 ens-thief"].MASE, "TradeTSFormer-FM", "NO-GO"),
            ("P5", "Multi-context Chronos-2", p5.loc["M3 ens-mctx"].MASE, "TradeTSFormer-FM", "NO-GO"),
            ("P6", "Covariate routing", p6.loc["R1 ens-route"].MASE, "TradeTSFormer-FM", "NO-GO"),
            ("P6", "Covariate routing + Brent changes", p6.loc["R2 ens-route2"].MASE, "TradeTSFormer-FM", "NO-GO")]
    thr = {"Comb-ETS-ARIMA": 0.95 * tv.loc["Comb-ETS-ARIMA"].MASE, "TradeTSFormer-FM": 0.98 * tv.loc[MAIN].MASE}
    lines = [f"{a} & {b} & {c:.5f} & {d} & {thr[d]:.5f} & {e} \\\\" for a, b, c, d, e in rows]
    tex = r"""\begin{table*}[t]
\centering
\caption{Pre-registered validation pilots (targets in 2023).}
\label{tab:pilots}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrlrl}
\toprule
Pilot & Candidate & MASE & Comparator & Threshold & Decision \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\textwidth}{\scriptsize Threshold: 0.95 $\times$ Comb-ETS-ARIMA (P1--P4; both seeds where two seeds were run) or 0.98 $\times$ TradeTSFormer-FM together with a Holm-adjusted Diebold--Mariano $p<0.05$ (P5--P6). P1 was specified against the strongest single baseline (AutoARIMA, 1.195); Comb-ETS-ARIMA was used from P2 onwards. P5 and P6 were run after the first test-year evaluation. Two-seed results: seed mean.}
\end{table*}
"""
    (TAB / "pilots.tex").write_text(tex)


def horizon_curves(fcs, panel, ph, models):
    out = {}
    for m in models:
        keys = [k for k in fcs if k[0] == m]
        curves = []
        for k in keys:
            per, _ = metrics(fcs[k], panel, ph, report_h=range(1, 13))
            curves.append([per[f"MASE_h{h}"][np.isfinite(per[f"MASE_h{h}"])].mean() for h in range(1, 13)])
        out[m] = np.mean(curves, axis=0)
    return out


def fig_horizon(cv, ct):
    sty = {MAIN: (PAL["main"], "-", "o"), "Comb-ETS-ARIMA": (PAL["comb"], "--", "s"), "AutoETS": (PAL["ets"], ":", None),
           "AutoARIMA": (PAL["arima"], "-.", None), "FM-c2-cov-xl": (PAL["fm"], "-", "^"), "DeepAR": (PAL["deep"], "--", None)}
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 2.3), sharey=False)
    for ax, (c, title) in zip(axs, ((cv, "Validation (targets 2023)"), (ct, "Test (targets 2024)"))):
        for m, y in c.items():
            col, ls, mk = sty[m]
            ax.plot(range(1, 13), y, color=col, ls=ls, marker=mk, ms=2.8, label=lab(m), lw=1.4 if m == MAIN else 1.0)
        ax.set_xlabel("Forecast horizon $h$ (months)"); ax.set_xticks(range(1, 13)); ax.set_title(title, loc="left")
        ax.grid(axis="y", lw=0.3, color="#dddddd")
    axs[0].set_ylabel("MASE")
    axs[1].legend(frameon=False, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_horizon")


def fig_scatter(fcs, panel, ph):
    a = metrics(fcs[(MAIN, None)], panel, ph)[0].set_index("unique_id").MASE
    b = metrics(fcs[("Comb-ETS-ARIMA", None)], panel, ph)[0].set_index("unique_id").MASE
    j = pd.concat([a, b], axis=1, keys=["m", "c"]).replace([np.inf, -np.inf], np.nan).dropna()
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.92))
    lo, hi = j.min().min() * 0.85, j.max().max() * 1.15
    ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.6, ls="--")
    win = j.m < j.c
    ax.scatter(j.c[win], j.m[win], s=9, color=PAL["main"], label=f"TradeTSFormer-FM lower ({int(win.sum())})", lw=0)
    ax.scatter(j.c[~win], j.m[~win], s=9, facecolor="none", edgecolor=PAL["comb"], label=f"Comb-ETS-ARIMA lower ({int((~win).sum())})", lw=0.6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("MASE, Comb-ETS-ARIMA"); ax.set_ylabel("MASE, TradeTSFormer-FM")
    ax.legend(frameon=False, loc="upper left"); ax.set_aspect("equal")
    save(fig, "fig_scatter_test")


def fig_examples(fcs, panel, origin, ids):
    fig, axs = plt.subplots(1, len(ids), figsize=(DOUBLE, 2.0))
    o = pd.Timestamp(origin)
    for ax, uid in zip(axs, ids):
        hist = panel[(panel.unique_id == uid) & (panel.ds > o - pd.DateOffset(months=36)) & (panel.ds <= o + pd.DateOffset(months=12))]
        ax.plot(hist.ds, hist.y / 1e6, color="#333333", lw=0.9, label="Observed")
        for m, col, ls in ((MAIN, PAL["main"], "-"), ("Comb-ETS-ARIMA", PAL["comb"], "--")):
            f = fcs[(m, None)]; f = f[(f.unique_id == uid) & (f.origin == o)].sort_values("ds")
            ax.plot(f.ds, f.yhat / 1e6, color=col, ls=ls, lw=1.2, label=lab(m))
        ax.axvline(o, color="#aaaaaa", lw=0.5)
        ax.set_title(uid.replace("_X_", " imports ").replace("_M_", " exports ").replace("HS", "HS "), loc="left")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator()); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        ax.grid(axis="y", lw=0.3, color="#dddddd")
    axs[0].set_ylabel("USD million")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
    save(fig, "fig_examples_test")


def fig_pilots():
    tv = pd.read_csv(ROOT / "experiments/final/table_val.csv").set_index("model")
    p5 = pd.read_csv(ROOT / "experiments/pilots/p5/p5_val.csv").set_index("model")
    p6 = pd.read_csv(ROOT / "experiments/pilots/p6/p6_val.csv").set_index("model")
    items = [("Comb-ETS-ARIMA (comparator)", tv.loc["Comb-ETS-ARIMA"].MASE, PAL["comb"]),
             ("DeepAR", tv.loc["DeepAR"].MASE, PAL["deep"]), ("PatchTST", tv.loc["PatchTST"].MASE, PAL["deep"]),
             ("P1 TradeTSFormer (scratch)", tv.loc["TTS-full"].MASE, PAL["tts"]), ("P2 TradeTSFormer-sskip-lite", tv.loc["TTS-sskip-lite"].MASE, PAL["tts"]),
             ("P3 Chronos-2 zero-shot", tv.loc["FM-c2-zs"].MASE, PAL["fm"]), ("P3 Chronos-2 (cov., CL)", tv.loc["FM-c2-cov-xl"].MASE, PAL["fm"]),
             ("P4 TradeTSFormer-FM", tv.loc[MAIN].MASE, PAL["main"]),
             ("P5 learned weights", p5.loc["M1 ens-learned"].MASE, "#9fb3c8"), ("P5 temporal hierarchy", p5.loc["M2 ens-thief"].MASE, "#9fb3c8"),
             ("P5 multi-context", p5.loc["M3 ens-mctx"].MASE, "#9fb3c8"), ("P6 covariate routing", p6.loc["R1 ens-route"].MASE, "#9fb3c8")]
    fig, ax = plt.subplots(figsize=(SINGLE, 3.0))
    y = np.arange(len(items))[::-1]
    ax.barh(y, [v - 1.0 for _, v, _ in items], left=1.0, color=[c for _, _, c in items], height=0.62)
    for yi, (_, v, _) in zip(y, items):
        ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=6.5)
    ax.axvline(0.95 * tv.loc["Comb-ETS-ARIMA"].MASE, color=PAL["comb"], ls="--", lw=0.7, label="P1-P4 threshold (0.95 x Comb-ETS-ARIMA)")
    ax.axvline(0.98 * tv.loc[MAIN].MASE, color=PAL["main"], ls=":", lw=0.8, label="P5-P6 threshold (0.98 x TradeTSFormer-FM)")
    ax.legend(frameon=False, loc="lower right", fontsize=6)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _, _ in items]); ax.set_xlim(1.0, 1.62)
    ax.set_xlabel("Validation MASE (axis starts at 1.0)")
    save(fig, "fig_pilots")


def preview():
    tex = r"""\documentclass[a4paper]{article}
\usepackage[margin=18mm]{geometry}\usepackage{booktabs}\usepackage{graphicx}\usepackage{mathptmx}\usepackage{caption}
\begin{document}
\section*{Gate 5 preview: tables and figures for Paper F-I}
\input{tables/panel}\input{tables/results_test}\input{tables/results_val}\input{tables/ablation}\input{tables/groups}\input{tables/pilots}
\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{figures/fig_horizon.pdf}\caption{MASE by forecast horizon.}\end{figure*}
\begin{figure}[t]\centering\includegraphics[width=0.48\textwidth]{figures/fig_scatter_test.pdf}\caption{Per-series test MASE.}\end{figure}
\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{figures/fig_examples_test.pdf}\caption{Forecasts from origin 2023-12.}\end{figure*}
\begin{figure}[t]\centering\includegraphics[width=0.48\textwidth]{figures/fig_pilots.pdf}\caption{Validation MASE of baselines and pilot candidates.}\end{figure}
\end{document}
"""
    (ROOT / "manuscript/gate5_preview.tex").write_text(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--val-dirs", nargs="+", required=True); ap.add_argument("--test-dirs", nargs="+", required=True)
    a = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True); style()
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())
    panel = pd.read_parquet(a.panel); meta = pd.read_csv(a.meta)
    results_table("test", "Test-year results: rolling origins 2023-12 to 2024-11, targets in 2024 (101 series).", "tab:results_test")
    results_table("val", "Validation-year results: rolling origins 2022-12 to 2023-11, targets in 2023 (101 series).", "tab:results_val")
    ablation_table(); group_table(); data_table(panel, meta); pilot_table()
    models = [MAIN, "Comb-ETS-ARIMA", "AutoETS", "AutoARIMA", "FM-c2-cov-xl", "DeepAR"]
    cur = {}
    for phase, dirs in (("val", a.val_dirs), ("test", a.test_dirs)):
        fcs = load_forecasts(dirs, phase)
        for n in (MAIN, "Comb-ETS-ARIMA"):
            fcs[(n, None)] = ensemble(fcs, ENSEMBLES[n])
        cur[phase] = horizon_curves(fcs, panel, proto["phases"][phase], models)
        if phase == "test":
            fig_scatter(fcs, panel, proto["phases"]["test"])
            fig_examples(fcs, panel, "2023-12-01", ["TR_X_TOTAL", "CN_X_HS85", "IN_M_HS27"])
    fig_horizon(cur["val"], cur["test"]); fig_pilots(); preview()
    pd.DataFrame({f"{p}|{m}": v for p, c in cur.items() for m, v in c.items()}, index=range(1, 13)).to_csv(ROOT / "experiments/final/mase_by_horizon.csv")


if __name__ == "__main__":
    main()
