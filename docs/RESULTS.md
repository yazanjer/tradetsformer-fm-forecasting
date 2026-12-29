# RESULTS - Paper F-I (TradeTSFormer-FM)

Date: 2026-11-05. Every number below is read from the CSV files in `experiments/final/` (`table_{val,test}.csv`, `significance_{val,test}.csv`, `runs_{val,test}_final.csv`), produced by `src/trackf/eval/final.py` at commit e9909a4.

## 1. Setting
- Panel: 101 monthly series (partner x flow x HS chapter; chapters to 90% of training value, plus OTHER and TOTAL), `configs/gate2/panel.json`; DATA_CARD Section 2.
- Protocol (`configs/gate2/protocol.json`): rolling origins, H = 12. Validation: origins 2022-12..2023-11, targets in 2023, training to 2022-12. Test: origins 2023-12..2024-11, targets in 2024, training to 2023-12. Statistical models are refitted at each origin; deep and foundation models are trained or fitted once to the training end.
- Metric: MASE with the in-sample seasonal-naive MAE up to the training end as scale; mean over series and origins (primary), median over series, horizons h = 1, 3, 12. sMAPE and directional accuracy (sign of the year-on-year change, with tolerance) are secondary.
- Seeds: stochastic models with 5 seeds (mean ± SD across seeds). Chronos-2 inference is deterministic; the fine-tuned variant uses 2 seeds. Statistical models and ensembles are deterministic.
- Significance (main model against each other model): Diebold-Mariano test with the Harvey-Leybourne-Newbold correction on target-month-averaged absolute scaled errors (Newey-West lag 2), and Wilcoxon signed-rank test over series; both Holm-corrected within each phase. Bootstrap 95% CI (2,000 resamples over series) of the series-MASE difference (other minus main; positive favours the main model). Multi-seed models enter the tests through their seed-averaged forecast.
- The test year 2024 was used once, after the configuration was fixed by pilot P4 (pilot log).

## 2. Models
| Label | Definition | Config |
|---|---|---|
| TradeTSFormer-FM (ens-half) | 0.5 FM-c2-cov-xl + 0.25 AutoETS + 0.25 AutoARIMA (main model) | `src/trackf/eval/final.py` ENSEMBLES |
| ens-half w/o covariates | FM-c2-cov-xl replaced by FM-c2-xl | same |
| ens-half w/o cross-learning | FM-c2-cov-xl replaced by FM-c2-cov | same |
| ens3 | equal weights FM-c2-cov-xl, AutoETS, AutoARIMA | same |
| Comb-ETS-ARIMA | equal weights AutoETS, AutoARIMA (pilot comparator) | `src/trackf/eval/combine.py` |
| FM-c2-* | Chronos-2 (`amazon/chronos-2`, chronos-forecasting 2.3.2): zs zero-shot; cov calendar (Hijri/fiscal, known future) + lagged Brent (past-only) covariates; xl cross-learning across series; ft-cov LoRA fine-tuning with covariates | `configs/gate3/tsfm.json` |
| TTS-* | from-scratch TradeTSFormer (patch transformer, Hijri/fiscal encoding); test year: config `full` only | `configs/gate3/tradetsformer.json` |
| Deep and statistical baselines | statsforecast / neuralforecast / Prophet | `configs/gate2/baselines.json` |

## 3. Test year 2024 (targets in 2024)
| Model | Seeds | MASE (mean ± SD) | Median MASE | h=1 | h=3 | h=12 | sMAPE | DirAcc | DM Holm p | Wilcoxon Holm p | Series won by main | Bootstrap 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **TradeTSFormer-FM (ens-half)** | det. | **0.9749** | 0.8911 | 0.880 | 0.950 | 1.142 | 0.318 | 0.722 | - | - | - | - |
| ens-half w/o covariates | det. | 0.9752 | 0.8039 | 0.886 | 0.959 | 1.135 | 0.320 | 0.726 | 1.0000 | 1.0000 | 51/101 | [-0.023, 0.021] |
| FM-c2-xl | 1 | 0.9791 | 0.7913 | 0.883 | 0.957 | 1.221 | 0.320 | 0.723 | 1.0000 | 1.0000 | 52/101 | [-0.044, 0.050] |
| ens-half w/o cross-learning | det. | 0.9808 | 0.8820 | 0.882 | 0.957 | 1.143 | 0.320 | 0.724 | 0.1139 | 1.0000 | 56/101 | [-0.001, 0.014] |
| ens3 | det. | 0.9894 | 0.8336 | 0.894 | 0.968 | 1.144 | 0.321 | 0.720 | 0.0222 | 0.1933 | 62/101 | [0.000, 0.029] |
| FM-c2-cov-xl | 1 | 0.9929 | 0.8706 | 0.877 | 0.959 | 1.194 | 0.319 | 0.717 | 0.5121 | 1.0000 | 46/101 | [-0.029, 0.070] |
| FM-c2-ft-cov | 2 | 0.9933 ± 0.0018 | 0.8551 | 0.873 | 0.963 | 1.118 | 0.319 | 0.728 | 1.0000 | 1.0000 | 49/101 | [-0.022, 0.065] |
| FM-c2-cov | 1 | 1.0118 | 0.8592 | 0.884 | 0.980 | 1.196 | 0.326 | 0.716 | 0.0448 | 1.0000 | 51/101 | [-0.019, 0.102] |
| FM-c2-zs | 1 | 1.0351 | 0.8638 | 0.905 | 1.011 | 1.184 | 0.339 | 0.711 | 0.2601 | 0.2660 | 61/101 | [-0.000, 0.128] |
| Comb-ETS-ARIMA | det. | 1.0441 | 0.8974 | 0.937 | 1.027 | 1.201 | 0.333 | 0.711 | 0.0007 | 0.0017 | 70/101 | [0.028, 0.112] |
| AutoETS | det. | 1.0514 | 0.9458 | 0.963 | 1.042 | 1.175 | 0.335 | 0.715 | 0.0065 | 0.0053 | 68/101 | [0.027, 0.130] |
| DeepAR | 5 | 1.0675 ± 0.0094 | 0.9717 | 0.953 | 1.040 | 1.440 | 0.332 | 0.705 | 0.0078 | 0.0053 | 65/101 | [0.041, 0.146] |
| TFT | 5 | 1.0969 ± 0.0088 | 0.9959 | 0.987 | 1.080 | 1.271 | 0.339 | 0.698 | 0.0007 | 0.0016 | 64/101 | [0.071, 0.180] |
| PatchTST | 5 | 1.1032 ± 0.0366 | 0.9909 | 1.012 | 1.107 | 1.314 | 0.340 | 0.700 | 0.0003 | 0.0004 | 68/101 | [0.075, 0.185] |
| AutoARIMA | det. | 1.1150 | 0.9486 | 0.971 | 1.087 | 1.411 | 0.344 | 0.699 | 0.0040 | 0.0001 | 72/101 | [0.070, 0.221] |
| DLinear | 5 | 1.1804 ± 0.0068 | 1.0403 | 1.045 | 1.163 | 1.370 | 0.354 | 0.682 | 0.0002 | 0.0000 | 73/101 | [0.134, 0.293] |
| SeasonalNaive | det. | 1.2869 | 1.0706 | 1.374 | 1.283 | 1.304 | 0.372 | 0.009 | 0.0199 | 0.0000 | 84/101 | [0.224, 0.407] |
| Prophet | det. | 1.7065 | 1.1648 | 1.561 | 1.650 | 1.996 | 0.412 | 0.666 | 0.0000 | 0.0000 | 79/101 | [0.370, 1.318] |
| TradeTSFormer (from scratch, `full`) | 5 | 4.7359 ± 7.4839 | 1.0839 | 1.002 | 1.149 | 1.536 | 0.384 | 0.672 | 1.0000 | 0.0000 | 84/101 | [0.191, 10.832] |
| N-BEATS | 5 | 58.3319 ± 110.8215 | 1.2066 | 8.462 | 21.195 | 1.584 | 0.377 | 0.681 | 1.0000 | 0.0000 | 91/101 | [0.259, 171.512] |
| iTransformer | 5 | 1673.6110 ± 3731.8747 | 1.2260 | 3560.006 | 5656.716 | 1.793 | 0.392 | 0.680 | 1.0000 | 0.0000 | 89/101 | [0.484, 5016.706] |

Per-seed test MASE of the from-scratch TradeTSFormer: 1.6845, 1.3962, 1.2956, 18.1194, 1.1840 (seeds 1-5). The DM test is not significant against the three divergent models because their errors are dominated by a few series; the Wilcoxon test and the medians are the relevant comparison for them.

## 4. Validation year 2023 (targets in 2023)
| Model | Seeds | MASE (mean ± SD) | Median MASE | h=1 | h=3 | h=12 | sMAPE | DirAcc | DM Holm p | Wilcoxon Holm p | Series won by main | Bootstrap 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **TradeTSFormer-FM (ens-half)** | det. | **1.1218** | 0.8629 | 0.976 | 1.084 | 1.312 | 0.343 | 0.721 | - | - | - | - |
| ens-half w/o covariates | det. | 1.1304 | 0.8530 | 0.973 | 1.090 | 1.327 | 0.346 | 0.724 | 0.2437 | 1.0000 | 52/101 | [-0.015, 0.032] |
| ens3 | det. | 1.1327 | 0.8876 | 0.990 | 1.098 | 1.329 | 0.346 | 0.714 | 0.0384 | 0.1095 | 62/101 | [-0.002, 0.024] |
| ens-half w/o cross-learning | det. | 1.1341 | 0.8617 | 0.985 | 1.095 | 1.341 | 0.346 | 0.719 | 0.0103 | 0.0033 | 60/101 | [0.006, 0.018] |
| FM-c2-cov-xl | 2 | 1.1414 ± 0.0000 | 0.8204 | 0.981 | 1.100 | 1.352 | 0.344 | 0.724 | 1.0000 | 1.0000 | 53/101 | [-0.021, 0.064] |
| FM-c2-xl | 1 | 1.1514 | 0.8823 | 0.964 | 1.103 | 1.363 | 0.347 | 0.723 | 1.0000 | 0.7802 | 56/101 | [-0.011, 0.068] |
| FM-c2-ft-cov | 2 | 1.1628 ± 0.0054 | 0.8354 | 0.991 | 1.109 | 1.380 | 0.348 | 0.718 | 1.0000 | 0.4695 | 61/101 | [-0.001, 0.092] |
| FM-c2-zs | 2 | 1.1638 ± 0.0000 | 0.8868 | 0.989 | 1.094 | 1.407 | 0.350 | 0.705 | 0.3333 | 0.1625 | 62/101 | [-0.003, 0.089] |
| FM-c2-cov | 2 | 1.1676 ± 0.0000 | 0.8072 | 0.995 | 1.121 | 1.402 | 0.350 | 0.718 | 0.8819 | 0.7802 | 53/101 | [0.003, 0.096] |
| Comb-ETS-ARIMA | det. | 1.1809 | 0.9392 | 1.040 | 1.147 | 1.453 | 0.358 | 0.701 | 0.0025 | 0.0004 | 69/101 | [0.023, 0.095] |
| AutoARIMA | det. | 1.1946 | 0.9955 | 1.056 | 1.163 | 1.533 | 0.360 | 0.693 | 0.0252 | 0.0057 | 66/101 | [0.020, 0.128] |
| AutoETS | det. | 1.2284 | 0.9862 | 1.071 | 1.176 | 1.437 | 0.366 | 0.700 | 0.0001 | 0.0000 | 70/101 | [0.060, 0.161] |
| DeepAR | 5 | 1.2835 ± 0.0261 | 1.0571 | 1.106 | 1.215 | 1.467 | 0.373 | 0.701 | 0.0221 | 0.0000 | 76/101 | [0.107, 0.226] |
| DLinear | 5 | 1.2857 ± 0.0141 | 1.0376 | 1.165 | 1.236 | 1.358 | 0.378 | 0.685 | 0.0221 | 0.0001 | 73/101 | [0.095, 0.248] |
| TFT | 5 | 1.2918 ± 0.0272 | 1.0278 | 1.121 | 1.209 | 1.437 | 0.373 | 0.694 | 0.0199 | 0.0000 | 77/101 | [0.116, 0.230] |
| PatchTST | 5 | 1.3268 ± 0.0560 | 1.1464 | 1.136 | 1.227 | 1.421 | 0.379 | 0.696 | 0.0158 | 0.0000 | 79/101 | [0.152, 0.262] |
| TTS-sskip-lite (P2) | 2 | 1.4394 ± 0.0085 | 1.1586 | 1.155 | 1.244 | 1.909 | 0.399 | 0.657 | 0.0000 | 0.0000 | 77/101 | [0.213, 0.451] |
| TTS-prior (P2) | 2 | 1.4735 ± 0.0795 | 1.2307 | 1.199 | 1.382 | 1.888 | 0.473 | 0.649 | 0.0085 | 0.0000 | 87/101 | [0.268, 0.442] |
| SeasonalNaive | det. | 1.5120 | 1.2034 | 1.534 | 1.522 | 1.636 | 0.419 | 0.005 | 0.0000 | 0.0000 | 82/101 | [0.281, 0.517] |
| TTS-full (P1) | 2 | 1.5272 ± 0.0901 | 1.2234 | 1.157 | 1.399 | 1.980 | 0.457 | 0.630 | 0.0222 | 0.0000 | 82/101 | [0.295, 0.525] |
| TTS-prior-lite (P2) | 2 | 1.5567 ± 0.0183 | 1.1438 | 1.094 | 1.321 | 2.805 | 0.402 | 0.652 | 0.0652 | 0.0000 | 77/101 | [0.211, 0.823] |
| TTS-lite (P2) | 2 | 1.5855 ± 0.1672 | 1.1711 | 1.138 | 1.281 | 2.345 | 0.398 | 0.663 | 0.0018 | 0.0000 | 80/101 | [0.198, 0.991] |
| Prophet | det. | 1.8310 | 1.2662 | 1.656 | 1.761 | 2.237 | 0.463 | 0.604 | 0.0002 | 0.0000 | 81/101 | [0.404, 1.150] |
| N-BEATS | 5 | 10.9540 ± 19.6043 | 1.3459 | 2.224 | 5.598 | 1.825 | 0.416 | 0.640 | 0.8819 | 0.0000 | 89/101 | [0.349, 28.726] |
| iTransformer | 5 | 22.1150 ± 18.6577 | 1.6630 | 16.519 | 18.898 | 2.229 | 0.467 | 0.640 | 0.0081 | 0.0000 | 92/101 | [0.987, 51.057] |

The validation ensembles were selected in pilot P4; validation significance values are therefore descriptive, not confirmatory.

## 5. Findings supported by the numbers
1. TradeTSFormer-FM has the lowest mean MASE in both years: 1.1218 (2023) and 0.9749 (2024). Against Comb-ETS-ARIMA the reduction is 5.0% (2023) and 6.6% (2024); in 2024 DM Holm p = 0.0007, Wilcoxon Holm p = 0.0017, 70/101 series, bootstrap CI [0.028, 0.112].
2. On the 2024 test year TradeTSFormer-FM is significantly better than every statistical and every deep baseline (DM Holm p <= 0.02 for all non-divergent baselines).
3. Chronos-2 alone (any variant) is not significantly different from the ensemble on 2024 except FM-c2-cov (DM Holm p = 0.045). The data therefore do not separate the contribution of the statistical members from that of Chronos-2; Chronos-2 alone was not tested against the baselines. (Corrected 2026-11-05 after independent review; the earlier wording attributed the gain to the combination.)
4. The covariates (Hijri/fiscal calendar, lagged Brent) give no measurable gain: ens-half w/o covariates differs by 0.0003 in 2024 (Holm p = 1.0) and is not significant in 2023 (Holm p = 0.24). This is reported as a null result.
5. Cross-learning across series helps in 2023 (Holm p = 0.010, Wilcoxon 0.003) but is not significant in 2024 (Holm p = 0.11).
6. The from-scratch TradeTSFormer does not reach the statistical baselines in any configuration (four P2 variants and P1 on validation; 5 seeds on test, one divergent). N-BEATS and iTransformer diverge on some seeds. These are reported as negative results.
7. Of the deep baselines, DeepAR is the strongest in 2024 (1.0675 ± 0.0094) and does not beat AutoETS (1.0514).

## 6. Proposal targets (internal goals, not claims)
| Target | Measured, TradeTSFormer-FM, 2024 |
|---|---|
| MAPE < 5% | not met; MAPE is unstable for near-zero chapter flows and is not a primary metric (sMAPE 0.318) |
| Directional accuracy > 85% | not met: 0.722 |
| Coherence error < 1% | not evaluated in F-I (aggregation constraint not part of the final F-I method) |

## 7. Provenance
| Item | Branch / file | Code commit | Elapsed |
|---|---|---|---|
| Validation baselines | `r/gate2-baselines` (trackf_gate2_baselines_val.tar.gz) | see pilot log | - |
| Validation pilots P1-P3 | `r/gate3-pilot-p1`, `-p2`, `-p3` | d45b528, 741036f, 8e90732 | - |
| Validation FM-c2-xl | `r/gate3-pilot-val-c2xl` | 0307be1 | - |
| Test statistical, DLinear, N-BEATS, DeepAR, TFT | `r/test-baselines` (final checkpoint 15:59 UTC) | 0307be1 | 3.7 h |
| Test PatchTST, iTransformer | `r/test-baselines-b` | 8cb3ef5 | 0.47 h |
| Test Chronos-2 variants | `r/gate3-pilot-test-fm` | 8cb3ef5 | 0.34 h |
| Test TradeTSFormer `full` | `r/gate3-pilot-test-tts` | 8cb3ef5 | 0.17 h |
| Final analysis | `experiments/final/*.csv` | e9909a4 (`src/trackf/eval/final.py`) | - |

Commits 0307be1 and 8cb3ef5 differ only in `src/trackf/eval/final.py` (added in 8cb3ef5), which the training jobs do not run. In `r/test-baselines`, PatchTST seeds 1-2 also finished before the hard stop; the analysis uses the PatchTST and iTransformer runs from `r/test-baselines-b` only.



## Update 2026-11-06: final analysis with TimesFM and tuned deep baselines
- `experiments/final/*.csv` regenerated with `src/trackf/eval/final.py` (Q- quantile files skipped) on the earlier forecast directories plus `r/p7` (TimesFM point forecasts) and the P8 bundles: `r/p8-val` (seed 1, chosen windows only) and `r/p8-test` (commit 302e54b, seeds 1-5, 0.49 h, 31/31 runs). The previous 21 test / 25 val rows reproduce exactly (max abs. difference 0).
- Test MASE (mean ± SD over 5 seeds): DeepAR@is24es 1.0794 ± 0.0254; TFT@is36es 1.1268 ± 0.0249; NBEATS@is24es 1.1562 ± 0.0532; DLinear@is24es 1.1642 ± 0.0129; iTransformer@is36es 1.1826 ± 0.1131; PatchTST@is24es 1.2150 ± 0.0753. TimesFM 1.0493. TradeTSFormer-FM remains lowest (0.9749).
- With 7 more comparisons the Holm adjustments rise slightly: TradeTSFormer-FM vs Comb-ETS-ARIMA, test: DM-HLN 0.0007, fixed-smoothing 0.138, Wilcoxon 0.002; val: 0.0031, 0.108, 0.0005. Conclusions unchanged.
