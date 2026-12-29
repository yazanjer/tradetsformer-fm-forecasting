# DATA CARD - (Gate 1, 2026-11-04)

Source of every number below: raw cache `trackf_gate1_comtrade_raw.tar.gz` and `trackf_gate1_aux_raw.tar.gz` on branch `r/gate1-pull` (commit "final complete=True new_calls=1722") and on Zenodo record 23942885. Pull job: code commit b37a06a, 1,722 Comtrade calls (all HTTP 200), 12 quota waits, 11.9 h.

## 1. Sources
| ID | Source | Access | Frequency | Coverage (measured) | Role |
|---|---|---|---|---|---|
| D1 | UN Comtrade, partner-reported flows with Iraq (368), HS, AG2 (all chapters) | keyless preview API | monthly | Table 2 | training signal (mirror) |
| D2 | UN Comtrade, UAE (784) with Iraq, AG2 | keyless preview API | annual | 2003-2023, both flows | annual partner context |
| D3 | UN Comtrade, Iraq-reported (368) totals vs world | keyless preview API | annual | exports 2010-2016 and 2021-2024; imports 2014 and 2021-2024 | partial Iraqi-recorded reference (Table 4) |
| D4 | World Bank WDI, Iraq merchandise imports/exports (TM/TX.VAL.MRCH.CD.WT), GDP, CPI, imports/exports of goods and services, official USD/IQD | api.worldbank.org | annual | 2000-2024 (USD/IQD missing 2003) | Iraq-level annual totals for the aggregation constraint; covariates |
| D5 | IMF IMTS (former DOTS), Iraq, SDMX 3.0 | api.imf.org | to be profiled in Gate 2 | 8.3 MB raw JSON; observations flagged as estimates | alternative Iraq totals |
| D6 | FRED DCOILBRENTEU, CPIAUCSL; EIA RBRTEd; Caldara-Iacoviello GPR | public files | daily/monthly | downloaded | covariates (F-II; optional in F-I) |

## 2. Monthly mirror panel (D1)
X = partner exports to Iraq (Iraqi imports, mirror). M = partner imports from Iraq (Iraqi exports, mirror).

| Partner | Flow | Months requested | Months with data | First | Last | Missing months | Chapters observed | Total value (USD bn) | Top chapters (share of value) |
|---|---|---|---|---|---|---|---|---|---|
| Turkey | X | 264 | 259 | 2003-06 | 2024-12 | 2003-01..05 | 97 | 180.7 | 71 (7.5%), 85 (6.0%), 73 (5.1%) |
| Turkey | M | 264 | 259 | 2003-06 | 2024-12 | 2003-01..05 | 93 | 24.8 | 71 (64.7%), 27 (26.6%), 74 (2.4%) |
| China | X | 180 | 141 | 2010-01 | 2024-12 | **2012-10..2015-12 (39 months, contiguous)** | 97 | 109.4 | 84 (18.2%), 85 (14.2%), 73 (6.1%) |
| China | M | 180 | 141 | 2010-01 | 2024-12 | 2012-10..2015-12 | 60 | 255.7 | 27 (100.0%) |
| India | X | 180 | 168 | 2011-01 | 2024-12 | 2010 | 96 | 23.6 | 10 (26.3%), 27 (21.0%), 02 (9.5%) |
| India | M | 180 | 168 | 2011-01 | 2024-12 | 2010 | 51 | 296.5 | 27 (99.4%) |
| USA | X | 192 | 180 | 2010-01 | 2024-12 | 2009 | 88+ | 24.9 | 84 (24.1%), 87 (14.3%), 88 (12.3%) |
| USA | M | 192 | 180 | 2010-01 | 2024-12 | 2009 | - | 152.7 | 27 (99.8%) |

UAE: no monthly reporting (Gate 0 probe); annual only (D2).

## 3. Share of Iraq-level totals covered by the four-partner mirror panel
Sum over Turkey, China, India and USA monthly mirror values against WDI merchandise totals (USD bn).

| Year | WDI imports | Mirror X | Share | WDI exports | Mirror M | Share |
|---|---|---|---|---|---|---|
| 2010 | 43.9 | 11.3 | 26% | 51.8 | 20.2 | 39% |
| 2011 | 47.8 | 15.3 | 32% | 79.7 | 45.3 | 57% |
| 2012 | 59.0 | 17.9 | 30% | 94.2 | 47.6 | 51% |
| 2013 | 63.3 | 16.0 | 25% | 90.6 | 34.0 | 38% |
| 2014 | 58.6 | 16.4 | 28% | 85.4 | 30.4 | 36% |
| 2015 | 47.5 | 13.4 | 28% | 51.3 | 16.2 | 32% |
| 2016 | 34.2 | 19.0 | 55% | 41.3 | 28.0 | 68% |
| 2017 | 38.1 | 20.9 | 55% | 57.6 | 41.9 | 73% |
| 2018 | 46.4 | 21.3 | 46% | 86.4 | 59.4 | 69% |
| 2019 | 57.6 | 23.0 | 40% | 80.2 | 55.9 | 70% |
| 2020 | 48.3 | 22.3 | 46% | 46.9 | 47.0 | 100% |
| 2021 | 40.8 | 24.3 | 60% | 73.1 | 58.7 | 80% |
| 2022 | 55.2 | 30.7 | 56% | 118.0 | 90.4 | 77% |
| 2023 | 65.8 | 32.8 | 50% | 99.1 | 75.7 | 76% |
| 2024 | 87.4 | 34.0 | 39% | 101.0 | 78.1 | 77% |

Shares for 2013-2015 are depressed by the China gap. Turkey data before 2010 are excluded from this comparison.

## 4. Iraq-reported annual totals (D3, USD bn)
| Year | Exports | Imports |
|---|---|---|
| 2010 | 52.48 | - |
| 2011 | 83.23 | - |
| 2012 | 94.37 | - |
| 2013 | 89.74 | - |
| 2014 | 84.51 | 37.06 |
| 2015 | 49.40 | - |
| 2016 | 43.77 | - |
| 2021 | 83.83 | 13.97 |
| 2022 | 124.77 | 21.87 |
| 2023 | 105.73 | 24.62 |
| 2024 | 105.08 | 41.89 |

These are Iraqi-recorded totals and allow a direct mirror-versus-domestic comparison for 2021-2024. Iraq-reported imports (14-42 bn) are far below WDI imports (41-87 bn), which indicates incomplete domestic import recording.

## 5. Mirror conventions
- `primaryValue` (USD) is the target; `cifvalue`/`fobvalue`, `isReported`, `isAggregate` retained in the cache.
- Partner X values are FOB at the partner border; partner M values are CIF.

## 6. Consequences for the F-I design (for the Gate 2 plan)
1. **Iraqi exports are single-commodity.** For China, India and the USA, 99-100% of mirror exports are HS 27 (mineral fuels); Turkey's are 65% HS 71 (precious metals). Commodity-level export forecasting reduces mostly to oil (and gold for Turkey). The commodity-level contribution therefore rests on the import side, which is diversified (97 chapters for Turkey and China).
2. **Panel windows.** Turkey 2003-06..2024-12 (259 months); India 2011-01..2024-12 (168); USA 2010-01..2024-12 (180); China 2010-01..2012-09 and 2016-01..2024-12 (141, with a 39-month gap that requires masking or a 2016 start).
3. **Splits.** Train <= 2022-12, validation 2023, test 2024. Training months per series: about 108-234.
4. **Aggregation constraint.** WDI annual totals exceed the four-partner mirror sums by a factor of 1.3-4. The constraint must relate the mirror panel to a partner-coverage-adjusted share of the totals (or to the four partners' share estimated on training years only), not to the full Iraqi total.
5. **Domestic reference.** The Iraq-reported annual totals (Section 4) provide a held-out check of mirror-to-domestic correction for 2021-2024 (validation 2023, test 2024).

## 7. Known limitations
Mirror values differ from Iraqi-recorded values (CIF/FOB, transshipment, timing). WDI and IMF Iraq totals are partly derived from partner data. No Iraqi Ministry of Commerce records are used.
