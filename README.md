# tradetsformer-fm-forecasting

Code and results of the article *TradeTSFormer-FM: Foundation-Model and Statistical Hybrid Forecasting of Iraqi Commodity Trade from Partner Mirror Data*.

The repository builds a monthly panel of Iraqi trade from partner reports and compares a hybrid of Chronos-2, ETS and ARIMA with 12 baselines under a rolling-origin protocol.

## Contents

| Path | Content |
|---|---|
| `src/trackf/data/` | downloads of the trade and auxiliary series |
| `src/trackf/models/` | baselines, foundation models and the transformer variants |
| `src/trackf/eval/` | protocol, tables, significance tests and figures |
| `configs/` | pull, panel, protocol and model settings |
| `experiments/final/` | tables of the reported results |
| `docs/` | data card and result trace |

## Installation

```
pip install -r requirements-gate2.txt
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- UN Comtrade public preview API (https://comtradeapi.un.org), with FRED, EIA, World Bank, IMF and geopolitical-risk series as covariates; see `docs/DATA_CARD.md`

## Use

```
export PYTHONPATH=src WORK=work
python -m trackf.data.gate1_job                 # data pull (long: the public API is rate-limited)
PHASE=val python -m trackf.gate2_job            # panel and baselines
PHASE=val MODEL_KIND=tsfm python -m trackf.gate3_job
python -m trackf.eval.final --help              # tables and tests
```

Each stage writes its outputs to `$WORK/results/<stage>`, which the next stage reads. The panel, raw API responses and forecasts are part of the archive below.

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.23942885. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
