# SPY Daily Regime Classifier

A 3-state Gaussian Hidden Markov Model trained on SPY daily bars.
Classifies each trading day as Bull, Sideways, or Bear.
Designed as reusable infrastructure — downstream strategies
condition their behaviour on the regime output.

## Quick start
```bash
python spy_regime/data/ingest.py
python spy_regime/features/build.py
python spy_regime/model/train.py
python spy_regime/validation/validate.py
python spy_regime/run.py
```

## Current regime
```bash
python spy_regime/run.py
```

## Run tests
```bash
pytest spy_regime/tests/ -v
```

## Project structure
```
spy_regime/
├── config.py              — all constants
├── data/
│   └── ingest.py          — fetch and clean SPY daily bars
├── features/
│   └── build.py           — log return + realised volatility
├── model/
│   ├── train.py           — HMM fit, sort, diagnose, registry
│   └── registry/          — versioned model bundles
├── validation/
│   ├── validate.py        — regime labels, Pine script
│   └── holdout_validation.py — OOS accuracy tests
├── output/
│   └── regime_labels.parquet
└── tests/                 — 59 tests
```

## Instrument
Change `TICKER` in `spy_regime/config.py` to run on
any yfinance-available daily ticker.

## Known limitations
- Bear detection lags ~10–20 days due to 20-day realised vol window
- Sideways and Bear states partially overlap (BD = 0.85)
- Forward return predictability is environment-dependent
- V-shaped recovery environments reduce signal reliability
