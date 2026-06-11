"""
SPY Daily Regime Feature Engineering Pipeline.

Computes the two HMM input features from clean daily OHLCV bars:
  1. log_return    — already in clean parquet; ADF-validated here
  2. realised_vol  — rolling 20-day std of log returns (raw daily value
                     used as model input; annualised value for diagnostics)

Only two features. This is intentional and research-validated.
Do not add more — daily SPY regime separation is driven almost entirely
by realised volatility, and log_return captures directional bias per state.

Run standalone:
    python features/build.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from statsmodels.tsa.stattools import adfuller

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    CLEAN_PARQUET,
    FEATURES_PARQUET,
    ROLLING_VOL_WINDOW,
    STATIONARITY_ALPHA,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

FEATURE_COLS: list[str] = ["log_return", "realised_vol"]

_CORR_WARN_THRESHOLD: float = 0.5


# ---------------------------------------------------------------------------
# Feature 1: Log Return
# ---------------------------------------------------------------------------

def compute_log_return(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the log_return column already present in the clean DataFrame.

    Computed during ingestion (data/ingest.py). This function verifies
    ADF stationarity at STATIONARITY_ALPHA and raises RuntimeError if the
    test fails — the HMM requires a stationary input series.

    Parameters
    ----------
    df : pd.DataFrame
        Clean DataFrame from CLEAN_PARQUET; must contain 'log_return'.

    Returns
    -------
    pd.DataFrame
        Input DataFrame unchanged (validation only).

    Raises
    ------
    ValueError
        If 'log_return' column is missing.
    RuntimeError
        If ADF p-value >= STATIONARITY_ALPHA.
    """
    if "log_return" not in df.columns:
        raise ValueError(
            "'log_return' column missing. Re-run the ingestion pipeline."
        )

    series = df["log_return"].dropna()
    stat, p_value, *_ = adfuller(series, autolag="AIC")
    log.info("log_return ADF: statistic=%.4f  p-value=%.6f", stat, p_value)

    if p_value >= STATIONARITY_ALPHA:
        raise RuntimeError(
            f"log_return failed ADF stationarity test: p={p_value:.6f} >= "
            f"alpha={STATIONARITY_ALPHA}. Investigate data before proceeding."
        )

    log.info("log_return ADF stationarity check PASSED (p=%.6f < %.2f).", p_value, STATIONARITY_ALPHA)
    return df


# ---------------------------------------------------------------------------
# Feature 2: Realised Volatility
# ---------------------------------------------------------------------------

def compute_realised_vol(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute realised volatility as the rolling 20-day std of log returns.

    This is the single most important feature for daily regime separation —
    bear markets have dramatically higher realised vol than bull markets,
    and the separation is clean and consistent across decades.

    The raw daily std is the model input. The annualised value
    (raw × sqrt(252)) is computed and logged for human-readable diagnostics
    only and stored in 'realised_vol_ann'.

    The first ROLLING_VOL_WINDOW rows where the rolling std is NaN are
    dropped in build_feature_matrix — not here.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'log_return'.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with 'realised_vol' and 'realised_vol_ann' added.
    """
    df = df.copy()

    raw_vol = df["log_return"].rolling(ROLLING_VOL_WINDOW).std()
    df["realised_vol"] = raw_vol
    df["realised_vol_ann"] = raw_vol * np.sqrt(252)

    n_nan = int(raw_vol.isna().sum())
    log.info(
        "realised_vol: rolling std window=%d. NaN warmup rows=%d (will be dropped).",
        ROLLING_VOL_WINDOW,
        n_nan,
    )

    non_nan = df["realised_vol"].dropna()
    if len(non_nan) > 0:
        log.info(
            "realised_vol diagnostic: raw_daily mean=%.6f  annualised mean=%.2f%%  "
            "min=%.6f  max=%.6f",
            float(non_nan.mean()),
            float(non_nan.mean()) * np.sqrt(252) * 100,
            float(non_nan.min()),
            float(non_nan.max()),
        )

    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_features(df: pd.DataFrame) -> None:
    """
    Run completeness and stationarity checks on both features.

    Hard failures (raises RuntimeError):
      - Any NaN or inf in either feature after warmup drop
      - ADF p-value >= STATIONARITY_ALPHA for either feature

    Soft failures (logs WARNING):
      - Pearson correlation between log_return and realised_vol > 0.5
        (expected to be low; high correlation suggests a data problem)

    Prints a validation summary table.

    Parameters
    ----------
    df : pd.DataFrame
        Post-warmup feature DataFrame (realised_vol has no NaN rows).

    Raises
    ------
    RuntimeError
        On hard failures (NaN/inf or ADF failure).
    """
    for col in FEATURE_COLS:
        n_nan = int(df[col].isna().sum())
        n_inf = int(np.isinf(df[col]).sum())
        if n_nan > 0 or n_inf > 0:
            raise RuntimeError(
                f"Feature '{col}' has {n_nan} NaN(s) and {n_inf} inf(s). "
                "All features must be finite before training the HMM."
            )

    # --- ADF stationarity (hard stop) ---
    adf_p: dict[str, float] = {}
    for col in FEATURE_COLS:
        series = df[col].dropna()
        stat, p_value, *_ = adfuller(series, autolag="AIC")
        adf_p[col] = p_value
        log.info("ADF  %-15s  statistic=%.4f  p=%.6f", col, stat, p_value)
        if p_value >= STATIONARITY_ALPHA:
            raise RuntimeError(
                f"Feature '{col}' failed ADF stationarity test: p={p_value:.6f} >= "
                f"alpha={STATIONARITY_ALPHA}. All HMM input features must be stationary."
            )

    # --- Correlation check (warning) ---
    corr = float(df["log_return"].corr(df["realised_vol"]))
    log.info("Pearson correlation  log_return ↔ realised_vol: %.4f", corr)
    if abs(corr) > _CORR_WARN_THRESHOLD:
        log.warning(
            "validate_features: correlation log_return↔realised_vol=%.4f "
            "(|corr|>%.1f) — unexpectedly high; check feature computation.",
            corr,
            _CORR_WARN_THRESHOLD,
        )

    # --- Summary table ---
    header = (
        f"\n{'Feature':<20}  {'ADF p-val':>10}  {'Mean':>10}  "
        f"{'Std':>10}  {'Min':>10}  {'Max':>10}  {'Skewness':>10}"
    )
    sep = "-" * 88
    log.info(header)
    log.info(sep)

    for col in FEATURE_COLS:
        series = df[col]
        skewness = float(scipy_stats.skew(series.dropna()))
        log.info(
            "%-20s  %10.6f  %10.6f  %10.6f  %10.6f  %10.6f  %10.4f",
            col,
            adf_p[col],
            float(series.mean()),
            float(series.std()),
            float(series.min()),
            float(series.max()),
            skewness,
        )

    log.info(sep)
    log.info("validate_features: all hard checks passed.")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Orchestrate both feature computations, validate, and save to parquet.

    Steps:
      1. compute_log_return  — validate existing column (ADF check)
      2. compute_realised_vol — rolling 20-day std
      3. Drop first ROLLING_VOL_WINDOW warmup rows (NaN realised_vol)
      4. validate_features   — hard and soft checks
      5. Save to FEATURES_PARQUET

    Parameters
    ----------
    df : pd.DataFrame
        Clean DataFrame loaded from CLEAN_PARQUET.

    Returns
    -------
    pd.DataFrame
        Feature DataFrame with warmup rows dropped.
    """
    log.info("=" * 62)
    log.info("SPY Regime Classifier — Feature Engineering Pipeline")
    log.info("=" * 62)
    log.info("Input: %d bars.", len(df))

    df = compute_log_return(df)
    df = compute_realised_vol(df)

    # Drop warmup rows where realised_vol is NaN
    df = df.iloc[ROLLING_VOL_WINDOW:].copy()
    log.info(
        "Dropped %d warmup rows. Remaining: %d bars  |  %s → %s",
        ROLLING_VOL_WINDOW,
        len(df),
        df.index[0].date(),
        df.index[-1].date(),
    )

    validate_features(df[FEATURE_COLS])

    FEATURES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURES_PARQUET)
    log.info(
        "Feature matrix saved → %s  (%d rows, %d cols)",
        FEATURES_PARQUET, len(df), len(df.columns),
    )

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    clean_df = pd.read_parquet(CLEAN_PARQUET)
    log.info("Loaded clean parquet: %d rows.", len(clean_df))
    build_feature_matrix(clean_df)
