"""
SPY daily data ingestion pipeline.

Fetches 10 years of daily OHLCV bars from yfinance, applies data quality
filters, flags suspicious moves, and saves clean bars to Parquet.

Run standalone:
    python data/ingest.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    BAR_SIZE,
    CLEAN_PARQUET,
    LOOKBACK_YEARS,
    MIN_BARS_EXPECTED,
    RAW_PARQUET,
    SUSPICIOUS_MOVE_PCT,
    TICKER,
    TIMEZONE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Fetch
# ---------------------------------------------------------------------------

def fetch_raw(ticker: str = TICKER, lookback_years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    """
    Download ``lookback_years`` of daily OHLCV bars from yfinance.

    Uses period="10y" and interval="1d". Raw output is saved unchanged
    to RAW_PARQUET before any processing.

    Expected bar count: ~2,520 bars over 10 years (252 trading days/year).
    A warning is logged if fewer than MIN_BARS_EXPECTED bars are returned.

    Returns a UTC-aware DatetimeIndex DataFrame.
    """
    yf_period = f"{lookback_years}y"
    log.info("Fetching %s  %s bars  period=%s", ticker, BAR_SIZE, yf_period)

    raw: pd.DataFrame = yf.download(
        ticker,
        period=yf_period,
        interval=BAR_SIZE,
        auto_adjust=True,
        progress=False,
    )

    if raw.empty:
        raise RuntimeError(
            f"yfinance returned no data for {ticker}. "
            "Check the ticker symbol and your internet connection."
        )

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw.columns = [c.lower() for c in raw.columns]

    if raw.index.tzinfo is None:
        raw.index = raw.index.tz_localize("UTC")
    else:
        raw.index = raw.index.tz_convert("UTC")

    raw.index.name = "date_utc"

    n_bars = len(raw)
    log.info(
        "Raw bars fetched: %d  |  date range: %s → %s",
        n_bars, raw.index[0].date(), raw.index[-1].date(),
    )

    if n_bars < MIN_BARS_EXPECTED:
        log.warning(
            "Bar count %d is below MIN_BARS_EXPECTED=%d. "
            "Expected ~2,520 bars for a 10-year daily window.",
            n_bars,
            MIN_BARS_EXPECTED,
        )

    RAW_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(RAW_PARQUET)
    log.info("Raw data saved → %s", RAW_PARQUET)

    return raw


# ---------------------------------------------------------------------------
# 2. Clean
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply data quality filters to raw daily OHLCV DataFrame.

    Steps applied in order (each removal is logged with reason and count):
      1. Drop Saturday and Sunday rows
      2. Drop rows where volume is zero
      3. Drop rows where high < low
      4. Drop rows where any OHLCV field is NaN or infinite
      5. Deduplicate on timestamp keeping last occurrence
      6. Compute log_return = log(close / close.shift(1)), drop first row
      7. Flag rows where abs(log_return) > SUSPICIOUS_MOVE_PCT as suspicious

    Suspicious bars are retained with is_suspicious=True and logged.
    SPY should rarely move more than 10% in a single day; flagged bars
    likely indicate split artifacts or data errors.

    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV DataFrame with UTC-aware DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with log_return and is_suspicious columns added.
    """
    df = df.copy()
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    n_input = len(df)

    # --- Step 1: Drop weekends ---
    # yfinance daily bars carry midnight-UTC timestamps aligned to the exchange
    # trading date. Use UTC dayofweek directly — converting to ET shifts midnight
    # UTC back to the prior evening and mis-identifies weekdays as weekends.
    weekend_mask = df.index.dayofweek >= 5  # Sat=5, Sun=6 in UTC
    n_weekend = int(weekend_mask.sum())
    if n_weekend:
        log.warning("Removing %d weekend rows (Saturday/Sunday).", n_weekend)
    df = df.loc[~np.array(weekend_mask)].copy()

    # --- Step 2: Drop zero volume ---
    zero_vol = df["volume"] == 0
    n_zero_vol = int(zero_vol.sum())
    if n_zero_vol:
        log.warning("Removing %d bars with volume == 0.", n_zero_vol)
    df = df.loc[~zero_vol].copy()

    # --- Step 3: Drop high < low ---
    inverted_hl = df["high"] < df["low"]
    n_inverted = int(inverted_hl.sum())
    if n_inverted:
        log.warning("Removing %d bars where high < low.", n_inverted)
    df = df.loc[~inverted_hl].copy()

    # --- Step 4: Drop NaN / inf in OHLCV ---
    inf_mask = df[ohlcv_cols].isin([np.inf, -np.inf]).any(axis=1)
    nan_mask = df[ohlcv_cols].isna().any(axis=1)
    bad_ohlcv = inf_mask | nan_mask
    n_nan_inf = int(bad_ohlcv.sum())
    if n_nan_inf:
        log.warning("Removing %d bars with NaN or infinite OHLCV values.", n_nan_inf)
    df = df.loc[~bad_ohlcv].copy()

    # --- Step 5: Deduplicate timestamps, keep last ---
    n_before_dedup = len(df)
    df = df[~df.index.duplicated(keep="last")]
    n_dupes = n_before_dedup - len(df)
    if n_dupes:
        log.warning("Dropped %d duplicate timestamps (kept last).", n_dupes)

    # --- Step 6: Compute log_return, drop first row ---
    df = df.sort_index()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    n_before_drop_first = len(df)
    df = df.iloc[1:].copy()  # first row has NaN log_return
    log.info("Dropped 1 row for log_return warmup (first bar has no prior close).")

    # --- Step 7: Flag suspicious moves ---
    suspicious_mask = df["log_return"].abs() > SUSPICIOUS_MOVE_PCT
    n_suspicious = int(suspicious_mask.sum())
    df["is_suspicious"] = suspicious_mask

    if n_suspicious:
        suspicious_dates = df.index[suspicious_mask].tz_convert(TIMEZONE)
        date_strs = [ts.strftime("%Y-%m-%d") for ts in suspicious_dates]
        log.info(
            "Flagged %d bars as suspicious (|log_return| > %.0f%%) — NOT dropped. Dates: %s",
            n_suspicious,
            SUSPICIOUS_MOVE_PCT * 100,
            date_strs,
        )
    else:
        log.info("No suspicious bars detected (|log_return| > %.0f%%).", SUSPICIOUS_MOVE_PCT * 100)

    n_total_removed = n_input - len(df) - 1  # -1 for warmup row
    log.info(
        "clean_data summary: removed %d rows total "
        "(weekend=%d, zero_vol=%d, inverted_hl=%d, nan_inf=%d, dupes=%d, warmup=1). "
        "Flagged %d suspicious (kept).",
        n_total_removed,
        n_weekend,
        n_zero_vol,
        n_inverted,
        n_nan_inf,
        n_dupes,
        n_suspicious,
    )

    return df


# ---------------------------------------------------------------------------
# 3. Pipeline orchestrator
# ---------------------------------------------------------------------------

def run_pipeline() -> pd.DataFrame:
    """
    Execute the full ingestion pipeline end-to-end.

    Steps:
      1. fetch_raw      — download & persist raw daily bars
      2. clean_data     — filter and validate, flag suspicious
      3. Save to CLEAN_PARQUET

    Prints a summary table and returns the clean DataFrame.
    """
    log.info("=" * 62)
    log.info("SPY Daily Regime Classifier — Data Ingestion Pipeline")
    log.info("=" * 62)

    raw = fetch_raw()
    n_raw = len(raw)

    clean = clean_data(raw)
    n_clean = len(clean)
    n_suspicious = int(clean["is_suspicious"].sum())

    CLEAN_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(CLEAN_PARQUET)
    log.info("Clean data saved → %s", CLEAN_PARQUET)

    date_start = clean.index[0].tz_convert(TIMEZONE).strftime("%Y-%m-%d")
    date_end = clean.index[-1].tz_convert(TIMEZONE).strftime("%Y-%m-%d")
    meets_min = n_clean >= 2400

    suspicious_dates = (
        clean.index[clean["is_suspicious"]].tz_convert(TIMEZONE).strftime("%Y-%m-%d").tolist()
        if n_suspicious else []
    )

    summary = f"""
{'=' * 62}
PIPELINE SUMMARY  ({BAR_SIZE} bars, {LOOKBACK_YEARS}-year window)
{'=' * 62}
  Raw bars fetched               : {n_raw:>8,}
  Clean bars remaining           : {n_clean:>8,}
  MIN_BARS_EXPECTED (2400) met   : {'YES' if meets_min else 'NO — COVERAGE CONCERN'}
  ----------------------------------------
  Suspicious bars flagged        : {n_suspicious:>8,}
  {"  Suspicious dates: " + str(suspicious_dates) if suspicious_dates else "  No suspicious bars."}
  ----------------------------------------
  Date range                     : {date_start}  →  {date_end}
{'=' * 62}
"""
    log.info(summary)

    return clean


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_pipeline()
