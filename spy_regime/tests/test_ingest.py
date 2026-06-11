"""
Tests for data/ingest.py

All tests use synthetic DataFrames — no live internet connection required.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.ingest import clean_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_daily_df(n: int = 30, base_price: float = 450.0) -> pd.DataFrame:
    """Synthetic weekday-only daily OHLCV DataFrame with UTC-aware index."""
    # Generate business days only
    dates = pd.bdate_range("2023-01-03", periods=n, tz="America/New_York")
    dates_utc = dates.tz_convert("UTC")
    close = base_price + np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "open": close - 1.0,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "volume": np.full(n, 100_000_000, dtype=float),
        },
        index=dates_utc,
    )


# ---------------------------------------------------------------------------
# clean_data — zero volume
# ---------------------------------------------------------------------------

class TestCleanDataZeroVolume:
    def test_removes_zero_volume_bars(self):
        """Bars with volume == 0 must be dropped."""
        df = _make_daily_df(n=10)
        df.iloc[3, df.columns.get_loc("volume")] = 0.0
        result = clean_data(df)
        # First bar is always dropped (log_return warmup), so check by index
        assert df.index[3] not in result.index, "Zero-volume bar must be removed."

    def test_zero_volume_removal_logs_warning(self, caplog):
        """Zero-volume removal must be logged at WARNING level."""
        df = _make_daily_df(n=10)
        df.iloc[2, df.columns.get_loc("volume")] = 0.0
        with caplog.at_level(logging.WARNING):
            clean_data(df)
        assert any("volume" in m.lower() or "zero" in m.lower() for m in
                   [r.message for r in caplog.records if r.levelno >= logging.WARNING])


# ---------------------------------------------------------------------------
# clean_data — suspicious move flag
# ---------------------------------------------------------------------------

class TestCleanDataSuspiciousMove:
    def test_flags_suspicious_moves_above_10_pct(self):
        """Bars with |log_return| > 10% must be flagged is_suspicious=True."""
        df = _make_daily_df(n=10)
        # Force a 20% jump on bar 5 (relative to bar 4)
        df.iloc[5, df.columns.get_loc("close")] = df.iloc[4]["close"] * 1.20
        df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["close"] + 1.0
        result = clean_data(df)
        suspicious = result.loc[result["is_suspicious"]]
        assert len(suspicious) >= 1, "A 20% move must be flagged as suspicious."

    def test_suspicious_move_not_dropped(self):
        """Suspicious bars must be RETAINED in the output, not dropped."""
        df = _make_daily_df(n=10)
        df.iloc[5, df.columns.get_loc("close")] = df.iloc[4]["close"] * 1.20
        df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["close"] + 1.0
        result = clean_data(df)
        assert df.index[5] in result.index, (
            "Suspicious bar must be retained (flagged, not dropped)."
        )

    def test_normal_moves_not_flagged(self):
        """Normal daily moves (~0.1–0.5%) must not be flagged."""
        df = _make_daily_df(n=20)  # price moves ~$1 per bar on ~$450 base ≈ 0.2%
        result = clean_data(df)
        assert result["is_suspicious"].sum() == 0, (
            "Normal 0.2% moves should not trigger the suspicious flag."
        )


# ---------------------------------------------------------------------------
# clean_data — deduplication
# ---------------------------------------------------------------------------

class TestCleanDataDeduplication:
    def test_deduplicates_timestamps_keep_last(self):
        """Duplicate timestamps must be deduplicated, keeping the last row."""
        df = _make_daily_df(n=5)
        # Duplicate bar at index 2 with a different close price
        dup = df.iloc[[2]].copy()
        dup.iloc[0, dup.columns.get_loc("close")] = 999.0
        df_duped = pd.concat([df, dup]).sort_index()
        result = clean_data(df_duped)
        # After dedup, the duplicate timestamp should appear once
        assert result.index.is_unique, "Resulting index must have no duplicate timestamps."

    def test_keeps_last_on_duplicate(self):
        """When deduplicating, the LAST occurrence of the timestamp is kept."""
        df = _make_daily_df(n=5)
        dup = df.iloc[[2]].copy()
        dup.iloc[0, dup.columns.get_loc("close")] = 999.0
        df_duped = pd.concat([df, dup]).sort_index()
        result = clean_data(df_duped)
        ts = df.index[2]
        if ts in result.index:
            assert float(result.loc[ts, "close"]) == pytest.approx(999.0), (
                "Last occurrence (close=999) should be kept, not first."
            )


# ---------------------------------------------------------------------------
# clean_data — log_return column
# ---------------------------------------------------------------------------

class TestCleanDataLogReturn:
    def test_log_return_column_present(self):
        """Clean output must contain a 'log_return' column."""
        df = _make_daily_df(n=15)
        result = clean_data(df)
        assert "log_return" in result.columns, "log_return column must be present."

    def test_log_return_is_finite(self):
        """All log_return values must be finite (no NaN or inf)."""
        df = _make_daily_df(n=15)
        result = clean_data(df)
        assert result["log_return"].notna().all(), "log_return must have no NaN values."
        assert np.isfinite(result["log_return"].values).all(), (
            "log_return must have no inf values."
        )

    def test_log_return_values_correct(self):
        """log_return must equal log(close_t / close_{t-1})."""
        df = _make_daily_df(n=5)
        result = clean_data(df)
        # Check a middle bar (first bar is dropped)
        for i in range(1, len(result)):
            expected = np.log(result["close"].iloc[i] / result["close"].iloc[i - 1])
            actual = result["log_return"].iloc[i]
            assert abs(actual - expected) < 1e-10, (
                f"log_return at bar {i} incorrect: got {actual}, expected {expected}"
            )


# ---------------------------------------------------------------------------
# clean_data — weekend removal
# ---------------------------------------------------------------------------

class TestCleanDataWeekendRemoval:
    def test_removes_saturday_rows(self):
        """Saturday rows must be dropped."""
        df = _make_daily_df(n=5)
        # Inject a Saturday row (midnight UTC — Saturday in UTC)
        sat_ts = pd.Timestamp("2023-01-07 00:00:00", tz="UTC")  # dayofweek=5 (Sat) in UTC
        sat_row = pd.DataFrame(
            {
                "open": [450.0], "high": [452.0], "low": [448.0],
                "close": [451.0], "volume": [50_000_000.0],
            },
            index=pd.DatetimeIndex([sat_ts]),
        )
        df_with_sat = pd.concat([df, sat_row]).sort_index()
        result = clean_data(df_with_sat)
        # Weekend check uses UTC dayofweek — verify UTC weekday is Mon–Fri
        assert (result.index.dayofweek < 5).all(), "Saturday UTC rows must be removed."


# ---------------------------------------------------------------------------
# clean_data — high < low removal
# ---------------------------------------------------------------------------

class TestCleanDataInvertedHL:
    def test_removes_high_less_than_low(self):
        """Bars where high < low must be dropped."""
        df = _make_daily_df(n=10)
        df.iloc[4, df.columns.get_loc("high")] = df.iloc[4]["low"] - 1.0
        result = clean_data(df)
        assert df.index[4] not in result.index, "Inverted high/low bar must be removed."
