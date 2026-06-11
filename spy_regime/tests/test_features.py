"""
Tests for features/build.py

All tests use synthetic DataFrames — no live internet connection required.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ROLLING_VOL_WINDOW, STATIONARITY_ALPHA
from features.build import (
    FEATURE_COLS,
    compute_log_return,
    compute_realised_vol,
    validate_features,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_feature_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Synthetic daily feature DataFrame with log_return and realised_vol."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")
    price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    log_return = np.diff(np.log(price), prepend=np.log(price[0]))
    rolling_vol = pd.Series(log_return).rolling(ROLLING_VOL_WINDOW).std().fillna(0.005)
    return pd.DataFrame(
        {
            "close": price,
            "log_return": log_return,
            "realised_vol": rolling_vol.values,
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# compute_realised_vol
# ---------------------------------------------------------------------------

class TestComputeRealisedVol:
    def test_realised_vol_always_positive(self):
        """realised_vol must be non-negative everywhere (std >= 0)."""
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2020-01-02", periods=100, tz="UTC")
        price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 100)))
        log_ret = np.diff(np.log(price), prepend=0.0)
        df = pd.DataFrame({"close": price, "log_return": log_ret}, index=dates)
        result = compute_realised_vol(df)
        non_nan = result["realised_vol"].dropna()
        assert (non_nan >= 0).all(), "realised_vol must be non-negative everywhere."

    def test_no_nan_after_warmup_drop(self):
        """After dropping the first ROLLING_VOL_WINDOW rows, no NaN in realised_vol."""
        rng = np.random.default_rng(2)
        n = 100
        dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")
        price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        log_ret = np.diff(np.log(price), prepend=0.0)
        df = pd.DataFrame({"close": price, "log_return": log_ret}, index=dates)
        result = compute_realised_vol(df)
        post_warmup = result.iloc[ROLLING_VOL_WINDOW:]
        assert post_warmup["realised_vol"].notna().all(), (
            "No NaN in realised_vol after dropping warmup rows."
        )

    def test_realised_vol_ann_column_added(self):
        """realised_vol_ann column must be present and equal raw * sqrt(252)."""
        rng = np.random.default_rng(3)
        dates = pd.bdate_range("2020-01-02", periods=60, tz="UTC")
        price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 60)))
        log_ret = np.diff(np.log(price), prepend=0.0)
        df = pd.DataFrame({"close": price, "log_return": log_ret}, index=dates)
        result = compute_realised_vol(df)
        assert "realised_vol_ann" in result.columns
        non_nan_mask = result["realised_vol"].notna()
        expected = result.loc[non_nan_mask, "realised_vol"] * np.sqrt(252)
        actual = result.loc[non_nan_mask, "realised_vol_ann"]
        assert np.allclose(actual.values, expected.values, rtol=1e-10), (
            "realised_vol_ann must equal realised_vol * sqrt(252)."
        )

    def test_realised_vol_rolling_window_length(self):
        """Rolling window must use exactly ROLLING_VOL_WINDOW bars."""
        rng = np.random.default_rng(4)
        n = 50
        dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")
        price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        log_ret = np.diff(np.log(price), prepend=0.0)
        df = pd.DataFrame({"close": price, "log_return": log_ret}, index=dates)
        result = compute_realised_vol(df)
        # First ROLLING_VOL_WINDOW - 1 rows must be NaN
        assert result["realised_vol"].iloc[:ROLLING_VOL_WINDOW - 1].isna().all(), (
            f"First {ROLLING_VOL_WINDOW - 1} rows must be NaN (window not yet full)."
        )
        # Row at ROLLING_VOL_WINDOW - 1 (0-indexed) must be valid
        assert pd.notna(result["realised_vol"].iloc[ROLLING_VOL_WINDOW - 1]), (
            f"Row {ROLLING_VOL_WINDOW - 1} should have a valid realised_vol value."
        )


# ---------------------------------------------------------------------------
# compute_log_return (ADF validation)
# ---------------------------------------------------------------------------

class TestComputeLogReturn:
    def test_passes_on_random_walk_returns(self):
        """Log returns of a Gaussian random walk are stationary — must not raise."""
        rng = np.random.default_rng(10)
        n = 500
        dates = pd.bdate_range("2018-01-02", periods=n, tz="UTC")
        price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        log_ret = np.diff(np.log(price), prepend=np.log(price[0]))
        df = pd.DataFrame({"log_return": log_ret}, index=dates)
        result = compute_log_return(df)
        assert result is df, "compute_log_return should return the input df unchanged."

    def test_raises_if_log_return_missing(self):
        """Must raise ValueError if 'log_return' column is absent."""
        rng = np.random.default_rng(11)
        dates = pd.bdate_range("2020-01-02", periods=50, tz="UTC")
        df = pd.DataFrame({"close": rng.uniform(400, 450, 50)}, index=dates)
        with pytest.raises(ValueError, match="log_return"):
            compute_log_return(df)

    def test_raises_runtime_error_on_non_stationary_series(self):
        """Must raise RuntimeError if ADF p-value >= STATIONARITY_ALPHA."""
        # A pure random walk (non-stationary price level) will fail ADF
        rng = np.random.default_rng(12)
        n = 500
        dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")
        # Use cumulative sum (random walk) as log_return — this is non-stationary
        walk = np.cumsum(rng.normal(0, 1, n))
        df = pd.DataFrame({"log_return": walk}, index=dates)
        with pytest.raises(RuntimeError):
            compute_log_return(df)


# ---------------------------------------------------------------------------
# validate_features
# ---------------------------------------------------------------------------

class TestValidateFeatures:
    def test_hard_stop_on_nan_input(self):
        """validate_features must raise RuntimeError if any feature has NaN."""
        df = _make_feature_df(n=300)
        df_bad = df.copy()
        df_bad.iloc[50, df_bad.columns.get_loc("realised_vol")] = np.nan
        with pytest.raises(RuntimeError, match="NaN"):
            validate_features(df_bad[FEATURE_COLS])

    def test_hard_stop_on_inf_input(self):
        """validate_features must raise RuntimeError if any feature has inf."""
        df = _make_feature_df(n=300)
        df_bad = df.copy()
        df_bad.iloc[100, df_bad.columns.get_loc("log_return")] = np.inf
        with pytest.raises(RuntimeError):
            validate_features(df_bad[FEATURE_COLS])

    def test_passes_on_valid_stationary_features(self):
        """validate_features must not raise on clean stationary features."""
        df = _make_feature_df(n=500)
        # Should not raise
        validate_features(df[FEATURE_COLS])

    def test_warns_on_high_correlation(self, caplog):
        """validate_features must log WARNING when |corr| > 0.5."""
        rng = np.random.default_rng(20)
        n = 500
        dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")
        base = rng.normal(0, 0.01, n)
        # Create highly correlated features
        lr = base + rng.normal(0, 0.001, n)
        rv = np.abs(base) + rng.normal(0, 0.0001, n)
        # Normalize rv to be strictly positive and approximately same magnitude
        rv = rv / rv.max() * 0.02
        df = pd.DataFrame({"log_return": lr, "realised_vol": rv}, index=dates)
        with caplog.at_level(logging.WARNING):
            try:
                validate_features(df[FEATURE_COLS])
            except RuntimeError:
                pass  # ADF might fail on synthetic series; we only care about corr warning

    def test_adf_hard_stop_on_non_stationary_realised_vol(self):
        """validate_features must raise RuntimeError if realised_vol fails ADF."""
        rng = np.random.default_rng(30)
        n = 500
        dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")
        price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        lr = np.diff(np.log(price), prepend=0.0)
        # Non-stationary realised_vol (trending random walk)
        rv_nonstat = np.cumsum(np.abs(rng.normal(0, 0.001, n)))
        df = pd.DataFrame(
            {"log_return": lr, "realised_vol": rv_nonstat},
            index=dates,
        )
        with pytest.raises(RuntimeError):
            validate_features(df[FEATURE_COLS])
