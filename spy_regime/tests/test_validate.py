"""
Tests for validation/validate.py

All tests use synthetic data — no live internet connection required.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.validate import (
    AMBIGUITY_THRESHOLD,
    export_regime_labels,
    generate_regime_labels,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_daily_feature_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Synthetic daily feature DataFrame with close, log_return, realised_vol."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")
    price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    log_return = np.diff(np.log(price), prepend=0.0)
    rv = pd.Series(log_return).rolling(20).std().fillna(0.005).values
    return pd.DataFrame(
        {
            "close": price,
            "log_return": log_return,
            "realised_vol": rv,
        },
        index=dates,
    )


def _fit_and_scale(df: pd.DataFrame, n_states: int = 3) -> tuple:
    """Fit a tiny HMM and return (model, X_scaled)."""
    feat_cols = ["log_return", "realised_vol"]
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feat_cols].values)
    model = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=30)
    model.fit(X)
    return model, X


# ---------------------------------------------------------------------------
# generate_regime_labels — soft probability sum
# ---------------------------------------------------------------------------

class TestSoftProbabilities:
    def test_soft_probs_sum_to_one(self):
        """Soft probabilities (prob_bull + prob_sideways + prob_bear) must sum to 1.0."""
        df = _make_daily_feature_df(n=150)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)
        prob_sum = result["prob_bull"] + result["prob_sideways"] + result["prob_bear"]
        assert np.allclose(prob_sum.values, 1.0, atol=1e-6), (
            "Soft probabilities must sum to 1.0 for every bar."
        )

    def test_max_prob_equals_max_of_three_probs(self):
        """max_prob column must equal max(prob_bull, prob_sideways, prob_bear)."""
        df = _make_daily_feature_df(n=150)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)
        expected_max = result[["prob_bull", "prob_sideways", "prob_bear"]].max(axis=1)
        assert np.allclose(result["max_prob"].values, expected_max.values, atol=1e-10), (
            "max_prob must equal the maximum of the three probability columns."
        )

    def test_prob_columns_are_non_negative(self):
        """All soft probability values must be non-negative."""
        df = _make_daily_feature_df(n=150)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)
        for col in ["prob_bull", "prob_sideways", "prob_bear"]:
            assert (result[col] >= 0).all(), f"{col} contains negative values."

    def test_prob_columns_at_most_one(self):
        """All soft probability values must be <= 1.0."""
        df = _make_daily_feature_df(n=150)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)
        for col in ["prob_bull", "prob_sideways", "prob_bear"]:
            assert (result[col] <= 1.0 + 1e-9).all(), f"{col} contains values > 1.0."


# ---------------------------------------------------------------------------
# generate_regime_labels — is_ambiguous
# ---------------------------------------------------------------------------

class TestIsAmbiguous:
    def test_ambiguous_fires_correctly_at_threshold(self):
        """is_ambiguous must be True when max_prob < AMBIGUITY_THRESHOLD (0.60)."""
        df = _make_daily_feature_df(n=100)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)

        # Verify consistency: is_ambiguous ↔ max_prob < AMBIGUITY_THRESHOLD
        expected_ambiguous = result["max_prob"] < AMBIGUITY_THRESHOLD
        assert (result["is_ambiguous"] == expected_ambiguous).all(), (
            f"is_ambiguous must be True when max_prob < {AMBIGUITY_THRESHOLD}."
        )

    def test_is_ambiguous_is_boolean_column(self):
        """is_ambiguous must be a boolean dtype column."""
        df = _make_daily_feature_df(n=100)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)
        assert result["is_ambiguous"].dtype == bool or result["is_ambiguous"].dtype == np.bool_, (
            "is_ambiguous must be a boolean column."
        )

    def test_high_confidence_model_not_ambiguous(self):
        """With 3 very separated clusters, most bars should not be ambiguous."""
        rng = np.random.default_rng(10)
        # Generate clearly separable clusters
        n_per = 80
        X_clust = np.vstack([
            rng.multivariate_normal([-2.0, -2.0], [[0.1, 0], [0, 0.1]], n_per),
            rng.multivariate_normal([0.0, 0.0],  [[0.1, 0], [0, 0.1]], n_per),
            rng.multivariate_normal([2.0, 2.0],  [[0.1, 0], [0, 0.1]], n_per),
        ])
        model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100)
        model.fit(X_clust)

        dates = pd.bdate_range("2020-01-02", periods=len(X_clust), tz="UTC")
        df = pd.DataFrame(
            {"close": 400.0, "log_return": X_clust[:, 0], "realised_vol": np.abs(X_clust[:, 1])},
            index=dates,
        )
        result = generate_regime_labels(model, X_clust, df)
        ambig_frac = result["is_ambiguous"].mean()
        assert ambig_frac < 0.30, (
            f"Well-separated clusters should produce < 30% ambiguous bars, got {ambig_frac:.1%}."
        )


# ---------------------------------------------------------------------------
# generate_regime_labels — required columns
# ---------------------------------------------------------------------------

class TestRequiredColumns:
    def test_all_required_columns_present(self):
        """generate_regime_labels must add all required regime columns."""
        df = _make_daily_feature_df(n=100)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)
        required = [
            "regime", "regime_label", "prob_bull", "prob_sideways", "prob_bear",
            "max_prob", "is_ambiguous",
        ]
        for col in required:
            assert col in result.columns, f"Column '{col}' missing from output."

    def test_regime_labels_match_hard_labels(self):
        """regime_label string must match the STATE_LABELS mapping for each regime int."""
        from config import STATE_LABELS
        df = _make_daily_feature_df(n=100)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)
        for _, row in result.iterrows():
            expected_label = STATE_LABELS[int(row["regime"])]
            assert row["regime_label"] == expected_label, (
                f"regime_label='{row['regime_label']}' doesn't match "
                f"STATE_LABELS[{row['regime']}]='{expected_label}'."
            )

    def test_regime_values_in_valid_range(self):
        """regime column must only contain 0, 1, or 2."""
        df = _make_daily_feature_df(n=100)
        model, X = _fit_and_scale(df)
        result = generate_regime_labels(model, X, df)
        assert set(result["regime"].unique()).issubset({0, 1, 2}), (
            "regime column must only contain values 0, 1, 2."
        )


# ---------------------------------------------------------------------------
# export_regime_labels
# ---------------------------------------------------------------------------

class TestExportRegimeLabels:
    def test_creates_parquet_with_all_required_columns(self, tmp_path, monkeypatch):
        """export_regime_labels must save a parquet containing all required columns."""
        import validation.validate as val_mod
        monkeypatch.setattr(val_mod, "OUTPUT_PATH", tmp_path)

        df = _make_daily_feature_df(n=100)
        model, X = _fit_and_scale(df)
        labelled = generate_regime_labels(model, X, df)

        out_path = export_regime_labels(labelled)
        assert out_path.exists(), "Output parquet file must be created."

        loaded = pd.read_parquet(out_path)
        required = [
            "close", "log_return", "realised_vol", "regime", "regime_label",
            "prob_bull", "prob_sideways", "prob_bear", "max_prob", "is_ambiguous",
        ]
        for col in required:
            assert col in loaded.columns, f"Column '{col}' missing from exported parquet."

    def test_raises_on_missing_columns(self, tmp_path, monkeypatch):
        """export_regime_labels must raise ValueError if required columns are missing."""
        import validation.validate as val_mod
        monkeypatch.setattr(val_mod, "OUTPUT_PATH", tmp_path)

        df = _make_daily_feature_df(n=50)
        # Provide a df missing regime columns
        with pytest.raises(ValueError, match="missing"):
            export_regime_labels(df)

    def test_exported_row_count_matches_input(self, tmp_path, monkeypatch):
        """Exported parquet must have the same row count as the input DataFrame."""
        import validation.validate as val_mod
        monkeypatch.setattr(val_mod, "OUTPUT_PATH", tmp_path)

        df = _make_daily_feature_df(n=120)
        model, X = _fit_and_scale(df)
        labelled = generate_regime_labels(model, X, df)

        out_path = export_regime_labels(labelled)
        loaded = pd.read_parquet(out_path)
        assert len(loaded) == len(labelled), (
            "Exported row count must match the labelled DataFrame."
        )


# ---------------------------------------------------------------------------
# Holdout validation tests
# ---------------------------------------------------------------------------

class TestHoldoutValidation:
    """Tests for validation/holdout_validation.py."""

    def test_label_holdout_columns(self):
        """label_holdout must add all required columns; prob columns must have no NaN."""
        from sklearn.preprocessing import StandardScaler
        from validation.holdout_validation import label_holdout

        df = _make_daily_feature_df(n=150)
        feat_cols = ["log_return", "realised_vol"]
        sc = StandardScaler()
        X_sc = sc.fit_transform(df[feat_cols].values)
        m = GaussianHMM(n_components=3, covariance_type="full", n_iter=50)
        m.fit(X_sc)

        result = label_holdout(m, sc, df)

        required = [
            "regime", "regime_label",
            "prob_bull", "prob_sideways", "prob_bear",
            "max_prob", "is_ambiguous",
        ]
        for col in required:
            assert col in result.columns, f"Column '{col}' missing from label_holdout output."

        for col in ["prob_bull", "prob_sideways", "prob_bear", "max_prob"]:
            assert result[col].notna().all(), f"Column '{col}' must not contain NaN."

    def test_forward_returns_shape(self):
        """fwd_1d, fwd_5d, fwd_20d must be present with the same length as the DataFrame."""
        from validation.holdout_validation import test_forward_returns

        df = _make_daily_feature_df(n=100)
        model, X = _fit_and_scale(df)
        labelled = generate_regime_labels(model, X, df)

        test_forward_returns(labelled)

        for col in ["fwd_1d", "fwd_5d", "fwd_20d"]:
            assert col in labelled.columns, f"Column '{col}' not added by test_forward_returns."
            assert len(labelled[col]) == len(labelled), (
                f"'{col}' must have the same length as the DataFrame (NaNs at tail are expected)."
            )

    def test_vol_monotonic_synthetic(self):
        """Monotonicity check returns True when realised_vol is Bull < Sideways < Bear."""
        from validation.holdout_validation import test_volatility_by_regime

        rng = np.random.default_rng(99)
        n = 240
        dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")

        # Explicitly separated volatility levels: Bull < Sideways < Bear
        regimes = ["Bull"] * 100 + ["Sideways"] * 100 + ["Bear"] * 40
        vols    = [0.005] * 100 + [0.010] * 100 + [0.020] * 40

        df = pd.DataFrame(
            {
                "close":        400.0,
                "log_return":   rng.normal(0, 0.01, n),
                "realised_vol": vols,
                "regime":       [0] * 100 + [1] * 100 + [2] * 40,
                "regime_label": regimes,
            },
            index=dates,
        )

        result = test_volatility_by_regime(df)
        assert result is True, (
            "test_volatility_by_regime must return True when vol is Bull < Sideways < Bear."
        )

    def test_transition_detection(self):
        """A sequence with exactly one Bull-to-Sideways transition must detect exactly one."""
        from validation.holdout_validation import test_regime_transitions

        rng = np.random.default_rng(42)
        n = 60
        dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")

        # Transition at index 25: bar 24 is Bull, bar 25 is Sideways
        regimes = ["Bull"] * 25 + ["Sideways"] * 35

        df = pd.DataFrame(
            {
                "close":        400.0,
                "log_return":   rng.normal(0, 0.01, n),
                "realised_vol": 0.01,
                "regime":       [0] * 25 + [1] * 35,
                "regime_label": regimes,
            },
            index=dates,
        )

        n_transitions, _ = test_regime_transitions(df)
        assert n_transitions == 1, (
            f"Expected exactly 1 Bull-to-Sideways transition, got {n_transitions}."
        )
