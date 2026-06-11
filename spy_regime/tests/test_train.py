"""
Tests for model/train.py

All tests use synthetic data — no live internet connection required.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import N_STATES, TRAIN_RATIO
from model.train import (
    FEATURE_COLS,
    diagnose_model,
    load_latest_model,
    save_model,
    scale_features,
    sort_states,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_feature_df(n: int = 400, seed: int = 42) -> pd.DataFrame:
    """Synthetic daily feature DataFrame with log_return and realised_vol."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n, tz="UTC")
    price = 400.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    log_return = np.diff(np.log(price), prepend=0.0)
    rv = pd.Series(log_return).rolling(20).std().fillna(0.005).values
    return pd.DataFrame(
        {"log_return": log_return, "realised_vol": rv},
        index=dates,
    )


def _fit_tiny_hmm(
    n_samples: int = 200,
    n_states: int = 3,
    n_features: int = 2,
    seed: int = 0,
) -> tuple[GaussianHMM, np.ndarray]:
    """Return a small fitted GaussianHMM (full covariance) and the training array."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n_samples, n_features))
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=30,
        tol=1e-2,
    )
    model.fit(X)
    return model, X


# ---------------------------------------------------------------------------
# sort_states
# ---------------------------------------------------------------------------

class TestSortStates:
    def _make_unsorted_hmm(self) -> tuple[GaussianHMM, StandardScaler, list[str]]:
        """HMM with realised_vol means in descending order (worst case for sort)."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        # Override means_: realised_vol (index 1) in descending order
        model.means_ = np.array([
            [0.001, 0.030],   # high vol — should become State 2
            [0.000, 0.010],   # low vol  — should become State 0
            [-0.001, 0.018],  # mid vol  — should become State 1
        ], dtype=float)
        return model, scaler, FEATURE_COLS

    def test_state0_has_lowest_realised_vol(self):
        """After sorting, State 0 must have the lowest realised_vol mean."""
        model, scaler, feature_names = self._make_unsorted_hmm()
        rv_idx = feature_names.index("realised_vol")
        model = sort_states(model, scaler, feature_names)
        means_rv = model.means_[:, rv_idx]
        assert means_rv[0] == pytest.approx(min(means_rv)), (
            "State 0 must have the lowest realised_vol mean after sorting."
        )

    def test_state2_has_highest_realised_vol(self):
        """After sorting, State 2 must have the highest realised_vol mean."""
        model, scaler, feature_names = self._make_unsorted_hmm()
        rv_idx = feature_names.index("realised_vol")
        model = sort_states(model, scaler, feature_names)
        means_rv = model.means_[:, rv_idx]
        assert means_rv[2] == pytest.approx(max(means_rv)), (
            "State 2 must have the highest realised_vol mean after sorting."
        )

    def test_sort_is_monotone_ascending(self):
        """realised_vol means must be strictly ascending after sorting."""
        model, scaler, feature_names = self._make_unsorted_hmm()
        rv_idx = feature_names.index("realised_vol")
        model = sort_states(model, scaler, feature_names)
        means_rv = model.means_[:, rv_idx]
        assert means_rv[0] < means_rv[1] < means_rv[2], (
            "realised_vol means must be strictly ascending: State0 < State1 < State2."
        )

    def test_transmat_reordered_consistently(self):
        """Transition matrix rows AND columns must follow the same permutation."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        model.transmat_ = np.array([
            [0.85, 0.10, 0.05],
            [0.05, 0.90, 0.05],
            [0.03, 0.07, 0.90],
        ], dtype=float)
        model.means_ = np.array([
            [0.001, 0.030],   # high vol → State 2
            [0.000, 0.010],   # low vol  → State 0
            [-0.001, 0.018],  # mid vol  → State 1
        ], dtype=float)
        orig_tm = model.transmat_.copy()
        orig_means = model.means_.copy()
        model = sort_states(model, scaler, FEATURE_COLS)
        rv_idx = FEATURE_COLS.index("realised_vol")
        order = np.argsort(orig_means[:, rv_idx])
        expected_tm = orig_tm[np.ix_(order, order)]
        assert np.allclose(model.transmat_, expected_tm), (
            "transmat_ rows and columns must both be reordered by the sort permutation."
        )

    def test_startprob_reordered(self):
        """startprob_ must follow the same sort permutation as means_."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        model.startprob_ = np.array([0.5, 0.3, 0.2])
        model.means_ = np.array([
            [0.001, 0.030],
            [0.000, 0.010],
            [-0.001, 0.018],
        ], dtype=float)
        orig_sp = model.startprob_.copy()
        orig_means = model.means_.copy()
        model = sort_states(model, scaler, FEATURE_COLS)
        rv_idx = FEATURE_COLS.index("realised_vol")
        order = np.argsort(orig_means[:, rv_idx])
        assert np.allclose(model.startprob_, orig_sp[order]), (
            "startprob_ must be reordered by the same permutation as means_."
        )


# ---------------------------------------------------------------------------
# sort_states — sanity checks
# ---------------------------------------------------------------------------

class TestSortStatesSanityChecks:
    def test_vol_ratio_warning_fires_below_2x(self, caplog):
        """sort_states must warn when State 2 realised_vol < 2x State 0."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        # ratio = 0.011/0.010 = 1.1 — below 2x threshold
        model.means_ = np.array([
            [0.001, 0.010],
            [0.000, 0.0105],
            [-0.001, 0.011],
        ], dtype=float)
        with caplog.at_level(logging.WARNING):
            sort_states(model, scaler, FEATURE_COLS)
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("ratio" in m.lower() or "2x" in m or "separated" in m.lower()
                   for m in warnings), (
            f"Expected vol ratio < 2x warning. Got: {warnings}"
        )

    def test_vol_ratio_no_warning_above_2x(self, caplog):
        """sort_states must NOT warn when State 2 realised_vol >= 2x State 0."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        # ratio = 0.030/0.010 = 3.0 — above 2x threshold
        model.means_ = np.array([
            [0.001, 0.010],
            [0.000, 0.018],
            [-0.001, 0.030],
        ], dtype=float)
        with caplog.at_level(logging.WARNING):
            sort_states(model, scaler, FEATURE_COLS)
        ratio_warns = [r.message for r in caplog.records
                       if r.levelno >= logging.WARNING and "ratio" in r.message.lower()]
        assert not ratio_warns, f"No ratio warning at 3x. Got: {ratio_warns}"

    def test_negative_bear_return_no_warning(self, caplog):
        """sort_states must NOT warn when State 2 log_return mean < 0."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        # log_return mean for Bear (State 2) is negative — correct
        model.means_ = np.array([
            [0.002, 0.010],
            [0.000, 0.018],
            [-0.003, 0.030],  # negative log_return — correct Bear
        ], dtype=float)
        with caplog.at_level(logging.WARNING):
            sort_states(model, scaler, FEATURE_COLS)
        lr_warns = [r.message for r in caplog.records
                    if r.levelno >= logging.WARNING and "non-negative" in r.message.lower()]
        assert not lr_warns, f"Negative Bear return should not trigger warning. Got: {lr_warns}"

    def test_positive_bear_return_fires_warning(self, caplog):
        """sort_states must warn when State 2 (Bear) log_return mean is positive."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        # Bear state has positive mean log_return — mislabelled
        model.means_ = np.array([
            [0.001, 0.010],
            [0.000, 0.018],
            [0.005, 0.030],  # positive log_return — wrong for Bear
        ], dtype=float)
        with caplog.at_level(logging.WARNING):
            sort_states(model, scaler, FEATURE_COLS)
        lr_warns = [r.message for r in caplog.records
                    if r.levelno >= logging.WARNING and
                    ("non-negative" in r.message.lower() or "mislabel" in r.message.lower()
                     or "positive" in r.message.lower())]
        assert lr_warns, (
            f"Positive Bear log_return must trigger a warning. Got all warnings: "
            f"{[r.message for r in caplog.records if r.levelno >= logging.WARNING]}"
        )


# ---------------------------------------------------------------------------
# save_model / load_latest_model
# ---------------------------------------------------------------------------

class TestSaveAndLoad:
    def _make_bundle(self, n_samples: int = 150) -> tuple:
        rng = np.random.default_rng(99)
        X = rng.normal(0, 1, (n_samples, 2))
        model = GaussianHMM(
            n_components=N_STATES, covariance_type="full", n_iter=20,
        )
        model.fit(X)
        scaler = StandardScaler()
        scaler.fit(X)
        X_hold = X[:30]
        diagnostics = diagnose_model(model, X, X_hold, FEATURE_COLS, scaler=scaler)
        return model, scaler, diagnostics

    def test_all_four_files_created(self, tmp_path, monkeypatch):
        """save_model must write hmm_model.pkl, scaler.pkl, metadata.json, state_means_unscaled.csv."""
        import model.train as train_mod
        monkeypatch.setattr(train_mod, "MODEL_REGISTRY_PATH", tmp_path)

        m, sc, diag = self._make_bundle()
        save_dir = save_model(m, sc, diag, FEATURE_COLS, fit_date="2024-01-01",
                              n_train=120, n_holdout=30)

        assert (save_dir / "hmm_model.pkl").exists(), "hmm_model.pkl missing."
        assert (save_dir / "scaler.pkl").exists(), "scaler.pkl missing."
        assert (save_dir / "metadata.json").exists(), "metadata.json missing."
        assert (save_dir / "state_means_unscaled.csv").exists(), "state_means_unscaled.csv missing."

    def test_latest_txt_updated(self, tmp_path, monkeypatch):
        """save_model must write/update latest.txt in the registry root."""
        import model.train as train_mod
        monkeypatch.setattr(train_mod, "MODEL_REGISTRY_PATH", tmp_path)

        m, sc, diag = self._make_bundle()
        save_dir = save_model(m, sc, diag, FEATURE_COLS, fit_date="2024-02-01")

        latest_txt = tmp_path / "latest.txt"
        assert latest_txt.exists(), "latest.txt must be written."
        assert Path(latest_txt.read_text().strip()) == save_dir

    def test_load_returns_required_keys(self, tmp_path, monkeypatch):
        """load_latest_model must return dict with keys: model, scaler, feature_names, metadata."""
        import model.train as train_mod
        monkeypatch.setattr(train_mod, "MODEL_REGISTRY_PATH", tmp_path)

        m, sc, diag = self._make_bundle()
        save_model(m, sc, diag, FEATURE_COLS, fit_date="2024-03-01")

        bundle = load_latest_model()
        required_keys = {"model", "scaler", "feature_names", "metadata"}
        assert required_keys <= set(bundle.keys()), (
            f"load_latest_model missing keys: {required_keys - set(bundle.keys())}"
        )

    def test_load_model_can_predict(self, tmp_path, monkeypatch):
        """Loaded model must be callable with .predict() on a synthetic array."""
        import model.train as train_mod
        monkeypatch.setattr(train_mod, "MODEL_REGISTRY_PATH", tmp_path)

        m, sc, diag = self._make_bundle()
        save_model(m, sc, diag, FEATURE_COLS, fit_date="2024-04-01")

        bundle = load_latest_model()
        rng = np.random.default_rng(0)
        X_test = rng.normal(0, 1, (10, 2))
        preds = bundle["model"].predict(X_test)
        assert len(preds) == 10
        assert set(preds).issubset(set(range(N_STATES))), (
            f"Predictions must be in {{0..{N_STATES-1}}}."
        )

    def test_metadata_json_contains_required_fields(self, tmp_path, monkeypatch):
        """metadata.json must contain all required fields."""
        import model.train as train_mod
        monkeypatch.setattr(train_mod, "MODEL_REGISTRY_PATH", tmp_path)

        m, sc, diag = self._make_bundle()
        save_dir = save_model(m, sc, diag, FEATURE_COLS, fit_date="2024-05-01",
                              n_train=120, n_holdout=30)

        with open(save_dir / "metadata.json", encoding="utf-8") as fh:
            meta = json.load(fh)

        required = {
            "fit_date", "n_states", "covariance_type", "n_features",
            "feature_names", "training_bar_count", "holdout_bar_count",
            "train_ll_per_bar", "holdout_ll_per_bar", "state_occupation",
            "transition_diagonal", "avg_durations_days",
            "bhattacharyya_distances", "warnings_fired",
        }
        missing = required - set(meta.keys())
        assert not missing, f"metadata.json missing fields: {missing}"


# ---------------------------------------------------------------------------
# diagnose_model — key checks
# ---------------------------------------------------------------------------

class TestDiagnoseModel:
    def test_returns_dict_with_required_keys(self):
        """diagnose_model must return dict containing all required metric keys."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        result = diagnose_model(model, X, X[:30], FEATURE_COLS, scaler=scaler)
        required = {
            "transition_matrix", "transition_diagonal", "avg_durations_days",
            "bhattacharyya_distances", "train_ll_per_bar", "holdout_ll_per_bar",
            "ll_gap", "state_occupation", "state_means_unscaled", "warnings_fired",
        }
        missing = required - set(result.keys())
        assert not missing, f"diagnose_model missing keys: {missing}"

    def test_warns_on_low_transition_diagonal(self, caplog):
        """diagnose_model must warn when any transition diagonal < MIN_TRANSITION_DIAGONAL."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        n = model.n_components
        low_diag = 0.70
        off = (1.0 - low_diag) / (n - 1)
        tm = np.full((n, n), off)
        np.fill_diagonal(tm, low_diag)
        model.transmat_ = tm
        with caplog.at_level(logging.WARNING):
            diagnose_model(model, X, X[:30], FEATURE_COLS, scaler=scaler)
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("diagonal" in m.lower() or "persistent" in m.lower() or
                   "flickering" in m.lower() for m in warnings), (
            f"Expected low diagonal warning. Got: {warnings}"
        )

    def test_state_occupation_list_length(self):
        """state_occupation must have exactly N_STATES entries."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        result = diagnose_model(model, X, X[:30], FEATURE_COLS, scaler=scaler)
        assert len(result["state_occupation"]) == N_STATES

    def test_soft_probs_in_diagnose_output(self):
        """bhattacharyya_distances must contain all 3 pairs: S0_S1, S0_S2, S1_S2."""
        model, X = _fit_tiny_hmm()
        scaler = StandardScaler()
        scaler.fit(X)
        result = diagnose_model(model, X, X[:30], FEATURE_COLS, scaler=scaler)
        bd = result["bhattacharyya_distances"]
        assert "S0_S1" in bd
        assert "S0_S2" in bd
        assert "S1_S2" in bd
