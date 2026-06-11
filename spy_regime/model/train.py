"""
SPY Daily Regime HMM Training Pipeline.

Trains a 3-state Gaussian HMM on daily SPY features (log_return,
realised_vol) using full covariance, sorts states by realised_vol
ascending (Bull / Sideways / Bear), runs diagnostics, and saves a
versioned model bundle to the registry.

Run standalone:
    python model/train.py
"""

import json
import logging
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    BHATTACHARYYA_FLOOR,
    COVARIANCE_TYPE,
    FEATURES_PARQUET,
    MIN_TRANSITION_DIAGONAL,
    MODEL_REGISTRY_PATH,
    N_INIT,
    N_ITER,
    N_STATES,
    S0_S2_BD_FLOOR,
    STATE_LABELS,
    STATE_ORDER_FEATURE,
    TOL,
    TRAIN_RATIO,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

FEATURE_COLS: list[str] = ["log_return", "realised_vol"]

_MIN_STATE_OCCUPATION: float = 0.10
_MAX_STATE_OCCUPATION: float = 0.70
_BEAR_MIN: float = 0.05
_BEAR_MAX: float = 0.20
_VOL_RATIO_MIN: float = 2.0        # State 2 realised_vol must be >= 2x State 0
_BULL_POSITIVE_RETURN_FLOOR: float = 0.55  # State 0 Bull should have > 55% positive returns
_OVERFIT_LL_GAP: float = 0.3       # lower than NQ — full covariance should generalise well
_BIC_WARN_DELTA: float = 50.0      # warn if 2-state BIC within 50 pts of 3-state
_BIC_4STATE_WARN_DELTA: float = 100.0

# Expected state duration ranges (daily bars — 1 bar = 1 trading day)
_BULL_DURATION_MIN: float = 20.0   # days
_BULL_DURATION_MAX: float = 40.0   # days (SPY bull phases typically weeks to months)
_BEAR_DURATION_MIN: float = 8.0    # days
_BEAR_DURATION_MAX: float = 15.0   # days (bear sell-offs are fast and episodic)


# ---------------------------------------------------------------------------
# Feature Scaling
# ---------------------------------------------------------------------------

def scale_features(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Standardise features to zero mean and unit variance.

    Scaler is fitted on the first TRAIN_RATIO fraction of the data only.
    The holdout is transformed with the training scaler — fitting the scaler
    on holdout data is a form of lookahead leakage.

    Parameters
    ----------
    df : pd.DataFrame
        Full feature DataFrame (train + holdout, chronological order).
    feature_cols : list[str] | None
        Columns to scale. Defaults to FEATURE_COLS.

    Returns
    -------
    X_train : np.ndarray  shape (n_train, n_features)
    X_holdout : np.ndarray  shape (n_holdout, n_features)
    scaler : StandardScaler  fitted on train only
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    n_train = int(len(df) * TRAIN_RATIO)
    train_arr = df.iloc[:n_train][feature_cols].values
    holdout_arr = df.iloc[n_train:][feature_cols].values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_arr)

    # sklearn ≥1.6 rejects zero-sample transform; return an empty array directly.
    if len(holdout_arr) > 0:
        X_holdout = scaler.transform(holdout_arr)
    else:
        X_holdout = np.empty((0, len(feature_cols)), dtype=np.float64)

    log.info(
        "scale_features: train=%d bars, holdout=%d bars  (%.0f/%.0f split).",
        len(X_train),
        len(X_holdout),
        TRAIN_RATIO * 100,
        (1.0 - TRAIN_RATIO) * 100,
    )
    return X_train, X_holdout, scaler


# ---------------------------------------------------------------------------
# HMM Fitting
# ---------------------------------------------------------------------------

def fit_hmm(X_train: np.ndarray) -> GaussianHMM:
    """
    Fit a GaussianHMM with N_INIT random restarts, returning the best model.

    Full covariance captures the within-state correlation between log_return
    and realised_vol — e.g. Bear states combine negative returns AND high vol.
    EM is sensitive to initialisation; N_INIT restarts guard against local optima.

    Parameters
    ----------
    X_train : np.ndarray  shape (n_samples, n_features)
        Scaled training features.

    Returns
    -------
    GaussianHMM
        Best model (highest training log-likelihood) across all restarts.
    """
    best_model: GaussianHMM | None = None
    best_ll = -np.inf
    all_lls: list[float] = []

    log.info(
        "fit_hmm: %d random restarts  N_STATES=%d  COVARIANCE_TYPE=%s  N_ITER=%d",
        N_INIT, N_STATES, COVARIANCE_TYPE, N_ITER,
    )

    for i in range(N_INIT):
        m = GaussianHMM(
            n_components=N_STATES,
            covariance_type=COVARIANCE_TYPE,
            n_iter=N_ITER,
            tol=TOL,
        )
        m.fit(X_train)
        ll = float(m.score(X_train))
        all_lls.append(ll)
        log.debug("  restart %02d/%02d: train_ll=%.6f", i + 1, N_INIT, ll)
        if ll > best_ll:
            best_ll = ll
            best_model = m

    worst_ll = min(all_lls)
    spread = best_ll - worst_ll
    log.info(
        "fit_hmm: best_ll=%.6f  worst_ll=%.6f  spread=%.6f across %d restarts.",
        best_ll, worst_ll, spread, N_INIT,
    )
    if spread > 1.0:
        log.warning(
            "fit_hmm: large LL spread %.4f — loss surface has many local optima; "
            "model may be unstable across refits.",
            spread,
        )

    assert best_model is not None
    return best_model


# ---------------------------------------------------------------------------
# State Sorting
# ---------------------------------------------------------------------------

def sort_states(
    model: GaussianHMM,
    scaler: StandardScaler,
    feature_names: list[str],
) -> GaussianHMM:
    """
    Reorder HMM states by ascending STATE_ORDER_FEATURE (realised_vol) mean.

    The HMM assigns state indices arbitrarily after each fit. Without this
    sort, the Bull/Sideways/Bear mapping is inconsistent across refits.
    Must be applied after every fit without exception.

    State mapping after sort (3-state model):
      State 0 = lowest realised_vol mean  → Bull
      State 1 = medium realised_vol mean  → Sideways
      State 2 = highest realised_vol mean → Bear

    Post-sort sanity checks:
      - State 2 realised_vol mean must be >= 2x State 0 (otherwise Bear state
        is not well separated from Bull — expected ratio is 3–4x on SPY daily)
      - State 2 log_return mean must be negative (Bear markets have negative
        mean returns by definition — if positive, states are mislabelled)

    Parameters
    ----------
    model : GaussianHMM
        Fitted model (pre-sort); modified in-place and returned.
    scaler : StandardScaler
        Fitted scaler (API consistency with live inference).
    feature_names : list[str]
        Feature names matching model.means_ columns.

    Returns
    -------
    GaussianHMM
        Model with means_, _covars_, transmat_, startprob_ reordered.
    """
    rv_idx = feature_names.index(STATE_ORDER_FEATURE)
    order = np.argsort(model.means_[:, rv_idx])

    model.means_ = model.means_[order]
    # _covars_ for full covariance is (n_states, n_features, n_features)
    model._covars_ = model._covars_[order].copy()
    model.transmat_ = model.transmat_[np.ix_(order, order)].copy()
    model.startprob_ = model.startprob_[order].copy()

    log.info(
        "sort_states: permutation %s by %s mean (ascending)  →  "
        "realised_vol means: %s",
        order.tolist(),
        STATE_ORDER_FEATURE,
        [f"{model.means_[i, rv_idx]:.6f}" for i in range(model.n_components)],
    )

    # Sanity check 1: State 2 realised_vol must be >= 2x State 0
    rv_s0 = float(model.means_[0, rv_idx])
    rv_s2 = float(model.means_[2, rv_idx])
    ratio = rv_s2 / rv_s0 if rv_s0 > 0 else float("inf")
    if rv_s0 > 0 and ratio < _VOL_RATIO_MIN:
        log.warning(
            "sort_states: State 2 (Bear) realised_vol mean=%.6f is less than %.1fx "
            "State 0 (Bull) realised_vol mean=%.6f (ratio=%.2f). "
            "Bear state not well separated. Expected ratio 3–4x on SPY daily.",
            rv_s2, _VOL_RATIO_MIN, rv_s0, ratio,
        )
    else:
        log.info(
            "sort_states: realised_vol ratio State2/State0 = %.2f (>= %.1f — OK)",
            ratio, _VOL_RATIO_MIN,
        )

    # Sanity check 2: State 2 log_return mean must be negative
    lr_idx = feature_names.index("log_return")
    lr_s2 = float(model.means_[2, lr_idx])
    if lr_s2 >= 0.0:
        log.warning(
            "sort_states: State 2 (Bear) log_return mean=%.6f is non-negative. "
            "Bear markets must have negative mean returns — model may have "
            "mislabelled states.",
            lr_s2,
        )
    else:
        log.info(
            "sort_states: State 2 (Bear) log_return mean=%.6f < 0 (OK).", lr_s2
        )

    return model


# ---------------------------------------------------------------------------
# Bhattacharyya distance (full covariance Gaussian)
# ---------------------------------------------------------------------------

def _bhattacharyya_pair_full(
    mu_p: np.ndarray,
    cov_p: np.ndarray,
    mu_q: np.ndarray,
    cov_q: np.ndarray,
) -> float:
    """
    Bhattacharyya distance between two multivariate Gaussians with full covariance.

    BC(p,q) = 0.125 * (mu_p - mu_q)^T * Sigma_avg^-1 * (mu_p - mu_q)
             + 0.5 * log(det(Sigma_avg) / sqrt(det(Sigma_p) * det(Sigma_q)))
    where Sigma_avg = (Sigma_p + Sigma_q) / 2

    Parameters
    ----------
    mu_p, mu_q : np.ndarray  shape (n_features,)
    cov_p, cov_q : np.ndarray  shape (n_features, n_features)

    Returns
    -------
    float
        Bhattacharyya distance (non-negative).
    """
    sigma_avg = (cov_p + cov_q) / 2.0
    diff = mu_p - mu_q

    try:
        sigma_avg_inv = np.linalg.inv(sigma_avg)
        mahal_term = 0.125 * float(diff @ sigma_avg_inv @ diff)

        det_avg = float(np.linalg.det(sigma_avg))
        det_p = float(np.linalg.det(cov_p))
        det_q = float(np.linalg.det(cov_q))

        # Guard log of non-positive values from near-singular matrices
        denom = np.sqrt(max(det_p * det_q, 1e-300))
        det_ratio = max(det_avg, 1e-300) / denom
        log_term = 0.5 * float(np.log(det_ratio))

        return float(mahal_term + log_term)
    except np.linalg.LinAlgError:
        log.warning("_bhattacharyya_pair_full: singular matrix encountered; returning 0.0.")
        return 0.0


# ---------------------------------------------------------------------------
# Model Diagnostics
# ---------------------------------------------------------------------------

def diagnose_model(
    model: GaussianHMM,
    X_train: np.ndarray,
    X_holdout: np.ndarray,
    feature_names: list[str],
    scaler: StandardScaler | None = None,
) -> dict[str, Any]:
    """
    Compute and log comprehensive model diagnostics; return metrics dict.

    Diagnostics:
      1. Transition matrix — diagonals, implied daily state durations
      2. Bhattacharyya distances — pairwise state separation (full covariance)
      3. Log-likelihood — train vs holdout per bar, overfitting gap
      4. State occupation — fraction per state
      5. Per-state unscaled feature means table (Bull/Sideways/Bear)
      6. State 0 Bull positive return fraction
      7. State 2 Bear sanity checks (vol ratio, mean return sign)

    Parameters
    ----------
    model : GaussianHMM
        Fitted, state-sorted model.
    X_train : np.ndarray
        Scaled training features.
    X_holdout : np.ndarray
        Scaled holdout features.
    feature_names : list[str]
        Feature column names.
    scaler : StandardScaler | None
        Fitted scaler for inverse-transforming means to original scale.

    Returns
    -------
    dict
        All computed metrics, suitable for JSON serialisation.
    """
    metrics: dict[str, Any] = {}
    warnings_fired: list[str] = []
    n_states = model.n_components

    # ------------------------------------------------------------------ #
    # 1. Transition matrix
    # ------------------------------------------------------------------ #
    tm = model.transmat_
    log.info("=" * 65)
    log.info("TRANSITION MATRIX (%dx%d):", n_states, n_states)
    header = "         " + "  ".join(f"→ S{j}" for j in range(n_states))
    log.info(header)
    for i in range(n_states):
        log.info("  S%d:  %s", i, "  ".join(f"{tm[i, j]:.3f}" for j in range(n_states)))

    diag_vals: list[float] = []
    avg_durations: list[float] = []
    for i in range(n_states):
        p_ii = float(tm[i, i])
        diag_vals.append(p_ii)
        avg_dur_days = 1.0 / (1.0 - p_ii) if p_ii < 1.0 else float("inf")
        avg_durations.append(avg_dur_days)
        label = STATE_LABELS.get(i, f"State{i}")
        log.info(
            "  State %d (%s)  diagonal=%.3f  avg_duration=%.1f days",
            i, label, p_ii, avg_dur_days,
        )
        if p_ii < MIN_TRANSITION_DIAGONAL:
            msg = (
                f"State {i} ({label}) diagonal={p_ii:.3f} < "
                f"MIN_TRANSITION_DIAGONAL={MIN_TRANSITION_DIAGONAL} — state not "
                "persistent; model may be flickering."
            )
            log.warning(msg)
            warnings_fired.append(msg)

        # Per-state duration range checks (daily bars)
        if i == 0 and (avg_dur_days < _BULL_DURATION_MIN or avg_dur_days > _BULL_DURATION_MAX):
            msg = (
                f"State 0 (Bull) avg duration={avg_dur_days:.1f} days outside "
                f"expected [{_BULL_DURATION_MIN:.0f}, {_BULL_DURATION_MAX:.0f}] days."
            )
            log.warning(msg)
            warnings_fired.append(msg)
        if i == n_states - 1 and (avg_dur_days < _BEAR_DURATION_MIN or avg_dur_days > _BEAR_DURATION_MAX):
            msg = (
                f"State {n_states-1} (Bear) avg duration={avg_dur_days:.1f} days outside "
                f"expected [{_BEAR_DURATION_MIN:.0f}, {_BEAR_DURATION_MAX:.0f}] days."
            )
            log.warning(msg)
            warnings_fired.append(msg)

    metrics["transition_matrix"] = tm.tolist()
    metrics["transition_diagonal"] = diag_vals
    metrics["avg_durations_days"] = avg_durations

    # ------------------------------------------------------------------ #
    # 2. Bhattacharyya distances (full covariance formula)
    # ------------------------------------------------------------------ #
    log.info("-" * 65)
    log.info("BHATTACHARYYA DISTANCES (full covariance, general floor=%.1f):", BHATTACHARYYA_FLOOR)
    log.info("  S0↔S2 Bull↔Bear specific floor=%.1f", S0_S2_BD_FLOOR)
    bd_matrix: dict[str, float] = {}
    for i in range(n_states):
        for j in range(i + 1, n_states):
            bd = _bhattacharyya_pair_full(
                model.means_[i], model._covars_[i],
                model.means_[j], model._covars_[j],
            )
            key = f"S{i}_S{j}"
            bd_matrix[key] = bd
            label_i = STATE_LABELS.get(i, f"S{i}")
            label_j = STATE_LABELS.get(j, f"S{j}")
            log.info("  %s (%s↔%s): %.4f", key, label_i, label_j, bd)

            if bd < BHATTACHARYYA_FLOOR:
                msg = (
                    f"States {i} ({label_i}) and {j} ({label_j}): "
                    f"Bhattacharyya distance={bd:.4f} < BHATTACHARYYA_FLOOR="
                    f"{BHATTACHARYYA_FLOOR} — states not well separated."
                )
                log.warning(msg)
                warnings_fired.append(msg)

            if i == 0 and j == n_states - 1 and bd < S0_S2_BD_FLOOR:
                msg = (
                    f"S0↔S{j} (Bull↔Bear): Bhattacharyya distance={bd:.4f} "
                    f"< S0_S2_BD_FLOOR={S0_S2_BD_FLOOR} — fundamental bull/bear "
                    "separation not found. Expected > 3.0 on SPY daily over 10 years."
                )
                log.warning(msg)
                warnings_fired.append(msg)

    metrics["bhattacharyya_distances"] = bd_matrix

    # ------------------------------------------------------------------ #
    # 3. Log-likelihood
    # ------------------------------------------------------------------ #
    log.info("-" * 65)
    train_ll_total = float(model.score(X_train))
    train_ll_per_bar = train_ll_total / len(X_train)
    log.info("LOG-LIKELIHOOD:")
    log.info(
        "  Train   LL/bar : %.6f  (total=%.2f, n=%d)",
        train_ll_per_bar, train_ll_total, len(X_train),
    )

    holdout_ll_per_bar: float | None = None
    ll_gap: float | None = None

    if len(X_holdout) > 0:
        holdout_ll_total = float(model.score(X_holdout))
        holdout_ll_per_bar = holdout_ll_total / len(X_holdout)
        ll_gap = train_ll_per_bar - holdout_ll_per_bar
        log.info(
            "  Holdout LL/bar : %.6f  (total=%.2f, n=%d)",
            holdout_ll_per_bar, holdout_ll_total, len(X_holdout),
        )
        log.info("  Gap (train - holdout) : %.6f nats/bar", ll_gap)
        if ll_gap > _OVERFIT_LL_GAP:
            msg = (
                f"Holdout LL/bar={holdout_ll_per_bar:.4f} worse than "
                f"train LL/bar={train_ll_per_bar:.4f} (gap={ll_gap:.4f} > "
                f"{_OVERFIT_LL_GAP}) — possible overfitting."
            )
            log.warning(msg)
            warnings_fired.append(msg)
    else:
        log.info(
            "  Holdout LL : skipped — training on full dataset (TRAIN_RATIO=1.0)."
        )

    metrics["train_ll_per_bar"] = train_ll_per_bar
    metrics["holdout_ll_per_bar"] = holdout_ll_per_bar
    metrics["ll_gap"] = ll_gap

    # ------------------------------------------------------------------ #
    # 4. State occupation
    # ------------------------------------------------------------------ #
    log.info("-" * 65)
    log.info(
        "STATE OCCUPATION (training set, n=%d):\n"
        "  Expected approximate: Bull ~55–65%%  Sideways ~20–30%%  Bear ~10–15%%",
        len(X_train),
    )
    train_states = model.predict(X_train)
    occupation: list[float] = []
    for i in range(n_states):
        label = STATE_LABELS.get(i, f"State{i}")
        frac = float((train_states == i).mean())
        occupation.append(frac)
        log.info("  State %d (%s): %.3f  (%.1f%%)", i, label, frac, frac * 100)

        if frac < _MIN_STATE_OCCUPATION:
            msg = (
                f"State {i} ({label}) occupation={frac:.3f} < "
                f"{_MIN_STATE_OCCUPATION} — too few training examples."
            )
            log.warning(msg)
            warnings_fired.append(msg)
        if frac > _MAX_STATE_OCCUPATION:
            msg = (
                f"State {i} ({label}) occupation={frac:.3f} > "
                f"{_MAX_STATE_OCCUPATION} — dominant state; may have collapsed."
            )
            log.warning(msg)
            warnings_fired.append(msg)

    # Bear-specific occupation check
    bear_frac = occupation[n_states - 1]
    if bear_frac < _BEAR_MIN:
        msg = (
            f"State {n_states-1} (Bear) occupation={bear_frac:.3f} < "
            f"{_BEAR_MIN} — too few bear bars; emission poorly estimated."
        )
        log.warning(msg)
        warnings_fired.append(msg)
    elif bear_frac > _BEAR_MAX:
        msg = (
            f"State {n_states-1} (Bear) occupation={bear_frac:.3f} > "
            f"{_BEAR_MAX} — over-labelling normal bars as Bear."
        )
        log.warning(msg)
        warnings_fired.append(msg)

    metrics["state_occupation"] = occupation

    # ------------------------------------------------------------------ #
    # 5. Per-state unscaled feature means
    # ------------------------------------------------------------------ #
    log.info("-" * 65)
    log.info("PER-STATE FEATURE MEANS (unscaled):")
    means_unscaled = (
        scaler.inverse_transform(model.means_)
        if scaler is not None
        else model.means_.copy()
    )
    col_headers = [f"S{i} {STATE_LABELS.get(i, '')}" for i in range(n_states)]
    col_w = 16
    header_row = f"  {'Feature':<18}" + "".join(f"  {h:>{col_w}}" for h in col_headers)
    log.info(header_row)
    log.info("  " + "-" * (20 + n_states * (col_w + 2)))
    for fi, fname in enumerate(feature_names):
        row = f"  {fname:<18}" + "".join(
            f"  {means_unscaled[s, fi]:>{col_w}.6f}" for s in range(n_states)
        )
        log.info(row)

    metrics["state_means_unscaled"] = means_unscaled.tolist()

    # ------------------------------------------------------------------ #
    # 6. State 0 Bull positive return fraction
    # ------------------------------------------------------------------ #
    if "log_return" in feature_names:
        lr_idx = feature_names.index("log_return")
        bull_mask = train_states == 0
        n_bull = int(bull_mask.sum())
        if n_bull > 0:
            # X_train is scaled; > 0 still correctly identifies positive returns
            # relative to the scaled mean (which is 0 for StandardScaler)
            bull_lr = X_train[bull_mask, lr_idx]
            pos_frac = float((bull_lr > 0).mean())
            log.info("-" * 65)
            log.info(
                "BULL POSITIVE RETURN FRACTION (State 0, n=%d bars): %.1f%%",
                n_bull, pos_frac * 100,
            )
            if pos_frac < _BULL_POSITIVE_RETURN_FLOOR:
                msg = (
                    f"State 0 (Bull) positive return fraction={pos_frac:.3f} "
                    f"< {_BULL_POSITIVE_RETURN_FLOOR} — Bull state is not capturing "
                    "genuine uptrends."
                )
                log.warning(msg)
                warnings_fired.append(msg)
            metrics["bull_positive_return_frac"] = pos_frac

    metrics["warnings_fired"] = warnings_fired
    log.info("=" * 65)
    log.info("diagnose_model complete: %d warning(s) fired.", len(warnings_fired))
    return metrics


# ---------------------------------------------------------------------------
# BIC / AIC Comparison
# ---------------------------------------------------------------------------

def compare_n_states(
    X_train: np.ndarray,
    X_holdout: np.ndarray,
    n_states_list: list[int] | None = None,
) -> dict[int, dict[str, float]]:
    """
    Compare 2, 3, and 4 states via BIC and AIC evaluated on the holdout set.

    For full covariance HMM with n_features features:
      n_params = n_states^2 + n_states*n_features + n_states*n_features*(n_features+1)//2 - 1

    Logs a WARNING if:
      - 2-state BIC is within _BIC_WARN_DELTA (50 pts) of 3-state → Sideways
        state may not add meaningful information
      - 4-state BIC is more than _BIC_4STATE_WARN_DELTA (100 pts) better than
        3-state → data still wants more granularity

    The literature consistently finds 3 states optimal for SPY daily data.

    Parameters
    ----------
    X_train, X_holdout : np.ndarray
        Scaled features.
    n_states_list : list[int] | None
        State counts to compare. Defaults to [2, 3, 4].

    Returns
    -------
    dict[int, dict[str, float]]
        Mapping n_states → {'ll_holdout_per_bar', 'bic', 'aic', 'n_params'}.
    """
    if n_states_list is None:
        n_states_list = [2, 3, 4]

    if len(X_holdout) == 0:
        log.info(
            "compare_n_states: no holdout data available (TRAIN_RATIO=1.0) — "
            "BIC/AIC comparison skipped."
        )
        return {}

    n_features = X_train.shape[1]
    n_samples = len(X_holdout)
    results: dict[int, dict[str, float]] = {}

    log.info("=" * 65)
    log.info("BIC/AIC COMPARISON: n_states in %s  (holdout n=%d)", n_states_list, n_samples)

    for ns in n_states_list:
        best_m: GaussianHMM | None = None
        best_ll_train = -np.inf
        for _ in range(N_INIT):
            m = GaussianHMM(
                n_components=ns,
                covariance_type=COVARIANCE_TYPE,
                n_iter=N_ITER,
                tol=TOL,
            )
            m.fit(X_train)
            ll_t = float(m.score(X_train))
            if ll_t > best_ll_train:
                best_ll_train = ll_t
                best_m = m

        assert best_m is not None
        ll_holdout_total = float(best_m.score(X_holdout))
        ll_holdout_per_bar = ll_holdout_total / n_samples

        # n_params for full covariance HMM
        cov_params_per_state = n_features * (n_features + 1) // 2
        n_params = ns ** 2 + ns * n_features + ns * cov_params_per_state - 1

        bic = -2.0 * ll_holdout_total + n_params * np.log(n_samples)
        aic = -2.0 * ll_holdout_total + 2.0 * n_params

        results[ns] = {
            "ll_holdout_per_bar": ll_holdout_per_bar,
            "ll_holdout_total": ll_holdout_total,
            "n_params": float(n_params),
            "bic": bic,
            "aic": aic,
        }
        log.info(
            "  n_states=%d  n_params=%3d  holdout_ll/bar=%.6f  BIC=%.2f  AIC=%.2f",
            ns, n_params, ll_holdout_per_bar, bic, aic,
        )

    log.info("-" * 65)
    log.info("  %-12s  %-10s  %-14s  %-14s", "n_states", "n_params", "BIC (holdout)", "AIC (holdout)")
    log.info("  " + "-" * 54)
    for ns in sorted(results):
        r = results[ns]
        marker = " ← configured" if ns == N_STATES else ""
        log.info(
            "  %-12d  %-10d  %-14.2f  %-14.2f%s",
            ns, int(r["n_params"]), r["bic"], r["aic"], marker,
        )

    best_bic_ns = min(results, key=lambda k: results[k]["bic"])
    log.info("  BIC-optimal n_states: %d", best_bic_ns)

    # Warn if 2-state BIC is close to 3-state
    if 2 in results and 3 in results:
        delta_2 = results[3]["bic"] - results[2]["bic"]
        if abs(delta_2) < _BIC_WARN_DELTA:
            log.warning(
                "compare_n_states: 2-state BIC is within %.1f pts of 3-state "
                "(delta=%.2f) — Sideways state may not add meaningful information.",
                _BIC_WARN_DELTA,
                delta_2,
            )
        else:
            log.info(
                "compare_n_states: 3-state BIC advantage over 2-state = %.2f pts "
                "(>= %.0f threshold — Sideways state is well supported).",
                -delta_2,
                _BIC_WARN_DELTA,
            )

    # Warn if 4-state BIC is much better than 3-state
    if 4 in results and N_STATES == 3:
        delta_4 = results[3]["bic"] - results[4]["bic"]
        if delta_4 > _BIC_4STATE_WARN_DELTA:
            log.warning(
                "compare_n_states: 4-state BIC is %.2f pts better than 3-state "
                "(delta=%.2f > %.0f) — data wants more granularity. "
                "Proceeding with 3 states for interpretability.",
                delta_4, delta_4, _BIC_4STATE_WARN_DELTA,
            )
        else:
            log.info(
                "compare_n_states: 4-state BIC advantage over 3-state = %.2f pts "
                "(< %.0f — 3-state choice is well supported).",
                max(delta_4, 0.0), _BIC_4STATE_WARN_DELTA,
            )

    return results


# ---------------------------------------------------------------------------
# Model Persistence
# ---------------------------------------------------------------------------

def save_model(
    model: GaussianHMM,
    scaler: StandardScaler,
    diagnostics: dict[str, Any],
    feature_names: list[str],
    fit_date: str | None = None,
    n_train: int = 0,
    n_holdout: int = 0,
) -> Path:
    """
    Save a versioned model bundle to MODEL_REGISTRY_PATH / YYYY-MM-DD /.

    Files written:
      hmm_model.pkl           — fitted, state-sorted GaussianHMM
      scaler.pkl              — fitted StandardScaler (required for inference)
      metadata.json           — config, diagnostics, warnings
      state_means_unscaled.csv — per-state feature means in original scale

    Updates MODEL_REGISTRY_PATH / latest.txt with the save directory path
    (Windows-compatible symlink alternative).

    Returns
    -------
    Path
        Directory where the bundle was saved.
    """
    if fit_date is None:
        fit_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    save_dir = MODEL_REGISTRY_PATH / fit_date
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / "hmm_model.pkl", "wb") as fh:
        pickle.dump(model, fh)

    with open(save_dir / "scaler.pkl", "wb") as fh:
        pickle.dump(scaler, fh)

    metadata: dict[str, Any] = {
        "fit_date": fit_date,
        "ticker": "SPY",
        "n_states": model.n_components,
        "covariance_type": COVARIANCE_TYPE,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "training_bar_count": n_train,
        "holdout_bar_count": n_holdout,
        "train_ll_per_bar": diagnostics.get("train_ll_per_bar"),
        "holdout_ll_per_bar": diagnostics.get("holdout_ll_per_bar"),
        "state_occupation": diagnostics.get("state_occupation"),
        "transition_diagonal": diagnostics.get("transition_diagonal"),
        "avg_durations_days": diagnostics.get("avg_durations_days"),
        "bhattacharyya_distances": diagnostics.get("bhattacharyya_distances"),
        "bull_positive_return_frac": diagnostics.get("bull_positive_return_frac"),
        "warnings_fired": diagnostics.get("warnings_fired", []),
    }
    with open(save_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    means_unscaled = diagnostics.get("state_means_unscaled")
    if means_unscaled is not None:
        means_df = pd.DataFrame(
            means_unscaled,
            columns=feature_names,
            index=[f"State_{i}_{STATE_LABELS.get(i, '')}" for i in range(model.n_components)],
        )
        means_df.to_csv(save_dir / "state_means_unscaled.csv")

    (MODEL_REGISTRY_PATH / "latest.txt").write_text(str(save_dir), encoding="utf-8")

    log.info("save_model: bundle saved → %s", save_dir)
    return save_dir


def load_latest_model() -> dict[str, Any]:
    """
    Load the most recent model bundle from the registry.

    Reads MODEL_REGISTRY_PATH/latest.txt to locate the save directory,
    then loads hmm_model.pkl, scaler.pkl, and metadata.json.

    Returns
    -------
    dict with keys: 'model', 'scaler', 'feature_names', 'metadata'
    """
    latest_txt = MODEL_REGISTRY_PATH / "latest.txt"
    if not latest_txt.exists():
        raise FileNotFoundError(
            f"No latest.txt at {latest_txt}. Run the training pipeline first."
        )

    save_dir = Path(latest_txt.read_text(encoding="utf-8").strip())
    if not save_dir.is_dir():
        raise FileNotFoundError(f"Registry directory not found: {save_dir}")

    with open(save_dir / "hmm_model.pkl", "rb") as fh:
        model: GaussianHMM = pickle.load(fh)

    with open(save_dir / "scaler.pkl", "rb") as fh:
        scaler: StandardScaler = pickle.load(fh)

    with open(save_dir / "metadata.json", encoding="utf-8") as fh:
        metadata: dict[str, Any] = json.load(fh)

    feature_names: list[str] = metadata.get("feature_names", FEATURE_COLS)
    log.info("load_latest_model: loaded from %s", save_dir)
    return {"model": model, "scaler": scaler, "feature_names": feature_names, "metadata": metadata}


# ---------------------------------------------------------------------------
# Training Orchestrator
# ---------------------------------------------------------------------------

def run_training_pipeline() -> None:
    """
    Orchestrate the full SPY HMM training flow.

    Steps:
      1. Load spy_features.parquet
      2. Chronological 80/20 train-holdout split
      3. Fit StandardScaler on train only, transform both splits
      4. Fit GaussianHMM with N_INIT restarts, keep best log-likelihood
      5. Sort states by realised_vol mean ascending (Bull → Sideways → Bear)
      6. Run full diagnostics
      7. Compare BIC/AIC for 2, 3, 4 states
      8. Save versioned bundle to model/registry/YYYY-MM-DD/
    """
    log.info("=" * 70)
    log.info("SPY Daily Regime Classifier — HMM Training Pipeline")
    log.info("=" * 70)

    df = pd.read_parquet(FEATURES_PARQUET)
    log.info("Loaded %d bars from %s", len(df), FEATURES_PARQUET)

    n_train = int(len(df) * TRAIN_RATIO)
    if TRAIN_RATIO >= 1.0:
        log.info(
            "Training on full dataset — no holdout reserved.  "
            "n_train=%d  (%s → %s)",
            len(df),
            df.index[0].date(),
            df.index[-1].date(),
        )
    else:
        train_df = df.iloc[:n_train]
        holdout_df = df.iloc[n_train:]
        log.info(
            "Split: train=%d  (%s → %s)  holdout=%d  (%s → %s)",
            len(train_df),
            train_df.index[0].date(),
            train_df.index[-1].date(),
            len(holdout_df),
            holdout_df.index[0].date(),
            holdout_df.index[-1].date(),
        )

    X_train, X_holdout, scaler = scale_features(df)
    model = fit_hmm(X_train)
    model = sort_states(model, scaler, FEATURE_COLS)

    diagnostics = diagnose_model(model, X_train, X_holdout, FEATURE_COLS, scaler=scaler)

    compare_n_states(X_train, X_holdout)

    save_dir = save_model(
        model, scaler, diagnostics, FEATURE_COLS,
        n_train=len(X_train),
        n_holdout=len(X_holdout),
    )

    holdout_ll_str = (
        f"{diagnostics['holdout_ll_per_bar']:.6f}"
        if diagnostics.get("holdout_ll_per_bar") is not None
        else "N/A (full dataset)"
    )
    log.info("=" * 70)
    log.info("Training pipeline complete.")
    log.info("Registry: %s", save_dir)
    log.info(
        "train_ll/bar=%.6f  holdout_ll/bar=%s  occupation=%s  warnings=%d",
        diagnostics["train_ll_per_bar"],
        holdout_ll_str,
        [f"{v:.1%}" for v in diagnostics["state_occupation"]],
        len(diagnostics.get("warnings_fired", [])),
    )


if __name__ == "__main__":
    run_training_pipeline()
