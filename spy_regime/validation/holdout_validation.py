"""
spy_regime/validation/holdout_validation.py
--------------------------------------------
Out-of-sample validation for the SPY Daily Regime Classifier.

Tests whether the HMM regime labels, applied to the 20% holdout period
the model never saw during training, have genuine predictive content.

Run standalone:
    python spy_regime/validation/holdout_validation.py
"""

import io
import logging
import os
import sys
from pathlib import Path
from typing import Any

# Force UTF-8 stdout on Windows (cp1252 does not support box-drawing characters).
if os.environ.get("PYTHONUTF8") != "1" and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    import subprocess
    result = subprocess.run([sys.executable] + sys.argv, env={**os.environ, "PYTHONUTF8": "1"})
    sys.exit(result.returncode)

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    FEATURES_PARQUET,
    OUTPUT_PATH,
    STATE_LABELS,
    TIMEZONE,
    TRAIN_RATIO,
)
from model.train import FEATURE_COLS, load_latest_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

_AMBIGUITY_THRESHOLD: float = 0.6
_DURATION_STABILITY_THRESHOLD: float = 0.50  # within ±50% of training duration


# ---------------------------------------------------------------------------
# 1. Load holdout data
# ---------------------------------------------------------------------------

def load_holdout_data() -> pd.DataFrame:
    """
    Load spy_features.parquet and return only the last (1 − TRAIN_RATIO) fraction.

    Uses the same chronological 80/20 split as training — the first TRAIN_RATIO
    fraction of bars were used for fitting and scaling; these holdout bars were
    never seen by the model or scaler during training.

    Returns
    -------
    pd.DataFrame
        Holdout feature DataFrame with the same columns as spy_features.parquet.
    """
    df = pd.read_parquet(FEATURES_PARQUET)
    n_train = int(len(df) * TRAIN_RATIO)
    holdout = df.iloc[n_train:].copy()

    log.info(
        "Holdout period: %s → %s  (%d bars, %.0f%% of %d total).",
        holdout.index[0].tz_convert(TIMEZONE).date(),
        holdout.index[-1].tz_convert(TIMEZONE).date(),
        len(holdout),
        (1 - TRAIN_RATIO) * 100,
        len(df),
    )
    return holdout


# ---------------------------------------------------------------------------
# 2. Label holdout
# ---------------------------------------------------------------------------

def label_holdout(model: Any, scaler: Any, holdout_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the trained model to the holdout bars without refitting the scaler.

    Transforms holdout features using the training scaler only, then runs
    model.predict() and model.predict_proba() to generate regime labels.

    Columns added:
      regime, regime_label, prob_bull, prob_sideways, prob_bear,
      max_prob, is_ambiguous

    Parameters
    ----------
    model : GaussianHMM
        Fitted, state-sorted model from the registry.
    scaler : StandardScaler
        Fitted on training data — never re-fitted here.
    holdout_df : pd.DataFrame
        Feature DataFrame (must contain FEATURE_COLS).

    Returns
    -------
    pd.DataFrame
        Holdout DataFrame with all regime columns added.
    """
    df = holdout_df.copy()
    X = scaler.transform(df[FEATURE_COLS].values)

    hard_labels = model.predict(X)
    soft_probs = model.predict_proba(X)

    df["regime"] = hard_labels
    df["regime_label"] = [STATE_LABELS[int(r)] for r in hard_labels]
    df["prob_bull"] = soft_probs[:, 0]
    df["prob_sideways"] = soft_probs[:, 1]
    df["prob_bear"] = soft_probs[:, 2]
    df["max_prob"] = soft_probs.max(axis=1)
    df["is_ambiguous"] = df["max_prob"] < _AMBIGUITY_THRESHOLD

    n_ambiguous = int(df["is_ambiguous"].sum())
    log.info(
        "label_holdout: %d bars labelled  |  %d ambiguous (%.1f%%).",
        len(df), n_ambiguous, n_ambiguous / len(df) * 100,
    )
    return df


# ---------------------------------------------------------------------------
# 3. Forward return test
# ---------------------------------------------------------------------------

def test_forward_returns(df: pd.DataFrame) -> tuple[bool, bool, bool]:
    """
    Compute 1, 5, and 20-day forward returns and test whether regime labels
    have genuine directional predictive content on holdout data.

    Forward return formulas (applied in-place to df):
      fwd_1d  = log_return.shift(-1)
      fwd_5d  = log_return.rolling(5).sum().shift(-5)
      fwd_20d = log_return.rolling(20).sum().shift(-20)

    Tests:
      - Bull mean fwd return > unconditional base rate at ALL three horizons
      - Bear mean fwd return < unconditional base rate at ALL three horizons
      - Sideways mean fwd return between Bull and Bear at ALL three horizons

    Parameters
    ----------
    df : pd.DataFrame
        Labelled holdout DataFrame. Forward return columns are added in-place.

    Returns
    -------
    tuple[bool, bool, bool]
        (bull_pass, bear_pass, sideways_pass)
    """
    df["fwd_1d"]  = df["log_return"].shift(-1)
    df["fwd_5d"]  = df["log_return"].rolling(5).sum().shift(-5)
    df["fwd_20d"] = df["log_return"].rolling(20).sum().shift(-20)

    horizons: list[tuple[str, str]] = [
        ("1-day",  "fwd_1d"),
        ("5-day",  "fwd_5d"),
        ("20-day", "fwd_20d"),
    ]

    base: dict[str, float] = {col: float(df[col].mean()) for _, col in horizons}

    state_means: dict[str, dict[str, float]] = {lbl: {} for lbl in ["Bull", "Sideways", "Bear"]}
    for lbl in ["Bull", "Sideways", "Bear"]:
        mask = df["regime_label"] == lbl
        for h_name, col in horizons:
            vals = df.loc[mask, col].dropna()
            state_means[lbl][h_name] = float(vals.mean()) if len(vals) > 0 else float("nan")

    def _pct(v: float) -> str:
        return f"{v * 100:+.2f}%" if not np.isnan(v) else "  NaN  "

    hr = "─" * 65
    print()
    print("Forward Return Analysis (Holdout Period)")
    print(hr)
    print(f"{'Horizon':<10}  {'Bull mean':>11}  {'Sideways mean':>13}  {'Bear mean':>10}  {'Base rate':>10}")
    print(hr)
    for h_name, col in horizons:
        br   = base[col]
        bull = state_means["Bull"][h_name]
        sw   = state_means["Sideways"][h_name]
        bear = state_means["Bear"][h_name]
        print(f"{h_name:<10}  {_pct(bull):>11}  {_pct(sw):>13}  {_pct(bear):>10}  {_pct(br):>10}")
    print(hr)
    print()

    bull_pass = all(
        state_means["Bull"][h] > base[c]
        for h, c in horizons
        if not np.isnan(state_means["Bull"][h])
    )
    bear_pass = all(
        state_means["Bear"][h] < base[c]
        for h, c in horizons
        if not np.isnan(state_means["Bear"][h])
    )
    sideways_pass = all(
        state_means["Bear"][h] <= state_means["Sideways"][h] <= state_means["Bull"][h]
        for h, _ in horizons
        if not any(
            np.isnan(state_means[lbl][h])
            for lbl in ["Bull", "Sideways", "Bear"]
        )
    )

    log.info("Bull fwd returns > base rate at all horizons:    %s", "PASS" if bull_pass else "FAIL")
    log.info("Bear fwd returns < base rate at all horizons:    %s", "PASS" if bear_pass else "FAIL")
    log.info("Sideways fwd returns between Bull and Bear:      %s", "PASS" if sideways_pass else "FAIL")

    return bull_pass, bear_pass, sideways_pass


# ---------------------------------------------------------------------------
# 4. Volatility by regime
# ---------------------------------------------------------------------------

def test_volatility_by_regime(df: pd.DataFrame) -> bool:
    """
    Compute mean realised_vol per state in the holdout and verify monotonicity.

    Expected ordering (ascending): Bull < Sideways < Bear.
    The model was trained to separate regimes primarily by realised volatility;
    if the holdout violates this ordering the learned structure does not generalise.

    Parameters
    ----------
    df : pd.DataFrame
        Labelled holdout DataFrame with realised_vol and regime_label.

    Returns
    -------
    bool
        True if realised_vol mean is strictly monotonically increasing
        Bull → Sideways → Bear.
    """
    rv_means: dict[str, float] = {}
    for lbl in ["Bull", "Sideways", "Bear"]:
        mask = df["regime_label"] == lbl
        vals = df.loc[mask, "realised_vol"]
        rv_means[lbl] = float(vals.mean()) if len(vals) > 0 else float("nan")

    hr = "─" * 55
    print()
    print("Realised Volatility by Regime (Holdout Period)")
    print(hr)
    print(f"{'State':<12}  {'Mean RV (daily)':>16}  {'Annualised':>12}")
    print(hr)
    for lbl in ["Bull", "Sideways", "Bear"]:
        rv = rv_means[lbl]
        if np.isnan(rv):
            print(f"{lbl:<12}  {'NaN':>16}  {'NaN':>12}")
        else:
            ann = rv * np.sqrt(252) * 100
            print(f"{lbl:<12}  {rv * 100:>15.4f}%  {ann:>11.1f}%")
    print(hr)
    print()

    monotonic = (
        not any(np.isnan(rv_means[lbl]) for lbl in ["Bull", "Sideways", "Bear"])
        and rv_means["Bull"] < rv_means["Sideways"] < rv_means["Bear"]
    )
    log.info(
        "Volatility monotonically increasing Bull→Sideways→Bear: %s",
        "PASS" if monotonic else "FAIL",
    )
    return monotonic


# ---------------------------------------------------------------------------
# 5. Regime transition analysis
# ---------------------------------------------------------------------------

def test_regime_transitions(df: pd.DataFrame) -> tuple[int, float]:
    """
    Analyse price behaviour in the 10 bars following every Bull-to-Sideways
    transition in the holdout.

    A transition is detected at bar i when:
      regime_label[i] == "Sideways"  and  regime_label[i-1] == "Bull"

    Reports:
      - Number of transitions detected
      - Mean cumulative log return over next 1, 5, and 10 bars
      - Fraction of transitions where cumulative return over next 10 bars < 0
        (i.e. price was lower 10 bars after the transition)

    If price is lower 10 bars later more than 50% of the time the transition
    signal has genuine protective value for an exit-on-regime-change strategy.

    Parameters
    ----------
    df : pd.DataFrame
        Labelled holdout DataFrame with regime_label and log_return.

    Returns
    -------
    tuple[int, float]
        (n_transitions, pct_lower_10d)
        pct_lower_10d is the fraction of transitions where price was lower
        10 bars later (0.0–1.0). Returns (0, 0.0) if no transitions found.
    """
    labels = df["regime_label"].values
    log_rets = df["log_return"].values

    transition_indices: list[int] = []
    for i in range(1, len(labels)):
        if labels[i] == "Sideways" and labels[i - 1] == "Bull":
            transition_indices.append(i)

    n = len(transition_indices)

    print()
    print("Bull-to-Sideways Transition Analysis (Holdout Period)")
    print(f"Transitions detected: {n}")

    if n == 0:
        print("  No Bull-to-Sideways transitions detected in holdout period.")
        print()
        log.info("Bull-to-Sideways transitions detected: 0 — transition test N/A.")
        return 0, 0.0

    cum_1d: list[float] = []
    cum_5d: list[float] = []
    cum_10d: list[float] = []
    lower_10d: list[bool] = []

    for idx in transition_indices:
        if idx + 1 < len(log_rets):
            cum_1d.append(float(np.sum(log_rets[idx + 1 : idx + 2])))
        if idx + 5 < len(log_rets):
            cum_5d.append(float(np.sum(log_rets[idx + 1 : idx + 6])))
        if idx + 10 < len(log_rets):
            r10 = float(np.sum(log_rets[idx + 1 : idx + 11]))
            cum_10d.append(r10)
            lower_10d.append(r10 < 0.0)

    def _pct(vals: list[float]) -> str:
        if not vals:
            return "N/A"
        return f"{float(np.mean(vals)) * 100:+.2f}%"

    hr = "─" * 55
    print(hr)
    print(f"  Mean cumul. return next  1 bar : {_pct(cum_1d)}")
    print(f"  Mean cumul. return next  5 bars: {_pct(cum_5d)}")
    print(f"  Mean cumul. return next 10 bars: {_pct(cum_10d)}")

    pct_lower = float(np.mean(lower_10d)) if lower_10d else float("nan")
    n_lower = len(lower_10d)
    if not np.isnan(pct_lower):
        print(
            f"  Fraction lower 10 bars later   : "
            f"{pct_lower * 100:.1f}%  ({int(pct_lower * n_lower)}/{n_lower} transitions)"
        )
    print(hr)
    print()

    if not np.isnan(pct_lower):
        verdict = "PASS — protective value" if pct_lower > 0.5 else "FAIL — no reliable protection"
        log.info(
            "Bull-to-Sideways: price lower 10 bars later %.1f%% of time → %s.",
            pct_lower * 100, verdict,
        )

    return n, (float(pct_lower) if not np.isnan(pct_lower) else 0.0)


# ---------------------------------------------------------------------------
# 6. Regime duration OOS
# ---------------------------------------------------------------------------

def _compute_avg_run_lengths(df: pd.DataFrame) -> dict[str, float]:
    """Return mean consecutive run length per regime label."""
    durations: dict[str, float] = {}
    labels = df["regime_label"].values
    for lbl in ["Bull", "Sideways", "Bear"]:
        runs: list[int] = []
        current = 0
        for val in labels:
            if val == lbl:
                current += 1
            else:
                if current > 0:
                    runs.append(current)
                    current = 0
        if current > 0:
            runs.append(current)
        durations[lbl] = float(np.mean(runs)) if runs else 0.0
    return durations


def test_regime_duration_oos(
    df: pd.DataFrame,
    train_durations: dict[str, float],
) -> bool:
    """
    Compare empirical holdout regime durations against training-derived durations.

    Stable is defined as holdout duration within ±50% of the training value.
    Outside that band a WARNING is logged and the function returns False.

    Parameters
    ----------
    df : pd.DataFrame
        Labelled holdout DataFrame.
    train_durations : dict[str, float]
        Training avg durations keyed by state label: "Bull", "Sideways", "Bear".
        Typically sourced from metadata["avg_durations_days"] in the model bundle.

    Returns
    -------
    bool
        True if all three states' durations are within ±50% of training values.
    """
    holdout_durations = _compute_avg_run_lengths(df)

    hr = "─" * 65
    print()
    print("Regime Duration Comparison")
    print(hr)
    print(
        f"{'State':<12}  {'Train avg (days)':>17}  {'Holdout avg (days)':>19}  {'Stable?':>8}"
    )
    print(hr)

    all_stable = True
    for lbl in ["Bull", "Sideways", "Bear"]:
        train_d   = train_durations.get(lbl, float("nan"))
        holdout_d = holdout_durations.get(lbl, 0.0)

        if np.isnan(train_d) or train_d == 0.0:
            stable = False
        else:
            ratio = holdout_d / train_d
            stable = (1 - _DURATION_STABILITY_THRESHOLD) <= ratio <= (1 + _DURATION_STABILITY_THRESHOLD)

        if not stable:
            all_stable = False
            log.warning(
                "Regime duration '%s': train=%.1f d  holdout=%.1f d "
                "— outside ±%.0f%% stability band.",
                lbl, train_d, holdout_d, _DURATION_STABILITY_THRESHOLD * 100,
            )

        print(
            f"{lbl:<12}  {train_d:>17.1f}  {holdout_d:>19.1f}  {'YES' if stable else 'NO':>8}"
        )

    print(hr)
    print()
    log.info("Regime durations stable OOS: %s", "PASS" if all_stable else "FAIL")
    return all_stable


# ---------------------------------------------------------------------------
# 7. Holdout summary
# ---------------------------------------------------------------------------

def compute_holdout_summary(
    df: pd.DataFrame,
    bull_pass: bool,
    bear_pass: bool,
    sideways_pass: bool,
    vol_monotonic: bool,
    n_transitions: int,
    pct_lower_10d: float,
    duration_stable: bool,
) -> None:
    """
    Print the final holdout validation summary table.

    Six scored tests:
      1. Bull forward returns > base rate
      2. Bear forward returns < base rate
      3. Sideways between Bull and Bear
      4. Vol monotonically increasing Bull → Sideways → Bear
      5. Bull-to-Sideways: price lower 10 bars later > 50%  (N/A if 0 transitions)
      6. Regime durations stable OOS

    Parameters
    ----------
    df : pd.DataFrame
        Labelled holdout DataFrame (used for date range, bar count, ambiguity).
    bull_pass, bear_pass, sideways_pass : bool
    vol_monotonic : bool
    n_transitions : int
    pct_lower_10d : float
    duration_stable : bool
    """
    start_date = df.index[0].tz_convert(TIMEZONE).date()
    end_date   = df.index[-1].tz_convert(TIMEZONE).date()
    n_bars     = len(df)
    ambig_frac = float(df["is_ambiguous"].mean()) * 100

    def _p(result: bool) -> str:
        return "PASS" if result else "FAIL"

    # Transition test: only scoreable when transitions were detected
    transition_pass: bool | None = None
    if n_transitions > 0:
        transition_pass = pct_lower_10d > 0.5

    scored_tests = [bull_pass, bear_pass, sideways_pass, vol_monotonic, duration_stable]
    if transition_pass is not None:
        scored_tests.append(transition_pass)
    n_pass = sum(scored_tests)
    n_total = len(scored_tests)

    W = 55
    eq = "═" * W
    dash = "─" * W

    print()
    print(eq)
    print(f"{'HOLDOUT VALIDATION SUMMARY':^{W}}")
    print(f"{'Period: ' + str(start_date) + '  →  ' + str(end_date):^{W}}")
    print(f"{'Bars tested: ' + str(n_bars):^{W}}")
    print(eq)
    print(f" {'Test':<42}  {'Result':>8}")
    print(dash)
    print(f" {'Bull forward returns > base rate':<42}  {_p(bull_pass):>8}")
    print(f" {'Bear forward returns < base rate':<42}  {_p(bear_pass):>8}")
    print(f" {'Sideways between Bull and Bear':<42}  {_p(sideways_pass):>8}")
    print(f" {'Vol monotonically increasing':<42}  {_p(vol_monotonic):>8}")

    if n_transitions > 0:
        trans_str   = f"{n_transitions} found"
        lower_str   = f"{pct_lower_10d * 100:.1f}% lower 10d"
        trans_pass_str = _p(transition_pass)
        print(f" {'Bull-to-Sideways transitions':<42}  {trans_str:>8}")
        print(f"   {'  price lower 10 bars later':<40}  {lower_str:>8}  {trans_pass_str}")
    else:
        print(f" {'Bull-to-Sideways transitions':<42}  {'N/A':>8}")

    print(f" {'Regime durations stable OOS':<42}  {_p(duration_stable):>8}")
    print(f" {'Ambiguity fraction':<42}  {ambig_frac:>7.1f}%")
    print(dash)
    print(f" Overall: {n_pass}/{n_total} tests passed")
    print(eq)
    print()


# ---------------------------------------------------------------------------
# 8. Orchestrator
# ---------------------------------------------------------------------------

def run_holdout_validation() -> None:
    """
    Orchestrate the full holdout validation pipeline.

    Steps:
      1. Load latest model bundle from registry
      2. Load holdout data (last 20% of spy_features.parquet)
      3. Label holdout bars — scaler never re-fitted
      4. test_forward_returns — directional predictive content
      5. test_volatility_by_regime — vol monotonicity OOS
      6. test_regime_transitions — Bull-to-Sideways protective value
      7. test_regime_duration_oos — regime persistence generalisation
      8. compute_holdout_summary — final scorecard
      9. Save labelled holdout to spy_regime/output/holdout_labels.parquet
    """
    if TRAIN_RATIO >= 1.0:
        print(
            "TRAIN_RATIO is 1.0 — no holdout data available. "
            "Holdout validation skipped."
        )
        return

    sep = "=" * 61

    print()
    print(sep)
    print("  SPY Daily Regime Classifier — Holdout Validation")
    print(sep)

    # Load model bundle
    bundle = load_latest_model()
    model    = bundle["model"]
    scaler   = bundle["scaler"]
    metadata = bundle["metadata"]

    # Extract training-set implied durations from metadata
    dur_list: list[float] | None = metadata.get("avg_durations_days")
    if dur_list and len(dur_list) == 3:
        train_durations = {
            "Bull":     dur_list[0],
            "Sideways": dur_list[1],
            "Bear":     dur_list[2],
        }
    else:
        train_durations = {"Bull": float("nan"), "Sideways": float("nan"), "Bear": float("nan")}
        log.warning("Training durations not found in metadata — duration stability test will FAIL.")

    # 1. Load holdout
    print()
    print("─── 1. Loading holdout data ──────────────────────────────────")
    holdout_df = load_holdout_data()

    # 2. Label
    print()
    print("─── 2. Labelling holdout bars ────────────────────────────────")
    labelled = label_holdout(model, scaler, holdout_df)

    # 3. Forward returns
    print()
    print("─── 3. Forward Return Analysis ───────────────────────────────")
    bull_pass, bear_pass, sideways_pass = test_forward_returns(labelled)

    # 4. Volatility
    print()
    print("─── 4. Volatility by Regime ──────────────────────────────────")
    vol_monotonic = test_volatility_by_regime(labelled)

    # 5. Transitions
    print()
    print("─── 5. Bull-to-Sideways Transition Analysis ──────────────────")
    n_transitions, pct_lower_10d = test_regime_transitions(labelled)

    # 6. Duration OOS
    print()
    print("─── 6. Regime Duration OOS ───────────────────────────────────")
    duration_stable = test_regime_duration_oos(labelled, train_durations)

    # 7. Summary
    print()
    print("─── 7. Final Summary ─────────────────────────────────────────")
    compute_holdout_summary(
        labelled,
        bull_pass=bull_pass,
        bear_pass=bear_pass,
        sideways_pass=sideways_pass,
        vol_monotonic=vol_monotonic,
        n_transitions=n_transitions,
        pct_lower_10d=pct_lower_10d,
        duration_stable=duration_stable,
    )

    # 8. Save labelled holdout
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_PATH / "holdout_labels.parquet"
    labelled.to_parquet(out_path)
    log.info("Holdout labels saved → %s  (%d rows).", out_path, len(labelled))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_holdout_validation()
