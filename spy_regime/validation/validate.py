"""
SPY Daily Regime Classifier — Validation and Output Pipeline.

Loads the latest trained model, generates regime labels for the full
feature history, computes per-state statistics, exports the labelled
DataFrame to Parquet, and generates a Pine Script validation indicator.

The exported regime_labels.parquet is the primary output this module
produces for downstream strategies.

Run standalone:
    python validation/validate.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    FEATURES_PARQUET,
    OUTPUT_PATH,
    REGIME_COLORS,
    STATE_LABELS,
    TIMEZONE,
)
from model.train import FEATURE_COLS, load_latest_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# Soft probability threshold — above this the bar is considered unambiguous
AMBIGUITY_THRESHOLD: float = 0.6
AMBIGUITY_WARN_FRACTION: float = 0.15


# ---------------------------------------------------------------------------
# 1. Generate regime labels
# ---------------------------------------------------------------------------

def generate_regime_labels(model, X_scaled: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """
    Run model.predict() and model.predict_proba() to add regime columns.

    Columns added to df:
      regime         — integer hard label (0=Bull, 1=Sideways, 2=Bear)
      regime_label   — string label ("Bull", "Sideways", "Bear")
      prob_bull      — posterior probability of State 0
      prob_sideways  — posterior probability of State 1
      prob_bear      — posterior probability of State 2
      max_prob       — max posterior probability across states
      is_ambiguous   — True when max_prob < AMBIGUITY_THRESHOLD (0.60)

    The 0.60 threshold (higher than the 0.50 in the NQ hourly model) reflects
    the expectation that daily SPY with full covariance should produce more
    confident assignments. Above 15% ambiguous bars is a WARNING.

    Parameters
    ----------
    model : GaussianHMM
        Fitted, state-sorted model.
    X_scaled : np.ndarray  shape (n_bars, n_features)
        Scaled feature matrix.
    df : pd.DataFrame
        Feature DataFrame with the same index as X_scaled.

    Returns
    -------
    pd.DataFrame
        df with regime columns added.
    """
    df = df.copy()

    hard_labels = model.predict(X_scaled)
    soft_probs = model.predict_proba(X_scaled)

    df["regime"] = hard_labels
    df["regime_label"] = [STATE_LABELS[int(r)] for r in hard_labels]
    df["prob_bull"] = soft_probs[:, 0]
    df["prob_sideways"] = soft_probs[:, 1]
    df["prob_bear"] = soft_probs[:, 2]
    df["max_prob"] = soft_probs.max(axis=1)
    df["is_ambiguous"] = df["max_prob"] < AMBIGUITY_THRESHOLD

    n_ambiguous = int(df["is_ambiguous"].sum())
    ambiguity_frac = n_ambiguous / len(df)
    log.info(
        "generate_regime_labels: %d bars total  |  %d ambiguous (%.1f%%)  "
        "[threshold=%.2f]",
        len(df), n_ambiguous, ambiguity_frac * 100, AMBIGUITY_THRESHOLD,
    )
    if ambiguity_frac > AMBIGUITY_WARN_FRACTION:
        log.warning(
            "Ambiguous bar fraction=%.1f%% > %.0f%% — model confidence is low. "
            "Check state separation and feature quality.",
            ambiguity_frac * 100,
            AMBIGUITY_WARN_FRACTION * 100,
        )

    return df


# ---------------------------------------------------------------------------
# 2. Regime statistics
# ---------------------------------------------------------------------------

def compute_regime_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-state statistics and return as a summary DataFrame.

    Per state:
      - Mean and median log_return
      - Mean realised_vol
      - Average duration in days (from transition persistence)
      - Fraction of bars with positive log_return
      - Fraction of bars flagged as ambiguous

    For State 2 Bear specifically:
      - Maximum consecutive Bear days
      - Corresponding date range

    Parameters
    ----------
    df : pd.DataFrame
        Output of generate_regime_labels().

    Returns
    -------
    pd.DataFrame
        Summary table with one row per state.
    """
    records = []
    for state_id, label in STATE_LABELS.items():
        mask = df["regime"] == state_id
        subset = df.loc[mask]
        n = len(subset)
        if n == 0:
            records.append({"state": state_id, "label": label, "n_bars": 0})
            continue

        mean_ret = float(subset["log_return"].mean())
        median_ret = float(subset["log_return"].median())
        mean_vol = float(subset["realised_vol"].mean())
        pos_return_frac = float((subset["log_return"] > 0).mean())
        ambiguous_frac = float(subset["is_ambiguous"].mean())

        # Average duration: count consecutive runs
        state_seq = (df["regime"] == state_id).astype(int).values
        run_lengths = []
        current_run = 0
        for val in state_seq:
            if val == 1:
                current_run += 1
            else:
                if current_run > 0:
                    run_lengths.append(current_run)
                    current_run = 0
        if current_run > 0:
            run_lengths.append(current_run)
        avg_dur = float(np.mean(run_lengths)) if run_lengths else 0.0

        rec = {
            "state": state_id,
            "label": label,
            "n_bars": n,
            "mean_log_return": mean_ret,
            "median_log_return": median_ret,
            "mean_realised_vol": mean_vol,
            "avg_duration_days": avg_dur,
            "positive_return_frac": pos_return_frac,
            "ambiguous_frac": ambiguous_frac,
        }

        # Bear-specific: maximum consecutive Bear days
        if state_id == 2 and run_lengths:
            max_run = int(max(run_lengths))
            rec["max_consecutive_days"] = max_run

            # Find the date range of the longest consecutive Bear run
            max_start_idx = None
            current_run = 0
            start_idx = 0
            indices = np.where(state_seq)[0]
            # Find contiguous runs by looking at gaps in indices
            if len(indices) > 0:
                run_groups = []
                run_start = indices[0]
                run_len = 1
                for k in range(1, len(indices)):
                    if indices[k] == indices[k - 1] + 1:
                        run_len += 1
                    else:
                        run_groups.append((run_start, run_start + run_len - 1, run_len))
                        run_start = indices[k]
                        run_len = 1
                run_groups.append((run_start, run_start + run_len - 1, run_len))

                longest = max(run_groups, key=lambda x: x[2])
                start_date = df.index[longest[0]]
                end_date = df.index[longest[1]]
                rec["max_consecutive_start"] = str(start_date.tz_convert(TIMEZONE).date())
                rec["max_consecutive_end"] = str(end_date.tz_convert(TIMEZONE).date())
                log.info(
                    "State 2 (Bear) max consecutive run: %d days  "
                    "(%s → %s)",
                    max_run,
                    rec["max_consecutive_start"],
                    rec["max_consecutive_end"],
                )

        records.append(rec)

    stats_df = pd.DataFrame(records)
    return stats_df


# ---------------------------------------------------------------------------
# 3. Export regime labels
# ---------------------------------------------------------------------------

def export_regime_labels(df: pd.DataFrame) -> Path:
    """
    Save the full labelled DataFrame to OUTPUT_PATH/regime_labels.parquet.

    This is the primary output for downstream strategies. Required columns:
      date, close, log_return, realised_vol, regime, regime_label,
      prob_bull, prob_sideways, prob_bear, max_prob, is_ambiguous

    Parameters
    ----------
    df : pd.DataFrame
        Output of generate_regime_labels().

    Returns
    -------
    Path
        Path to the saved parquet file.
    """
    required_cols = [
        "close", "log_return", "realised_vol", "regime", "regime_label",
        "prob_bull", "prob_sideways", "prob_bear", "max_prob", "is_ambiguous",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"export_regime_labels: missing columns {missing}")

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_PATH / "regime_labels.parquet"
    df[required_cols].to_parquet(out_path)
    log.info("Regime labels exported → %s  (%d rows)", out_path, len(df))
    return out_path


# ---------------------------------------------------------------------------
# 4. Pine Script generation
# ---------------------------------------------------------------------------

def generate_pine_script(df: pd.DataFrame) -> Path:
    """
    Generate a TradingView Pine Script v5 indicator with hardcoded regime labels.

    Mirrors the NQ hourly module's approach: one timestamp array per state,
    each stored in a function body that returns a single array.from() call
    on one line. State arrays are concatenated on barstate.isfirst.
    Lookup uses array.includes() on the current bar's YYYYMMDD date integer.

    For daily bars, YYYYMMDD (from year/month/dayofmonth in Pine) is used
    rather than Unix timestamps — this avoids TradingView timezone alignment
    issues between yfinance midnight-UTC daily bars and Pine Script's
    session-based daily bar opens.

    Colors:
      State 0 Bull     → #2ECC71  green
      State 1 Sideways → #F39C12  amber
      State 2 Bear     → #E74C3C  red

    NOTE: This indicator only paints correctly on the Daily (D) timeframe.

    Saved to: spy_regime/validation/spy_regime_indicator.pine

    Parameters
    ----------
    df : pd.DataFrame
        Output of generate_regime_labels(); must contain 'regime' column
        with UTC-aware DatetimeIndex.

    Returns
    -------
    Path
        Path to the generated .pine file.
    """
    from collections import Counter

    et_dates = df.index.tz_convert(TIMEZONE)
    date_ints = [int(ts.strftime("%Y%m%d")) for ts in et_dates]
    regimes = [int(r) for r in df["regime"].values]

    # Split dates per state
    state_dates: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for d, r in zip(date_ints, regimes):
        state_dates[r].append(d)

    state_names = {0: "bull", 1: "sideways", 2: "bear"}
    CHUNK = 500  # entries per function — same ceiling as NQ module

    def _state_functions(state_id: int) -> tuple[list[str], list[str]]:
        """Return (function_defs, concat_calls) for one state."""
        dates = state_dates[state_id]
        name = state_names[state_id]
        func_defs: list[str] = []
        concat_calls: list[str] = []
        for chunk_idx, i in enumerate(range(0, len(dates), CHUNK)):
            chunk = dates[i : i + CHUNK]
            values_str = ", ".join(str(v) for v in chunk)
            fname = f"f_dates_{name}_{chunk_idx}"
            # Each function body is ONE line — no multiline wrapping
            func_defs.append(f"{fname}() =>\n    array.from({values_str})\n")
            concat_calls.append(
                f"    array.concat(ts_{name}, {fname}())"
            )
        return func_defs, concat_calls

    occ = Counter(regimes)
    total = len(regimes)
    bull_pct = occ.get(0, 0) / total * 100
    sw_pct = occ.get(1, 0) / total * 100
    bear_pct = occ.get(2, 0) / total * 100
    date_start = str(et_dates[0].date())
    date_end = str(et_dates[-1].date())

    all_func_defs: list[str] = []
    all_concat_calls: list[str] = []
    for sid in [0, 1, 2]:
        fdefs, ccalls = _state_functions(sid)
        all_func_defs.extend(fdefs)
        all_concat_calls.extend(ccalls)

    func_block = "\n".join(all_func_defs)
    concat_block = "\n".join(all_concat_calls)

    pine = f"""\
// @version=5
// SPY Daily 3-State HMM Regime Indicator
// Generated by spy_regime/validation/validate.py
//
// State 0  Bull     (#2ECC71 green)   - low realised vol, positive drift
// State 1  Sideways (#F39C12 amber)   - medium vol, no directional bias
// State 2  Bear     (#E74C3C red)     - high realised vol, negative drift
//
// Coverage: {date_start} -> {date_end}  ({total} bars)
// Occupation:  Bull={bull_pct:.1f}%  Sideways={sw_pct:.1f}%  Bear={bear_pct:.1f}%
//
// NOTE: This indicator only paints correctly on the Daily (D) timeframe.
//       Lookup key is YYYYMMDD (year*10000 + month*100 + dayofmonth).

indicator("SPY HMM Regime", shorttitle="SPY Regime", overlay=true)

// -- Timestamp chunk functions ---------------------------------------------
// Each function returns one array.from() slice of up to {CHUNK} YYYYMMDD date integers.
// Data lives in function bodies to stay within Pine Script's main-body size limit.
// Dates are in America/New_York timezone trading dates.

{func_block}
// -- State arrays (populated once on the first bar) ------------------------
var int[] ts_bull     = array.new_int(0)
var int[] ts_sideways = array.new_int(0)
var int[] ts_bear     = array.new_int(0)

if barstate.isfirst
{concat_block}

// -- Regime lookup ---------------------------------------------------------
// NOTE: Only paints on the Daily chart - other timeframes will show no colour.
if timeframe.period != "D"
    label.new(bar_index, high, "Switch to Daily timeframe", style=label.style_label_down, color=color.red)

int _d = year * 10000 + month * 100 + dayofmonth

bool _is_bull     = array.includes(ts_bull,     _d)
bool _is_sideways = array.includes(ts_sideways, _d)
bool _is_bear     = array.includes(ts_bear,     _d)

color _bg = _is_bull ? color.new(#2ECC71, 85) : _is_sideways ? color.new(#F39C12, 85) : _is_bear ? color.new(#E74C3C, 85) : na

bgcolor(_bg, title="Regime Background")
"""

    out_dir = Path(__file__).parent
    out_path = out_dir / "spy_regime_indicator.pine"
    out_path.write_text(pine, encoding="utf-8")
    log.info("Pine Script saved → %s  (%d bars encoded)", out_path, total)
    return out_path


# ---------------------------------------------------------------------------
# 5. Validation orchestrator
# ---------------------------------------------------------------------------

def run_validation_pipeline() -> None:
    """
    Orchestrate validation: load model → label → statistics → export → Pine Script.

    Checks and reports:
      - Per-state statistics table
      - Ambiguity fraction with WARNING if above 15%
      - State 2 Bear maximum consecutive days and corresponding dates
      - Whether Bear dominates 2022 calendar year (SPY -18% bear market)
      - Whether Bear captures the COVID crash (March 2020) if in the 10-year window
    """
    log.info("=" * 65)
    log.info("SPY Daily Regime Classifier — Validation Pipeline")
    log.info("=" * 65)

    bundle = load_latest_model()
    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_names = bundle["feature_names"]

    df = pd.read_parquet(FEATURES_PARQUET)
    log.info("Loaded %d bars from %s", len(df), FEATURES_PARQUET)

    X = scaler.transform(df[FEATURE_COLS].values)

    df = generate_regime_labels(model, X, df)

    stats = compute_regime_statistics(df)
    log.info("=" * 65)
    log.info("PER-STATE STATISTICS:")
    log.info(stats.to_string(index=False))

    out_path = export_regime_labels(df)

    # ------------------------------------------------------------------ #
    # 2022 bear market check
    # ------------------------------------------------------------------ #
    et_index = df.index.tz_convert(TIMEZONE)
    bars_2022 = df.loc[et_index.year == 2022]
    if len(bars_2022) > 0:
        bear_frac_2022 = float((bars_2022["regime"] == 2).mean())
        log.info(
            "2022 BEAR MARKET CHECK: %.1f%% of 2022 bars labelled as Bear (State 2). "
            "(SPY returned -18%% in 2022; Bear should dominate.)",
            bear_frac_2022 * 100,
        )
        if bear_frac_2022 >= 0.40:
            log.info("2022 check PASSED: Bear regime correctly dominates 2022 calendar year.")
        else:
            log.warning(
                "2022 check FAILED: Bear fraction in 2022=%.1f%% < 40%%. "
                "Model may not be correctly identifying the 2022 bear market.",
                bear_frac_2022 * 100,
            )
    else:
        log.warning("2022 bars not found in feature data — 2022 check skipped.")

    # ------------------------------------------------------------------ #
    # COVID crash check (March 2020)
    # ------------------------------------------------------------------ #
    bars_mar2020 = df.loc[(et_index.year == 2020) & (et_index.month == 3)]
    if len(bars_mar2020) > 0:
        bear_frac_covid = float((bars_mar2020["regime"] == 2).mean())
        log.info(
            "COVID CRASH CHECK: %.1f%% of March 2020 bars labelled as Bear. "
            "(COVID crash hit -30%% in March 2020; Bear should dominate.)",
            bear_frac_covid * 100,
        )
        if bear_frac_covid >= 0.50:
            log.info("COVID crash check PASSED: Bear regime correctly captures March 2020.")
        else:
            log.warning(
                "COVID crash check: Bear fraction in March 2020=%.1f%% < 50%%. "
                "Model may be underclassifying the COVID crash as Bear.",
                bear_frac_covid * 100,
            )
    else:
        log.info("March 2020 not in the data window — COVID crash check skipped.")

    # ------------------------------------------------------------------ #
    # Bear max consecutive run
    # ------------------------------------------------------------------ #
    bear_stats = stats.loc[stats["state"] == 2]
    if len(bear_stats) > 0 and "max_consecutive_days" in bear_stats.columns:
        max_bear = int(bear_stats["max_consecutive_days"].iloc[0])
        start = bear_stats["max_consecutive_start"].iloc[0] if "max_consecutive_start" in bear_stats.columns else "?"
        end = bear_stats["max_consecutive_end"].iloc[0] if "max_consecutive_end" in bear_stats.columns else "?"
        log.info(
            "Maximum consecutive Bear days: %d  (%s → %s)",
            max_bear, start, end,
        )

    pine_path = generate_pine_script(df)

    # ------------------------------------------------------------------ #
    # Ambiguity summary
    # ------------------------------------------------------------------ #
    ambig_frac = float(df["is_ambiguous"].mean())
    log.info("=" * 65)
    log.info("VALIDATION SUMMARY:")
    log.info("  Ambiguity fraction  : %.1f%%  (threshold=%.0f%%)", ambig_frac * 100, AMBIGUITY_WARN_FRACTION * 100)
    log.info("  regime_labels.parquet → %s", out_path)
    log.info("  Pine Script         → %s", pine_path)
    log.info("=" * 65)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_validation_pipeline()
