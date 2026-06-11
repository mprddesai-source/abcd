"""
spy_regime/run.py
-----------------
Live regime display for SPY.
Run with: python spy_regime/run.py
Loads the latest trained model, fetches current SPY data,
and displays the current regime with all state probabilities.
"""

import io
import sys
import traceback
from pathlib import Path

# Force UTF-8 stdout on Windows (cp1252 can't encode box-drawing characters).
# Re-exec with PYTHONUTF8=1 if not already set; this is the safest cross-version approach.
import os
if os.environ.get("PYTHONUTF8") != "1" and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    import subprocess
    env = {**os.environ, "PYTHONUTF8": "1"}
    result = subprocess.run([sys.executable] + sys.argv, env=env)
    sys.exit(result.returncode)

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import yfinance as yf

from config import ROLLING_VOL_WINDOW, STATE_LABELS, TICKER
from model.train import FEATURE_COLS, load_latest_model


# ---------------------------------------------------------------------------
# Bar helpers
# ---------------------------------------------------------------------------

def _bar(prob: float, width: int = 14) -> str:
    """Return a progress bar string of given width using █ and ░."""
    filled = round(prob * width)
    return "█" * filled + "░" * (width - filled)


# ---------------------------------------------------------------------------
# Main display
# ---------------------------------------------------------------------------

def run() -> None:
    # 1. Load the latest model
    try:
        bundle = load_latest_model()
    except FileNotFoundError:
        print("No trained model found. Run spy_regime/model/train.py first.")
        sys.exit(1)

    model = bundle["model"]
    scaler = bundle["scaler"]
    metadata = bundle["metadata"]

    # 2. Fetch latest SPY data from yfinance (always fresh)
    raw = yf.download(TICKER, period="3mo", interval="1d", progress=False, auto_adjust=True)
    if raw.empty:
        print("Error: yfinance returned no data for SPY.")
        sys.exit(1)

    # Flatten MultiIndex columns if present (yfinance >= 0.2.x)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    # Ensure UTC-aware index
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    else:
        raw.index = raw.index.tz_convert("UTC")

    raw.columns = [c.lower() for c in raw.columns]

    # 3. Compute features exactly as in features/build.py
    df = raw[["close"]].copy()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["realised_vol"] = df["log_return"].rolling(ROLLING_VOL_WINDOW).std()

    # Drop warmup NaN rows
    df = df.dropna(subset=["log_return", "realised_vol"]).copy()

    if len(df) == 0:
        print("Error: not enough data after warmup drop. Fetch more history.")
        sys.exit(1)

    # Scale using the saved scaler — never refit
    X = scaler.transform(df[FEATURE_COLS].values)

    # 4. Run inference — pass full array for Markov chain context, use last row
    probs = model.predict_proba(X)
    last_probs = probs[-1]
    regime_idx = int(np.argmax(last_probs))
    regime_label = STATE_LABELS[regime_idx]

    last_bar = df.iloc[-1]
    last_date = last_bar.name.tz_convert("America/New_York").date()
    last_close = float(last_bar["close"])
    last_log_ret = float(last_bar["log_return"])
    last_real_vol = float(last_bar["realised_vol"])

    # Regime emoji
    emoji_map = {0: "🟢", 1: "🟡", 2: "🔴"}
    emoji = emoji_map.get(regime_idx, "⚪")

    # Model metadata
    fit_date = metadata.get("fit_date", "unknown")
    n_train = metadata.get("training_bar_count", "?")

    # 5. Display
    W = 40  # inner width (between ║ and ║)

    def row(text: str) -> str:
        return f"║  {text:<{W - 2}}║"

    sep = "╠" + "═" * (W + 2) + "╣"

    prob_bull     = float(last_probs[0])
    prob_sideways = float(last_probs[1])
    prob_bear     = float(last_probs[2])

    bull_bar = _bar(prob_bull)
    sw_bar   = _bar(prob_sideways)
    bear_bar = _bar(prob_bear)

    print()
    print("╔" + "═" * (W + 2) + "╗")
    print(row("       SPY REGIME CLASSIFIER"))
    print(row("        spy_regime / run.py"))
    print(sep)
    print(row(f"As of:        {last_date}"))
    print(row(f"Last close:   ${last_close:,.2f}"))
    print(sep)
    print(row(f"CURRENT REGIME:  {regime_label.upper()}  {emoji}"))
    print(sep)
    print(row("State Probabilities:"))
    print(row(f"  Bull      {bull_bar}  {prob_bull * 100:5.1f}%"))
    print(row(f"  Sideways  {sw_bar}  {prob_sideways * 100:5.1f}%"))
    print(row(f"  Bear      {bear_bar}  {prob_bear * 100:5.1f}%"))
    print(sep)
    print(row(f"Realised Vol (20d):  {last_real_vol * 100:.4f}% daily"))
    sign = "+" if last_log_ret >= 0 else ""
    print(row(f"Log Return (today): {sign}{last_log_ret * 100:.2f}%"))
    print(sep)
    print(row(f"Model trained:  {fit_date}"))
    print(row(f"Training bars:  {n_train}"))
    print("╚" + "═" * (W + 2) + "╝")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"Error running regime display: {exc}")
        traceback.print_exc()
