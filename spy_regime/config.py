"""
Central configuration for the SPY Daily Regime Classifier.
All constants live here — never hardcode these elsewhere.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Instrument
# ---------------------------------------------------------------------------
TICKER: str = "SPY"
BAR_SIZE: str = "1d"
LOOKBACK_YEARS: int = 10

# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
TIMEZONE: str = "America/New_York"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT: Path = Path(__file__).parent
DATA_DIR: Path = _PROJECT_ROOT / "data"
RAW_PATH: Path = DATA_DIR / "raw"
CLEAN_PATH: Path = DATA_DIR / "clean"
MODEL_REGISTRY_PATH: Path = _PROJECT_ROOT / "model" / "registry"
OUTPUT_PATH: Path = _PROJECT_ROOT / "output"

RAW_PARQUET: Path = RAW_PATH / "spy_raw.parquet"
CLEAN_PARQUET: Path = CLEAN_PATH / "spy_clean.parquet"
FEATURES_PARQUET: Path = CLEAN_PATH / "spy_features.parquet"

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
N_STATES: int = 3
N_ITER: int = 1000
TOL: float = 1e-6
N_INIT: int = 20

# Full covariance: daily SPY with 2 features has sufficient data per state to
# support full covariance without overfitting. Captures return/vol correlation
# within each regime — a genuine advantage at daily resolution.
COVARIANCE_TYPE: str = "full"

# Chronological train/holdout split — never shuffle time series data
TRAIN_RATIO: float = 1.0  # was 0.80 — retrain on full dataset

# Warn if any state's self-transition probability drops below this threshold.
# Higher than NQ (0.85) — daily regimes are more persistent.
MIN_TRANSITION_DIAGONAL: float = 0.90

# Feature used to sort states post-fit (ascending):
#   State 0 = Bull     (lowest realised_vol)
#   State 1 = Sideways (medium realised_vol)
#   State 2 = Bear     (highest realised_vol)
STATE_ORDER_FEATURE: str = "realised_vol"

# Regime visual identity
REGIME_COLORS: dict[int, str] = {0: "#2ECC71", 1: "#F39C12", 2: "#E74C3C"}
STATE_LABELS: dict[int, str] = {0: "Bull", 1: "Sideways", 2: "Bear"}

# ---------------------------------------------------------------------------
# Feature parameters
# ---------------------------------------------------------------------------
# Rolling std window for realised_vol — 20 trading days ≈ 1 calendar month
ROLLING_VOL_WINDOW: int = 20

# ---------------------------------------------------------------------------
# Data quality thresholds
# ---------------------------------------------------------------------------
# Bar flagged as suspicious if |log_return| > 10% — split artifact or data error
SUSPICIOUS_MOVE_PCT: float = 0.10

# Warn if raw fetch returns fewer bars than this
# 10 years × 252 trading days ≈ 2,520 bars
MIN_BARS_EXPECTED: int = 2400

# ADF stationarity significance level
STATIONARITY_ALPHA: float = 0.05

# Bhattacharyya distance floor for state separation (full covariance formula)
BHATTACHARYYA_FLOOR: float = 1.0

# Specific S0↔S2 (Bull↔Bear) BD warning floor — these extreme states must be
# clearly distinct; below 2.0 means the model has not found the fundamental
# bull/bear separation.
S0_S2_BD_FLOOR: float = 2.0
