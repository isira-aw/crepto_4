"""
Central configuration, loaded from environment variables (.env).

No secret ever has a hardcoded fallback value here on purpose — if a key is
missing, the relevant feature degrades gracefully (see groq_engine.py /
news.py) rather than the app silently running with someone's leaked key.
"""
import os
from dotenv import load_dotenv

load_dotenv()


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --- Binance ---------------------------------------------------------------
SYMBOL = os.getenv("SYMBOL", "BTCUSDT").upper()
BINANCE_REST_BASE = "https://api.binance.com"
BINANCE_WS_BASE = "wss://stream.binance.com:9443/ws"

# Only read/used at all when TRADING_MODE=live. Market data never needs these.
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "").strip()
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "").strip()

# --- Groq --------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
# Minimum seconds between real Groq API calls. Groq's free tier is far less
# restrictive than Gemini's (~14,400 requests/day, 30/min as of 2026), so
# this isn't a hard quota dodge -- it's just a lightweight guard against
# firing duplicate calls if the decision loop is ever triggered faster than
# DECISION_TIMEFRAME_MINUTES apart.
GROQ_MIN_CALL_INTERVAL_SECONDS = _int("GROQ_MIN_CALL_INTERVAL_SECONDS", 60)

# --- Alpha Vantage -------------------------------------------------------------
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()

# --- Ledger / risk -------------------------------------------------------------
STARTING_BALANCE_USDT = _float("STARTING_BALANCE_USDT", 50.0)
MAX_RISK_PER_TRADE_PCT = _float("MAX_RISK_PER_TRADE_PCT", 25.0)
MAX_CONCURRENT_POSITIONS = _int("MAX_CONCURRENT_POSITIONS", 1)
MAX_TRADES_PER_DAY = _int("MAX_TRADES_PER_DAY", 10)
MIN_TRADES_PER_DAY_TARGET = _int("MIN_TRADES_PER_DAY_TARGET", 1)
STOP_LOSS_ATR_MULT = _float("STOP_LOSS_ATR_MULT", 1.5)
TAKE_PROFIT_ATR_MULT = _float("TAKE_PROFIT_ATR_MULT", 2.5)

# Minimum model confidence (0-100) required to open a new position at all.
MIN_CONFIDENCE_TO_TRADE = _int("MIN_CONFIDENCE_TO_TRADE", 55)

# --- Loop / cadence --------------------------------------------------------------
DECISION_TIMEFRAME_MINUTES = _int("DECISION_TIMEFRAME_MINUTES", 15)
# Two independent endpoints (crypto + macro) each refresh on this interval.
# NOTE: at 4500s (75min) that's 86400/4500 ~= 19.2 refreshes/day PER endpoint,
# i.e. ~38-39 combined Alpha Vantage calls/day -- above both the ~24/day
# target discussed earlier and Alpha Vantage's free-tier 25/day cap. Set here
# per explicit request; use 7200s instead if you want to stay under 25/day.
NEWS_REFRESH_SECONDS = _int("NEWS_REFRESH_SECONDS", 4500)

# Horizons the model predicts, expressed in number of DECISION_TIMEFRAME candles.
HORIZONS_CANDLES = [4, 8, 12]

# --- Pattern-ML (4th signal: adaptive, auto-retrained) ----------------------------------
# A gradient-boosted classifier trained on higher-frequency candles than the
# 15m/60m/240m indicator timeframes, contributing a 3rd vote (alongside
# technicals + Groq) into the final decision. Degrades to NEUTRAL/0 confidence
# if scikit-learn isn't installed or no model has been trained yet -- same
# "optional layer, rest of the pipeline still runs" pattern as Groq/news.
PATTERN_ML_ENABLED = os.getenv("PATTERN_ML_ENABLED", "true").strip().lower() != "false"
PATTERN_ML_CANDLE_INTERVAL_MINUTES = _int("PATTERN_ML_CANDLE_INTERVAL_MINUTES", 5)
PATTERN_ML_TRAIN_HISTORY_CANDLES = _int("PATTERN_ML_TRAIN_HISTORY_CANDLES", 1000)  # Binance kline REST max
PATTERN_ML_INFERENCE_CANDLES = _int("PATTERN_ML_INFERENCE_CANDLES", 100)  # just enough for feature windows
PATTERN_ML_LABEL_HORIZON_CANDLES = _int("PATTERN_ML_LABEL_HORIZON_CANDLES", 12)  # 12 * 5m = 1h ahead
PATTERN_ML_NEUTRAL_BAND_PCT = _float("PATTERN_ML_NEUTRAL_BAND_PCT", 0.05)
PATTERN_ML_TEST_FRACTION = _float("PATTERN_ML_TEST_FRACTION", 0.2)
# Retrain cadence, UTC: runs at :05 past every Nth hour (e.g. 4 -> 00:05,
# 04:05, 08:05, 12:05, 16:05, 20:05).
PATTERN_ML_TRAIN_INTERVAL_HOURS = _int("PATTERN_ML_TRAIN_INTERVAL_HOURS", 4)
PATTERN_ML_TRAIN_MINUTE_UTC = _int("PATTERN_ML_TRAIN_MINUTE_UTC", 5)

# --- Server ------------------------------------------------------------------------
BACKEND_PORT = _int("BACKEND_PORT", 8000)

# --- Storage -------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "paper_trading.db")
KILL_SWITCH_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "LIVE_KILL_SWITCH")

PATTERN_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "models")
PATTERN_BASE_MODEL_PATH = os.path.join(PATTERN_MODEL_DIR, "pattern_base.joblib")
PATTERN_CANDIDATE_MODEL_PATH = os.path.join(PATTERN_MODEL_DIR, "pattern_candidate.joblib")

# --- Live trading (REAL MONEY) ----------------------------------------------------------
# Everything below is OFF by default. Flipping TRADING_MODE alone is not enough --
# CONFIRM_LIVE_TRADING must also be set to the exact literal string below, so that
# accidentally leaving/copying TRADING_MODE=live in a shared .env can't silently
# arm real trading. There is deliberately no in-app / web-UI toggle or password for
# this -- it's a two-variable gate in a file only you control on your own machine.
TRADING_MODE = os.getenv("TRADING_MODE", "paper").strip().lower()  # "paper" | "live"
CONFIRM_LIVE_TRADING = os.getenv("CONFIRM_LIVE_TRADING", "").strip()
REQUIRED_LIVE_CONFIRMATION = "YES_I_UNDERSTAND_THE_RISK"

LIVE_TRADING_ENABLED = (
    TRADING_MODE == "live"
    and CONFIRM_LIVE_TRADING == REQUIRED_LIVE_CONFIRMATION
    and bool(BINANCE_API_KEY)
    and bool(BINANCE_API_SECRET)
)

# Hard ceiling on total real USDT the bot will ever deploy across open live
# positions at once. This is enforced in code independent of your actual
# account balance -- the bot will never risk more than this, even if your
# account holds much more.
MAX_LIVE_CAPITAL_USDT = _float("MAX_LIVE_CAPITAL_USDT", 20.0)
# % of MAX_LIVE_CAPITAL_USDT risked per live trade (separate from the paper knob).
MAX_LIVE_RISK_PER_TRADE_PCT = _float("MAX_LIVE_RISK_PER_TRADE_PCT", 25.0)
LIVE_MAX_TRADES_PER_DAY = _int("LIVE_MAX_TRADES_PER_DAY", 5)
LIVE_MAX_CONCURRENT_POSITIONS = _int("LIVE_MAX_CONCURRENT_POSITIONS", 1)
# Binance spot rejects orders below this notional regardless of our own sizing.
LIVE_MIN_ORDER_NOTIONAL_USDT = _float("LIVE_MIN_ORDER_NOTIONAL_USDT", 10.0)
