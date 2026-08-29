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
# Two independent endpoints (crypto + macro) each refresh on this interval, so
# 7200s (2h) caps combined Alpha Vantage calls at ~24/day (12 each) -- Alpha
# Vantage's free tier is 25 requests/day total, so this keeps us under quota.
NEWS_REFRESH_SECONDS = _int("NEWS_REFRESH_SECONDS", 7200)

# Horizons the model predicts, expressed in number of DECISION_TIMEFRAME candles.
HORIZONS_CANDLES = [4, 8, 12]

# --- Server ------------------------------------------------------------------------
BACKEND_PORT = _int("BACKEND_PORT", 8000)

# --- Storage -------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "paper_trading.db")
KILL_SWITCH_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "LIVE_KILL_SWITCH")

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
