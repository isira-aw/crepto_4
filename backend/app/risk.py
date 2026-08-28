"""
Risk & position sizing: fixed-fraction sizing + ATR-based stop-loss /
take-profit, plus guards that keep trade frequency in the requested
~1-10 trades/day band instead of over-trading every candle.
"""
import logging
from typing import Optional

from . import config, ledger

log = logging.getLogger("risk")


def can_open_new_trade(symbol: str) -> tuple[bool, str]:
    open_positions = ledger.get_open_positions(symbol)
    if len(open_positions) >= config.MAX_CONCURRENT_POSITIONS:
        return False, f"Max concurrent positions reached ({config.MAX_CONCURRENT_POSITIONS})"

    trades_today = ledger.trades_today_count()
    # Each round-trip is 2 trade rows (BUY+SELL); use //2 as a rough "trades" count.
    if trades_today // 2 >= config.MAX_TRADES_PER_DAY:
        return False, f"Max trades/day reached ({config.MAX_TRADES_PER_DAY})"

    return True, "ok"


def compute_position_size(usdt_balance: float, price: float, atr: float) -> tuple[float, float, float]:
    """
    Fixed-fraction sizing: risk config.MAX_RISK_PER_TRADE_PCT of current
    balance as the notional at stake, sized so that if price falls to the
    ATR-based stop-loss, the loss is bounded.

    Returns (qty, stop_loss_price, take_profit_price).
    """
    risk_fraction = config.MAX_RISK_PER_TRADE_PCT / 100.0
    notional = usdt_balance * risk_fraction
    notional = min(notional, usdt_balance * 0.98)  # always leave a little buffer for fees

    stop_loss = price - config.STOP_LOSS_ATR_MULT * atr
    take_profit = price + config.TAKE_PROFIT_ATR_MULT * atr

    qty = notional / price if price > 0 else 0.0
    return qty, max(stop_loss, 0.0), take_profit


def should_enter(final_bias: str, final_confidence: int) -> bool:
    return final_bias == "UP" and final_confidence >= config.MIN_CONFIDENCE_TO_TRADE
