"""
Live (REAL MONEY) trading broker. Only ever called when
config.LIVE_TRADING_ENABLED is True. Every function here either places a
real Binance market order or refuses to, loudly, with a clear reason --
it never silently falls back to simulation.

Safety rails enforced here (in addition to config.LIVE_TRADING_ENABLED's
two-variable startup gate):
  - kill switch file: if present, no NEW positions are opened (existing
    ones can still be closed / stopped out -- getting flat is always
    allowed, only adding risk is blocked).
  - hard cap on total capital deployed (config.MAX_LIVE_CAPITAL_USDT),
    tracked via the local 'live' ledger row, independent of your real
    account balance.
  - a real balance check against your actual Binance account right before
    every order, so the bot can never try to spend money that isn't there.
"""
import logging
import os

from . import config, ledger
from .binance_trading import (BinanceTradingError, get_account_balances, get_symbol_filters,
                               market_buy_by_quote, market_sell_by_quantity)

log = logging.getLogger("live_broker")


def kill_switch_engaged() -> bool:
    return os.path.exists(config.KILL_SWITCH_PATH)


def engage_kill_switch(reason: str = "manual"):
    os.makedirs(os.path.dirname(config.KILL_SWITCH_PATH), exist_ok=True)
    with open(config.KILL_SWITCH_PATH, "w") as f:
        f.write(reason)
    log.warning("LIVE TRADING KILL SWITCH ENGAGED (%s) — no new live positions will open", reason)


def disengage_kill_switch():
    if os.path.exists(config.KILL_SWITCH_PATH):
        os.remove(config.KILL_SWITCH_PATH)
    log.warning("Live trading kill switch disengaged — live entries re-armed")


async def can_open_live_trade(symbol: str) -> tuple[bool, str]:
    if not config.LIVE_TRADING_ENABLED:
        return False, "Live trading not armed (TRADING_MODE/CONFIRM_LIVE_TRADING/keys not all set)"
    if kill_switch_engaged():
        return False, "Kill switch engaged"

    open_positions = ledger.get_open_positions(symbol, mode="live")
    if len(open_positions) >= config.LIVE_MAX_CONCURRENT_POSITIONS:
        return False, f"Max live concurrent positions reached ({config.LIVE_MAX_CONCURRENT_POSITIONS})"

    trades_today = ledger.trades_today_count(mode="live")
    if trades_today // 2 >= config.LIVE_MAX_TRADES_PER_DAY:
        return False, f"Max live trades/day reached ({config.LIVE_MAX_TRADES_PER_DAY})"

    state = ledger.get_state(mode="live")
    if state["usdt_balance"] < config.LIVE_MIN_ORDER_NOTIONAL_USDT:
        return False, "Bot's allocated live capital is below Binance's minimum order size"

    return True, "ok"


def compute_live_position_size(usdt_balance: float, price: float, atr: float) -> tuple[float, float, float]:
    """Same ATR-based sizing as paper, but against the bot's capped live sub-balance."""
    risk_fraction = config.MAX_LIVE_RISK_PER_TRADE_PCT / 100.0
    notional = usdt_balance * risk_fraction
    notional = max(notional, config.LIVE_MIN_ORDER_NOTIONAL_USDT)  # Binance will reject tiny orders anyway
    notional = min(notional, usdt_balance * 0.98)

    stop_loss = price - config.STOP_LOSS_ATR_MULT * atr
    take_profit = price + config.TAKE_PROFIT_ATR_MULT * atr
    return notional, max(stop_loss, 0.0), take_profit  # note: notional (USDT), not qty -- see open_live_position


async def open_live_position(symbol: str, notional_usdt: float, stop_loss: float,
                              take_profit: float, confidence: int, reason: str) -> dict:
    allowed, why = await can_open_live_trade(symbol)
    if not allowed:
        return {"action": "NO_TRADE", "reason": why}

    if notional_usdt < config.LIVE_MIN_ORDER_NOTIONAL_USDT:
        return {"action": "NO_TRADE", "reason": "Sized notional below exchange minimum"}

    try:
        real_balances = await get_account_balances()
    except BinanceTradingError as exc:
        log.error("Could not verify real Binance balance before order: %s", exc)
        return {"action": "NO_TRADE", "reason": f"Balance check failed: {exc}"}

    quote_asset = symbol[-4:] if symbol.endswith("USDT") else symbol[-3:]
    real_free = real_balances.get(quote_asset, {}).get("free", 0.0)
    if real_free < notional_usdt:
        return {"action": "NO_TRADE", "reason": f"Real account only has {real_free:.2f} {quote_asset} free"}

    try:
        fill = await market_buy_by_quote(symbol, notional_usdt)
    except BinanceTradingError as exc:
        log.error("LIVE BUY order failed: %s", exc)
        return {"action": "NO_TRADE", "reason": f"Order rejected: {exc}"}

    if fill["qty"] <= 0:
        return {"action": "NO_TRADE", "reason": "Order filled zero quantity"}

    result = ledger.open_position(
        symbol, fill["qty"], fill["avg_price"], stop_loss, take_profit, confidence, reason,
        mode="live", fee_override=_fee_in_quote(fill), order_id=str(fill["order_id"]),
    )
    log.warning("LIVE ORDER FILLED: BUY %s qty=%.8f avg_price=%.2f order_id=%s",
                symbol, fill["qty"], fill["avg_price"], fill["order_id"])
    return {"action": "ENTER_LONG", **result, "stop_loss": stop_loss, "take_profit": take_profit,
            "order_id": fill["order_id"]}


async def close_live_position(position_id: int, symbol: str, qty: float, reason: str) -> dict:
    try:
        filters = await get_symbol_filters(symbol)
        fill = await market_sell_by_quantity(symbol, qty)
    except BinanceTradingError as exc:
        log.error("LIVE SELL order failed for position #%d: %s", position_id, exc)
        # Re-raise: an SL/TP or exit signal that fails to actually execute
        # must be visible/alarming, not silently swallowed.
        raise

    result = ledger.close_position(
        position_id, fill["avg_price"], reason, mode="live",
        fee_override=_fee_in_quote(fill), order_id=str(fill["order_id"]), actual_qty=fill["qty"],
    )
    log.warning("LIVE ORDER FILLED: SELL %s qty=%.8f avg_price=%.2f reason=%s order_id=%s",
                symbol, fill["qty"], fill["avg_price"], reason, fill["order_id"])
    return {**result, "order_id": fill["order_id"]}


async def check_live_stop_take_profit(symbol: str, current_price: float) -> list:
    """Mirrors ledger.check_stop_take_profit but places REAL sell orders. Always allowed, even if kill switch is engaged (exiting is never blocked)."""
    closed = []
    for pos in ledger.get_open_positions(symbol, mode="live"):
        reason = None
        if pos["stop_loss"] and current_price <= pos["stop_loss"]:
            reason = "stop_loss"
        elif pos["take_profit"] and current_price >= pos["take_profit"]:
            reason = "take_profit"
        if reason:
            try:
                closed.append(await close_live_position(pos["id"], symbol, pos["qty"], reason))
            except BinanceTradingError:
                log.error("Failed to execute live %s for position #%d — WILL RETRY next tick", reason, pos["id"])
    return closed


def _fee_in_quote(fill: dict) -> float:
    # Binance usually charges the fee in the quote asset (USDT) for spot
    # market orders unless BNB fee discount is active; if the fee asset
    # isn't the quote asset, we can't net it into USDT cleanly here, so we
    # record 0 extra fee (the fee was still paid, just in another asset,
    # e.g. BNB) rather than mis-account it as USDT.
    if fill.get("fee_asset") in (None, "USDT", "USDC", "BUSD"):
        return fill.get("fee", 0.0)
    return 0.0
