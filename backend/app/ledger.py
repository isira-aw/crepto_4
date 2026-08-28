"""
Trading ledger, shared by both paper and live modes via a `mode` column
("paper" | "live") so they never mix rows.

Paper mode: every function here only ever mutates the local SQLite balance
-- no real order is placed, ever.

Live mode: real orders are placed by live_broker.py using the actual fill
price/qty from Binance, and THEN recorded here exactly like a paper trade
would be, so the accounting logic (fees, PnL, equity) is identical and
battle-tested in both modes. The "usdt_balance" tracked here in live mode
is the bot's own allocated sub-capital (config.MAX_LIVE_CAPITAL_USDT to
start), never your whole real Binance account balance.
"""
import datetime as dt
import logging
from typing import List, Optional

from . import config
from .models import AccountState, Position, Trade, EquitySnapshot, SessionLocal

log = logging.getLogger("ledger")

TAKER_FEE_PCT = 0.001  # 0.1%, matches Binance spot default taker fee -- used for paper-mode fee estimation only


def get_state(mode: str = "paper") -> dict:
    session = SessionLocal()
    try:
        acct = session.query(AccountState).filter_by(mode=mode).first()
        if acct is None:
            return {"usdt_balance": 0.0, "base_asset_qty": 0.0}
        return {"usdt_balance": acct.usdt_balance, "base_asset_qty": acct.base_asset_qty}
    finally:
        session.close()


def get_open_positions(symbol: Optional[str] = None, mode: str = "paper") -> List[dict]:
    session = SessionLocal()
    try:
        q = session.query(Position).filter(Position.open == True, Position.mode == mode)  # noqa: E712
        if symbol:
            q = q.filter(Position.symbol == symbol)
        return [
            {
                "id": p.id, "symbol": p.symbol, "side": p.side, "qty": p.qty,
                "entry_price": p.entry_price, "stop_loss": p.stop_loss,
                "take_profit": p.take_profit, "opened_at": p.opened_at.isoformat(),
                "entry_confidence": p.entry_confidence, "entry_reason": p.entry_reason,
            }
            for p in q.all()
        ]
    finally:
        session.close()


def trades_today_count(mode: str = "paper") -> int:
    session = SessionLocal()
    try:
        start = dt.datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        return session.query(Trade).filter(Trade.executed_at >= start, Trade.mode == mode).count()
    finally:
        session.close()


def recent_trades(limit: int = 50, mode: str = "paper") -> List[dict]:
    session = SessionLocal()
    try:
        rows = (session.query(Trade).filter(Trade.mode == mode)
                .order_by(Trade.executed_at.desc()).limit(limit).all())
        return [
            {
                "id": t.id, "symbol": t.symbol, "side": t.side, "qty": t.qty,
                "price": t.price, "usdt_value": t.usdt_value, "fee_usdt": t.fee_usdt,
                "realized_pnl_usdt": t.realized_pnl_usdt, "reason": t.reason,
                "confidence": t.confidence, "order_id": t.order_id,
                "executed_at": t.executed_at.isoformat(), "mode": t.mode,
            }
            for t in rows
        ]
    finally:
        session.close()


def open_position(symbol: str, qty: float, entry_price: float, stop_loss: float,
                   take_profit: float, confidence: int, reason: str,
                   mode: str = "paper", fee_override: Optional[float] = None,
                   order_id: Optional[str] = None) -> dict:
    """
    Records a position + BUY trade and debits the ledger.
    In live mode, call this AFTER the real order has filled, passing the
    real filled qty/entry_price and fee_override=actual fee paid.
    """
    session = SessionLocal()
    try:
        acct = session.query(AccountState).filter_by(mode=mode).first()
        if acct is None:
            raise ValueError(f"No account state for mode={mode}; was init_db() run?")

        cost = qty * entry_price
        fee = fee_override if fee_override is not None else cost * TAKER_FEE_PCT
        total_cost = cost + fee

        if mode == "paper" and total_cost > acct.usdt_balance:
            raise ValueError("Insufficient simulated balance for this position size")

        acct.usdt_balance -= total_cost
        acct.base_asset_qty += qty

        pos = Position(mode=mode, symbol=symbol, side="LONG", qty=qty, entry_price=entry_price,
                        stop_loss=stop_loss, take_profit=take_profit,
                        entry_confidence=confidence, entry_reason=reason, entry_order_id=order_id)
        session.add(pos)

        trade = Trade(mode=mode, symbol=symbol, side="BUY", qty=qty, price=entry_price,
                       usdt_value=cost, fee_usdt=fee, realized_pnl_usdt=0.0,
                       reason=reason, confidence=confidence, order_id=order_id)
        session.add(trade)
        session.commit()
        log.info("[%s] OPEN LONG %s qty=%.6f @ %.2f (SL=%.2f TP=%.2f conf=%d)",
                  mode.upper(), symbol, qty, entry_price, stop_loss, take_profit, confidence)
        return {"position_id": pos.id, "qty": qty, "entry_price": entry_price}
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def close_position(position_id: int, exit_price: float, reason: str,
                    mode: str = "paper", fee_override: Optional[float] = None,
                    order_id: Optional[str] = None, actual_qty: Optional[float] = None) -> dict:
    """
    In live mode, call this AFTER the real SELL order has filled, passing
    the real exit_price/fee/qty from the fill.
    """
    session = SessionLocal()
    try:
        pos = session.query(Position).filter(
            Position.id == position_id, Position.open == True, Position.mode == mode  # noqa: E712
        ).first()
        if pos is None:
            raise ValueError(f"No open {mode} position with id={position_id}")

        acct = session.query(AccountState).filter_by(mode=mode).first()
        qty = actual_qty if actual_qty is not None else pos.qty
        proceeds = qty * exit_price
        fee = fee_override if fee_override is not None else proceeds * TAKER_FEE_PCT
        net_proceeds = proceeds - fee
        cost_basis = qty * pos.entry_price
        realized_pnl = net_proceeds - cost_basis

        acct.usdt_balance += net_proceeds
        acct.base_asset_qty -= qty
        pos.open = False

        trade = Trade(mode=mode, symbol=pos.symbol, side="SELL", qty=qty, price=exit_price,
                       usdt_value=proceeds, fee_usdt=fee, realized_pnl_usdt=realized_pnl,
                       reason=reason, confidence=pos.entry_confidence, order_id=order_id)
        session.add(trade)
        session.commit()
        log.info("[%s] CLOSE position #%d %s qty=%.6f @ %.2f reason=%s pnl=%.4f USDT",
                  mode.upper(), position_id, pos.symbol, qty, exit_price, reason, realized_pnl)
        return {"position_id": position_id, "exit_price": exit_price, "realized_pnl_usdt": realized_pnl}
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def record_equity_snapshot(price: float, mode: str = "paper") -> float:
    session = SessionLocal()
    try:
        acct = session.query(AccountState).filter_by(mode=mode).first()
        if acct is None:
            return 0.0
        equity = acct.usdt_balance + acct.base_asset_qty * price
        session.add(EquitySnapshot(mode=mode, equity_usdt=equity, price=price))
        session.commit()
        return equity
    finally:
        session.close()


def equity_curve(limit: int = 500, mode: str = "paper") -> List[dict]:
    session = SessionLocal()
    try:
        rows = (session.query(EquitySnapshot).filter_by(mode=mode)
                .order_by(EquitySnapshot.ts.desc()).limit(limit).all())
        rows.reverse()
        return [{"ts": r.ts.isoformat(), "equity_usdt": r.equity_usdt, "price": r.price} for r in rows]
    finally:
        session.close()


def check_stop_take_profit(symbol: str, current_price: float, mode: str = "paper") -> List[dict]:
    """
    PAPER MODE ONLY convenience: closes any open paper position whose SL/TP
    was crossed, at current_price, with no real order involved. Live mode
    has its own SL/TP handling in live_broker.py (it must place a REAL
    market sell, not just mutate a balance).
    """
    if mode != "paper":
        raise ValueError("check_stop_take_profit() is paper-only; live mode uses live_broker.check_live_stop_take_profit()")
    closed = []
    for pos in get_open_positions(symbol, mode="paper"):
        if pos["stop_loss"] and current_price <= pos["stop_loss"]:
            closed.append(close_position(pos["id"], current_price, "stop_loss", mode="paper"))
        elif pos["take_profit"] and current_price >= pos["take_profit"]:
            closed.append(close_position(pos["id"], current_price, "take_profit", mode="paper"))
    return closed
