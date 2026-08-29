"""
The automation loop that ties everything together:
  price stream (instant) -> broadcast to frontend + check SL/TP
  candle close (every DECISION_TIMEFRAME_MINUTES) -> indicators -> Groq
    hybrid prediction -> pattern-ML vote -> risk-checked decision -> trade
    -> log predictions for later accuracy scoring -> broadcast everything

The PAPER ledger always runs (it's how you evaluate the model before
trusting it with anything real). If and only if config.LIVE_TRADING_ENABLED
is True (see config.py's two-variable gate), the exact same decision ALSO
drives a capped real-money live broker, in parallel, with its own small
sub-balance and its own daily/position limits.
"""
import asyncio
import datetime as dt
import logging
import time

from . import config, ledger, risk, accuracy, groq_engine, pattern_ml
from . import news as news_module
from .binance_feed import MultiTimeframeStore, stream_trade_price
from .broadcast import hub
from .decision import merge_signals
from .groq_engine import get_hybrid_prediction
from .indicators import analyze_timeframe, combine_timeframes, readings_to_dict
from .news import get_crypto_news, get_macro_news, articles_to_text

log = logging.getLogger("engine")

# 15m weighted up relative to 60m/240m so short-term momentum drives entries
# more, while the higher timeframes still act as a (softer) trend filter.
TF_WEIGHTS = {config.DECISION_TIMEFRAME_MINUTES: 1.5, 60: 0.5, 240: 0.3}
PRICE_BROADCAST_MIN_INTERVAL = 0.5  # seconds, throttle so we don't flood the socket on busy ticks
EQUITY_SNAPSHOT_INTERVAL = 60  # seconds

if config.LIVE_TRADING_ENABLED:
    from . import live_broker
    log.warning(
        "LIVE TRADING IS ARMED for %s. Real orders can be placed, capped at "
        "%.2f USDT total capital / %.0f%% per trade / %d trades per day. "
        "Kill switch file: %s",
        config.SYMBOL, config.MAX_LIVE_CAPITAL_USDT, config.MAX_LIVE_RISK_PER_TRADE_PCT,
        config.LIVE_MAX_TRADES_PER_DAY, config.KILL_SWITCH_PATH,
    )
else:
    live_broker = None


class TradingEngine:
    def __init__(self):
        self.symbol = config.SYMBOL
        self.timeframes = sorted({config.DECISION_TIMEFRAME_MINUTES, 60, 240})
        self.store = MultiTimeframeStore(self.symbol, self.timeframes, keep=200)
        self.stop_event = asyncio.Event()
        self._last_price_broadcast = 0.0
        self._last_equity_snapshot = 0.0
        self.last_decision: dict | None = None
        self.status = "starting"

    async def start(self):
        log.info("Bootstrapping market data for %s ...", self.symbol)
        await self.store.bootstrap()
        self.status = "running"
        await asyncio.gather(
            self._price_stream_task(),
            self._decision_loop_task(),
            self._housekeeping_task(),
        )

    def stop(self):
        self.stop_event.set()

    # ------------------------------------------------------------------ price stream
    async def _price_stream_task(self):
        def on_price(price: float):
            self.store.update_last_price(price)
            asyncio.create_task(self._on_price_tick(price))

        await stream_trade_price(self.symbol, on_price, self.stop_event)

    async def _on_price_tick(self, price: float):
        now = time.time()
        if now - self._last_price_broadcast >= PRICE_BROADCAST_MIN_INTERVAL:
            self._last_price_broadcast = now
            await hub.broadcast("price", {"symbol": self.symbol, "price": price,
                                           "ts": dt.datetime.utcnow().isoformat()})

        closed = ledger.check_stop_take_profit(self.symbol, price, mode="paper")
        if closed:
            await hub.broadcast("trade_closed", {"mode": "paper", "trades": closed})
            await self._broadcast_portfolio(price)

        if live_broker is not None:
            live_closed = await live_broker.check_live_stop_take_profit(self.symbol, price)
            if live_closed:
                await hub.broadcast("trade_closed", {"mode": "live", "trades": live_closed})
                await self._broadcast_portfolio(price)

        if now - self._last_equity_snapshot >= EQUITY_SNAPSHOT_INTERVAL:
            self._last_equity_snapshot = now
            equity = ledger.record_equity_snapshot(price, mode="paper")
            payload = {"mode": "paper", "equity_usdt": equity, "price": price,
                       "ts": dt.datetime.utcnow().isoformat()}
            await hub.broadcast("equity", payload)
            if live_broker is not None:
                live_equity = ledger.record_equity_snapshot(price, mode="live")
                await hub.broadcast("equity", {**payload, "mode": "live", "equity_usdt": live_equity})

        resolved = accuracy.resolve_due_predictions(price)
        if resolved:
            await hub.broadcast("accuracy", accuracy.accuracy_stats())

    # ------------------------------------------------------------------ decision loop
    async def _sleep_until_next_candle_close(self):
        tf_seconds = config.DECISION_TIMEFRAME_MINUTES * 60
        now = time.time()
        next_boundary = (int(now // tf_seconds) + 1) * tf_seconds
        await asyncio.sleep(max(1.0, next_boundary - now + 2))  # +2s buffer for Binance to close the candle

    async def _decision_loop_task(self):
        # Run one decision immediately on startup so the dashboard isn't empty, then align to candles.
        await self._run_decision_cycle()
        while not self.stop_event.is_set():
            await self._sleep_until_next_candle_close()
            if self.stop_event.is_set():
                break
            try:
                await self._run_decision_cycle()
            except Exception:  # noqa: BLE001
                log.exception("Decision cycle failed")

    async def _run_decision_cycle(self):
        for tf in self.timeframes:
            await self.store.refresh(tf)

        readings = {}
        for tf in self.timeframes:
            label = f"{tf}m"
            readings[label] = analyze_timeframe(self.store.frames[tf], label)

        weights = {f"{tf}m": w for tf, w in TF_WEIGHTS.items()}
        tech_bias, tech_score = combine_timeframes(readings, weights)

        crypto_articles = await get_crypto_news()
        macro_articles = await get_macro_news()
        crypto_text = articles_to_text(crypto_articles)
        macro_text = articles_to_text(macro_articles)

        groq_result = await get_hybrid_prediction(
            self.symbol, readings, tech_bias, tech_score, crypto_text, macro_text,
        )
        pattern_vote = await pattern_ml.get_live_vote(self.symbol)
        decision = merge_signals(tech_bias, tech_score, groq_result,
                                  pattern_vote["bias"], pattern_vote["confidence"])

        price_now = self.store.last_price or readings[f"{config.DECISION_TIMEFRAME_MINUTES}m"].close
        accuracy.record_predictions(self.symbol, price_now, decision["horizon_predictions"], decision["source"])
        # Pattern-ML predicts a single ~1h-ahead horizon; log it under its own
        # source so its own accuracy shows up alongside groq/technical-fallback.
        accuracy.record_predictions(self.symbol, price_now, [{
            "candles_ahead": config.HORIZONS_CANDLES[0],
            "bias": pattern_vote["bias"], "confidence": pattern_vote["confidence"],
            "rationale": f"Pattern-ML ({config.PATTERN_ML_CANDLE_INTERVAL_MINUTES}m auto-retrained model): "
                         f"{pattern_vote.get('detail', '')}",
        }], "pattern_ml")

        atr = readings[f"{config.DECISION_TIMEFRAME_MINUTES}m"].atr
        trade_event = self._maybe_trade_paper(decision, atr, price_now)
        live_trade_event = None
        if live_broker is not None:
            live_trade_event = await self._maybe_trade_live(decision, atr, price_now)

        self.last_decision = {
            "symbol": self.symbol, "price": price_now,
            "technical": readings_to_dict(readings),
            "decision": decision,
            "trade_event": trade_event,
            "live_trade_event": live_trade_event,
            "api_status": self._api_status_payload(),
            "ts": dt.datetime.utcnow().isoformat(),
        }
        await hub.broadcast("decision", self.last_decision)
        await self._broadcast_portfolio(price_now)

    @staticmethod
    def _api_status_payload() -> dict:
        return {
            "groq": groq_engine.get_status(),
            "news": news_module.get_status(),
            "pattern_ml": pattern_ml.get_status(),
        }

    def _maybe_trade_paper(self, decision: dict, atr: float, price_now: float) -> dict:
        symbol = self.symbol
        open_positions = ledger.get_open_positions(symbol, mode="paper")

        # Exit logic: bearish flip while holding -> close out (spot, no shorting).
        if open_positions and decision["final_bias"] == "DOWN" and decision["final_confidence"] >= config.MIN_CONFIDENCE_TO_TRADE:
            results = [ledger.close_position(pos["id"], price_now, "signal_exit", mode="paper") for pos in open_positions]
            return {"action": "EXIT_ON_SIGNAL", "results": results}

        allowed, why = risk.can_open_new_trade(symbol)
        if not allowed:
            return {"action": "NO_TRADE", "reason": why}
        if not risk.should_enter(decision["final_bias"], decision["final_confidence"]):
            return {"action": "NO_TRADE", "reason": "signal below entry threshold"}

        state = ledger.get_state(mode="paper")
        qty, stop_loss, take_profit = risk.compute_position_size(state["usdt_balance"], price_now, atr)
        if qty <= 0 or qty * price_now < 5:  # avoid dust-sized orders
            return {"action": "NO_TRADE", "reason": "computed position size too small"}

        try:
            result = ledger.open_position(
                symbol, qty, price_now, stop_loss, take_profit, decision["final_confidence"],
                f"entry: tech={decision['technical_bias']} groq={decision['groq_bias']}", mode="paper",
            )
            return {"action": "ENTER_LONG", **result, "stop_loss": stop_loss, "take_profit": take_profit}
        except ValueError as exc:
            return {"action": "NO_TRADE", "reason": str(exc)}

    async def _maybe_trade_live(self, decision: dict, atr: float, price_now: float) -> dict:
        symbol = self.symbol
        open_positions = ledger.get_open_positions(symbol, mode="live")

        if open_positions and decision["final_bias"] == "DOWN" and decision["final_confidence"] >= config.MIN_CONFIDENCE_TO_TRADE:
            results = []
            for pos in open_positions:
                try:
                    results.append(await live_broker.close_live_position(pos["id"], symbol, pos["qty"], "signal_exit"))
                except Exception as exc:  # noqa: BLE001
                    log.error("Live signal-exit failed for position #%d: %s", pos["id"], exc)
            return {"action": "EXIT_ON_SIGNAL", "results": results}

        if not risk.should_enter(decision["final_bias"], decision["final_confidence"]):
            return {"action": "NO_TRADE", "reason": "signal below entry threshold"}

        state = ledger.get_state(mode="live")
        notional, stop_loss, take_profit = live_broker.compute_live_position_size(state["usdt_balance"], price_now, atr)
        return await live_broker.open_live_position(
            symbol, notional, stop_loss, take_profit, decision["final_confidence"],
            f"entry: tech={decision['technical_bias']} groq={decision['groq_bias']}",
        )

    async def _broadcast_portfolio(self, price: float):
        await hub.broadcast("portfolio", self._portfolio_payload(price))

    def _portfolio_payload(self, price: float) -> dict:
        state = ledger.get_state(mode="paper")
        equity = state["usdt_balance"] + state["base_asset_qty"] * price
        payload = {
            "mode": "paper",
            "usdt_balance": state["usdt_balance"],
            "base_asset_qty": state["base_asset_qty"],
            "equity_usdt": equity,
            "open_positions": ledger.get_open_positions(self.symbol, mode="paper"),
            "trades_today": ledger.trades_today_count(mode="paper") // 2,
        }
        if live_broker is not None:
            live_state = ledger.get_state(mode="live")
            live_equity = live_state["usdt_balance"] + live_state["base_asset_qty"] * price
            payload["live"] = {
                "usdt_balance": live_state["usdt_balance"],
                "base_asset_qty": live_state["base_asset_qty"],
                "equity_usdt": live_equity,
                "open_positions": ledger.get_open_positions(self.symbol, mode="live"),
                "trades_today": ledger.trades_today_count(mode="live") // 2,
                "kill_switch_engaged": live_broker.kill_switch_engaged(),
            }
        return payload

    # ------------------------------------------------------------------ housekeeping
    async def _housekeeping_task(self):
        while not self.stop_event.is_set():
            await asyncio.sleep(30)
            if self.store.last_price:
                resolved = accuracy.resolve_due_predictions(self.store.last_price)
                if resolved:
                    await hub.broadcast("accuracy", accuracy.accuracy_stats())

    def snapshot(self) -> dict:
        price = self.store.last_price or 0.0
        return {
            "status": self.status,
            "symbol": self.symbol,
            "trading_mode": config.TRADING_MODE,
            "live_trading_enabled": config.LIVE_TRADING_ENABLED,
            "last_price": self.store.last_price,
            "market": self.store.snapshot(),
            "last_decision": self.last_decision,
            "portfolio": self._portfolio_payload(price),
            "recent_trades": ledger.recent_trades(20, mode="paper"),
            "live_trades": ledger.recent_trades(20, mode="live") if live_broker is not None else [],
            "equity_curve": ledger.equity_curve(200, mode="paper"),
            "live_equity_curve": ledger.equity_curve(200, mode="live") if live_broker is not None else [],
            "accuracy": accuracy.accuracy_stats(),
            "recent_predictions": accuracy.recent_predictions(20),
            "api_status": self._api_status_payload(),
        }
