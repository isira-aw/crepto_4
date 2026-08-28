"""
Authenticated Binance SPOT trading client. Only imported/used when
config.LIVE_TRADING_ENABLED is True (see config.py's two-variable gate).

Everything here is deliberately minimal and spot-only: market buy (by quote
USDT amount) and market sell (by base asset quantity), plus the read-only
calls needed to size orders safely (account balance, symbol filters).
No OCO, no margin, no futures, no withdrawal endpoints -- those are simply
not implemented, so they can't be called by mistake.
"""
import hashlib
import hmac
import logging
import time
import urllib.parse
from typing import Optional

import httpx

from . import config

log = logging.getLogger("binance_trading")

_filters_cache: dict = {}


class BinanceTradingError(Exception):
    pass


def _sign(params: dict) -> str:
    query = urllib.parse.urlencode(params, doseq=True)
    signature = hmac.new(
        config.BINANCE_API_SECRET.encode("utf-8"), query.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"{query}&signature={signature}"


async def _signed_request(method: str, path: str, params: Optional[dict] = None) -> dict:
    if not (config.BINANCE_API_KEY and config.BINANCE_API_SECRET):
        raise BinanceTradingError("Binance API key/secret not configured")

    params = dict(params or {})
    params["timestamp"] = int(time.time() * 1000)
    params.setdefault("recvWindow", 5000)
    query = _sign(params)
    url = f"{config.BINANCE_REST_BASE}{path}?{query}"
    headers = {"X-MBX-APIKEY": config.BINANCE_API_KEY}

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.request(method, url, headers=headers)
        if resp.status_code >= 400:
            # Never include the secret in logs/exceptions; Binance's error body
            # only ever echoes back params we sent, not the key/secret.
            raise BinanceTradingError(f"Binance API error {resp.status_code}: {resp.text[:300]}")
        return resp.json()


async def get_account_balances() -> dict:
    """Returns {asset: {"free": float, "locked": float}} for the real account."""
    data = await _signed_request("GET", "/api/v3/account")
    return {
        b["asset"]: {"free": float(b["free"]), "locked": float(b["locked"])}
        for b in data.get("balances", [])
    }


async def get_symbol_filters(symbol: str) -> dict:
    """Public endpoint (no signing needed) but lives here since it's only used by live trading."""
    if symbol in _filters_cache:
        return _filters_cache[symbol]

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(f"{config.BINANCE_REST_BASE}/api/v3/exchangeInfo", params={"symbol": symbol})
        resp.raise_for_status()
        data = resp.json()

    sym_info = data["symbols"][0]
    filters = {f["filterType"]: f for f in sym_info["filters"]}
    lot = filters.get("LOT_SIZE", {})
    notional = filters.get("MIN_NOTIONAL") or filters.get("NOTIONAL", {})
    result = {
        "step_size": float(lot.get("stepSize", "0.000001")),
        "min_qty": float(lot.get("minQty", "0.000001")),
        "min_notional": float(notional.get("minNotional", config.LIVE_MIN_ORDER_NOTIONAL_USDT)),
        "base_asset": sym_info["baseAsset"],
        "quote_asset": sym_info["quoteAsset"],
    }
    _filters_cache[symbol] = result
    return result


def round_step(qty: float, step: float) -> float:
    if step <= 0:
        return qty
    precision = max(0, len(str(step).split(".")[-1].rstrip("0"))) if "." in str(step) else 0
    floored = (int(qty / step)) * step
    return round(floored, precision)


async def market_buy_by_quote(symbol: str, quote_usdt: float) -> dict:
    """
    Spend `quote_usdt` USDT buying `symbol` at market. Using quoteOrderQty
    avoids base-asset qty rounding on the buy side -- Binance handles it.
    Returns the actual fill: {qty, avg_price, quote_spent, fee_asset, order_id}.
    """
    params = {"symbol": symbol, "side": "BUY", "type": "MARKET", "quoteOrderQty": round(quote_usdt, 2)}
    resp = await _signed_request("POST", "/api/v3/order", params)
    return _parse_fill(resp)


async def market_sell_by_quantity(symbol: str, quantity: float) -> dict:
    filters = await get_symbol_filters(symbol)
    qty = round_step(quantity, filters["step_size"])
    if qty < filters["min_qty"] or qty <= 0:
        raise BinanceTradingError(f"Sell quantity {qty} below exchange minimum {filters['min_qty']}")
    params = {"symbol": symbol, "side": "SELL", "type": "MARKET", "quantity": qty}
    resp = await _signed_request("POST", "/api/v3/order", params)
    return _parse_fill(resp)


def _parse_fill(resp: dict) -> dict:
    executed_qty = float(resp.get("executedQty", 0))
    cumm_quote = float(resp.get("cummulativeQuoteQty", 0))
    avg_price = (cumm_quote / executed_qty) if executed_qty > 0 else 0.0
    total_fee = 0.0
    fee_asset = None
    for fill in resp.get("fills", []):
        total_fee += float(fill.get("commission", 0))
        fee_asset = fill.get("commissionAsset", fee_asset)
    return {
        "order_id": resp.get("orderId"),
        "qty": executed_qty,
        "avg_price": avg_price,
        "quote_spent": cumm_quote,
        "fee": total_fee,
        "fee_asset": fee_asset,
        "raw_status": resp.get("status"),
    }
