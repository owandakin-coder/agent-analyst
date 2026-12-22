"""
Broker integrations for Alpaca paper/live trading and a local stub.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from execution_runtime import prepare_order, update_order
from notifications import send_operator_alert
from order_evidence import PROTECTIVE_STOP_PREFIX
from discovery.execution_costs import reference as execution_cost_reference
from discovery.execution_costs import positive as execution_cost_number

try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
    from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest, TrailingStopOrderRequest
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
    from alpaca.data.requests import StockLatestTradeRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    _ALPACA_AVAILABLE = True
except ImportError:
    TradingClient = None
    StockHistoricalDataClient = None
    GetOrdersRequest = None
    MarketOrderRequest = None
    TrailingStopOrderRequest = None
    OrderSide = None
    QueryOrderStatus = None
    TimeInForce = None
    StockBarsRequest = None
    StockLatestTradeRequest = None
    TimeFrame = None
    TimeFrameUnit = None
    _ALPACA_AVAILABLE = False

try:
    from config_loader import CFG
    LOG_FILE = str(Path(CFG.logs_dir) / "paper_orders.log")
    TRADES_CSV = "trades_history.csv"
    SUBMITTED_ORDERS_FILE = CFG.broker_submitted_orders_file
    DUPLICATE_WINDOW_DAYS = CFG.broker_duplicate_window_days
    RECENT_ORDERS_LIMIT = CFG.broker_recent_orders_limit
    NO_MARGIN = CFG.live_no_margin
    CASH_BUFFER_PCT = CFG.live_cash_buffer_pct
except Exception:
    LOG_FILE = "paper_orders.log"
    TRADES_CSV = "trades_history.csv"
    SUBMITTED_ORDERS_FILE = "logs/submitted_orders.json"
    DUPLICATE_WINDOW_DAYS = 1
    RECENT_ORDERS_LIMIT = 100
    NO_MARGIN = True
    CASH_BUFFER_PCT = 0.30

if os.getenv("ATZMA_LOAD_DOTENV", "").strip().lower() in {"1", "true", "yes"}:
    load_dotenv()

log = logging.getLogger("BrokerAPI")

PAPER_BASE_URL = "https://paper-api.alpaca.markets"
LIVE_BASE_URL = "https://api.alpaca.markets"


TRADE_MAX_AGE_SECONDS = 20
OPEN_ORDER_STATUSES = {"new", "accepted", "pending_new", "partially_filled", "accepted_for_bidding"}
MAX_QUOTE_SPREAD = 0.005


def _age_seconds(timestamp, now: datetime) -> float:
    if not isinstance(timestamp, datetime):
        return float("inf")
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return (now - timestamp).total_seconds()


class AlpacaBrokerAPI:
    broker_name = "alpaca"

    def __init__(self, paper: bool = True, auto_approve: bool = False):
        self.api_key = os.getenv("ALPACA_API_KEY", "")
        self.secret_key = os.getenv("ALPACA_SECRET_KEY", "")
        env_base_url = os.getenv("ALPACA_BASE_URL", "").strip()
        base_url = env_base_url or (PAPER_BASE_URL if paper else LIVE_BASE_URL)
        if paper and base_url.rstrip("/") == LIVE_BASE_URL:
            # A paper-intent session must never reach Alpaca's live endpoint,
            # even via a stray/misconfigured ALPACA_BASE_URL — this is the
            # last line of defense against accidental real-money execution.
            log.warning(
                "ALPACA_BASE_URL pointed at the live API while paper=True — forcing paper URL."
            )
            base_url = PAPER_BASE_URL
        self.base_url = base_url
        self.paper = paper
        self.auto_approve = auto_approve

        self._idempotency_path = Path(SUBMITTED_ORDERS_FILE)
        self._submitted_orders = self._load_submitted_orders()
        self._submitted_keys = set(self._submitted_orders.keys())
        self._last_snapshot: dict | None = None
        self._last_quotes_info: dict[str, dict] = {}

        self._validate_credentials()
        self._init_client()

        mode_label = "PAPER (virtual money)" if paper else "LIVE (REAL MONEY!)"
        log.info(
            "AlpacaBrokerAPI initialized | Mode: %s | auto_approve=%s | base_url=%s",
            mode_label,
            auto_approve,
            self.base_url,
        )

        if not paper:
            self._live_warning()

    def _validate_credentials(self):
        missing = []
        if not self.api_key:
            missing.append("ALPACA_API_KEY")
        if not self.secret_key:
            missing.append("ALPACA_SECRET_KEY")
        if missing:
            raise EnvironmentError(
                f"Missing environment variables: {missing}\n"
                "Copy .env.example to .env and fill in your Alpaca credentials."
            )

    def _init_client(self):
        if not _ALPACA_AVAILABLE:
            raise ImportError("alpaca-py is not installed. Run: pip install alpaca-py")
        self._trading = TradingClient(api_key=self.api_key, secret_key=self.secret_key, paper=self.paper)
        self._data = StockHistoricalDataClient(api_key=self.api_key, secret_key=self.secret_key)

    @staticmethod
    def _live_warning():
        print("\n" + "!" * 60)
        print("  WARNING: LIVE MODE - REAL MONEY AT RISK")
        print("  All orders will affect your real brokerage account.")
        print("!" * 60 + "\n")

    def buy(self, ticker: str, shares: float, price: float | None = None) -> dict:
        shares = max(1, int(shares))
        snapshot = self.reconcile_account_state()
        # Pre-flight guard against the broker's own buying_power — active
        # regardless of NO_MARGIN. On a cash account buying_power == cash,
        # so this is identical to the old cash-only check; on a margin
        # account it lets leverage through while still refusing an order
        # the broker would reject anyway, instead of relying on Alpaca's
        # own rejection after the fact (the "actively manage margin, don't
        # just react to liquidation" requirement).
        price_for_check = float(price or 0.0)
        if price_for_check <= 0:
            latest = self.get_latest_prices([ticker]).get(ticker, 0.0)
            price_for_check = float(latest or 0.0)
        required_cash = shares * max(price_for_check, 0.0)
        reserve_cash = max(0.0, float(snapshot.get("equity", 0.0)) * CASH_BUFFER_PCT)
        spendable = float(snapshot.get("cash", 0.0)) if NO_MARGIN else float(snapshot.get("buying_power", 0.0))
        available_cash = max(0.0, spendable - reserve_cash)
        if required_cash <= 0 or required_cash > available_cash:
            log.warning(
                "BUY rejected by cash guard: %s %s requires $%.2f, available $%.2f",
                shares,
                ticker,
                required_cash,
                available_cash,
            )
            return {
                "status": "REJECTED",
                "reason": "insufficient_cash",
                "required_cash": required_cash,
                "available_cash": available_cash,
            }
        order_info = {
            "side": "BUY",
            "ticker": ticker,
            "shares": shares,
            "price": price,
            "time": datetime.now(timezone.utc).isoformat(),
        }
        if not self._request_approval(order_info):
            return self._log_rejected(order_info)
        return self._submit_order(ticker, shares, "buy", price=price, account_snapshot=snapshot)

    def sell(self, ticker: str, shares: float, price: float | None = None) -> dict:
        shares = max(1, int(shares))
        snapshot = self.reconcile_account_state()
        held = snapshot["positions"].get(ticker, 0.0)
        if held <= 0:
            log.warning("SELL rejected: no position in %s", ticker)
            return {"status": "REJECTED", "reason": "no_position"}

        shares = min(shares, int(held))
        order_info = {
            "side": "SELL",
            "ticker": ticker,
            "shares": shares,
            "price": price,
            "time": datetime.now(timezone.utc).isoformat(),
        }
        if not self._request_approval(order_info):
            return self._log_rejected(order_info)
        return self._submit_order(ticker, shares, "sell", price=price, account_snapshot=snapshot)

    def hold(self, ticker: str):
        log.info("HOLD %s (no order submitted)", ticker)

    def _request_approval(self, order_info: dict) -> bool:
        msg = (
            f"\n>>> Order pending approval:\n"
            f"    {order_info['side']} {order_info['shares']} {order_info['ticker']}"
        )
        if order_info.get("price"):
            msg += f" @ ${order_info['price']:.2f}"
        msg += f"\n    Time: {order_info['time']}"

        self._notify_telegram(msg)

        if self.auto_approve:
            log.info(
                "AUTO-APPROVED: %s %s %s",
                order_info["side"],
                order_info["shares"],
                order_info["ticker"],
            )
            return True

        print(msg)
        try:
            response = input("    Approve? [y/N]: ").strip().lower()
        except EOFError:
            response = "n"

        approved = response in ("y", "yes")
        status = "APPROVED" if approved else "REJECTED"
        log.info("%s: %s %s %s", status, order_info["side"], order_info["shares"], order_info["ticker"])
        return approved

    def _submit_order(
        self,
        ticker: str,
        shares: int,
        side: str,
        price: float | None = None,
        account_snapshot: dict | None = None,
    ) -> dict:
        if shares <= 0:
            return {"status": "REJECTED", "reason": "invalid_shares"}

        key = self._order_key(ticker, side, shares)
        client_order_id = self._client_order_id_from_key(key)
        retry_id = self._retry_id_for_finished_sell(ticker, shares, client_order_id) if side == "sell" else None
        client_order_id = retry_id or client_order_id
        cost_reference = execution_cost_reference(price, getattr(self, "_last_quotes_info", {}).get(ticker, {}),
                                                 captured_at=datetime.now(timezone.utc).isoformat())
        order_ref = prepare_order({
            "broker_name": self.broker_name,
            "client_order_id": client_order_id,
            "ticker": ticker,
            "side": side.upper(),
            "shares": shares,
            "requested_price": price,
            "status": "created",
            "idempotency_key": key,
            "execution_reference": cost_reference,
        }) or {}

        duplicate = None if retry_id else self._check_duplicate_order(ticker, side, shares, client_order_id)
        if duplicate:
            update_order({
                "client_order_id": client_order_id,
                "status": "rejected",
                "event_type": "duplicate_blocked",
                "payload": {
                    "ticker": ticker,
                    "side": side.upper(),
                    "shares": shares,
                    "source": duplicate["source"],
                },
            })
            log.warning(
                "DUPLICATE ORDER BLOCKED | %s %s %s | source=%s",
                side.upper(),
                shares,
                ticker,
                duplicate["source"],
            )
            return {
                "status": "DUPLICATE_BLOCKED",
                "ticker": ticker,
                "side": side.upper(),
                "shares": shares,
                "source": duplicate["source"],
                "client_order_id": client_order_id,
            }

        snapshot = account_snapshot or self.reconcile_account_state()
        if side == "sell" and snapshot["positions"].get(ticker, 0.0) < shares:
            update_order({
                "client_order_id": client_order_id,
                "status": "rejected",
                "event_type": "insufficient_position",
                "payload": {
                    "ticker": ticker,
                    "side": side.upper(),
                    "shares": shares,
                },
            })
            log.warning("SELL rejected after reconciliation: insufficient shares in %s", ticker)
            return {"status": "REJECTED", "reason": "insufficient_position"}

        # A working backstop stop holds the shares (sell) and trips Alpaca's
        # wash-trade check (buy), so it goes first; the cycle re-places it.
        if not self._cancel_protective_stops(ticker):
            update_order({
                "client_order_id": client_order_id,
                "status": "rejected",
                "event_type": "protective_stop_still_working",
                "payload": {"ticker": ticker, "side": side.upper(), "shares": shares},
            })
            return {"status": "REJECTED", "reason": "protective_stop_not_cancelled", "ticker": ticker}

        alpaca_side = OrderSide.BUY if side == "buy" else OrderSide.SELL
        request = MarketOrderRequest(
            symbol=ticker,
            qty=int(shares),
            side=alpaca_side,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id,
        )

        try:
            update_order({
                "client_order_id": client_order_id,
                "status": "submit_requested",
                "event_type": "submit_requested",
                "payload": {
                    "ticker": ticker,
                    "side": side.upper(),
                    "shares": shares,
                    "requested_price": price,
                    "execution_reference": cost_reference,
                },
            })
            order = self._call_with_retry("submit_order", self._trading.submit_order, request)
            now_iso = datetime.now(timezone.utc).isoformat()
            result = {
                "order_id": str(order.id),
                "client_order_id": str(getattr(order, "client_order_id", client_order_id) or client_order_id),
                "status": str(order.status).split(".")[-1].lower(),
                "side": side.upper(),
                "ticker": ticker,
                "shares": shares,
                "filled_qty": float(getattr(order, "filled_qty", 0) or 0),
                "filled_avg_price": float(getattr(order, "filled_avg_price", 0) or 0),
                "time": now_iso,
            }
            update_order({
                "client_order_id": result["client_order_id"],
                "status": "submit_acknowledged",
                "event_type": "submit_acknowledged",
                "payload": result,
            })
            log.info(
                "ORDER SUBMITTED | %s %s %s | id=%s status=%s client_order_id=%s",
                side.upper(),
                shares,
                ticker,
                order.id,
                order.status,
                result["client_order_id"],
            )
            self._record_order_key(key, result)
            result = self._await_fill(result, price)
            self._write_log(result)
            return result
        except Exception as exc:
            update_order({
                "client_order_id": client_order_id,
                "status": "reconciliation_pending",
                "event_type": "submit_error",
                "payload": {
                    "ticker": ticker,
                    "side": side.upper(),
                    "shares": shares,
                    "error": str(exc),
                },
            })
            log.error("ORDER FAILED | %s %s %s | %s", side.upper(), shares, ticker, exc)
            return {"status": "ERROR", "error": str(exc)}

    def _await_fill(self, result: dict, requested_price: float | None) -> dict:
        """Waits briefly for the broker's execution report and records the real price.

        The acknowledgement of a market order carries no fill; without this the
        logs only ever held the price the decision was made on.
        """
        try:
            wait = float(os.getenv("ATZMA_FILL_WAIT_SECONDS", "10"))
        except ValueError:
            wait = 10.0
        deadline = time.monotonic() + max(0.0, wait)
        while result.get("status") in OPEN_ORDER_STATUSES and time.monotonic() < deadline:
            time.sleep(0.5)
            order = self.find_order_by_client_order_id(result["client_order_id"])
            if order is None:
                break
            status = str(getattr(order, "status", "")).split(".")[-1].lower()
            if status not in OPEN_ORDER_STATUSES | {"filled", "canceled", "expired", "rejected"}:
                break
            result = {**result, "status": status,
                      "filled_qty": float(getattr(order, "filled_qty", 0) or 0),
                      "filled_avg_price": float(getattr(order, "filled_avg_price", 0) or 0)}
        filled = float(result.get("filled_qty") or 0)
        fill_price = float(result.get("filled_avg_price") or 0)
        if filled <= 0 or fill_price <= 0:
            log.warning("ORDER NOT CONFIRMED | %s %s %s status=%s", result.get("side"),
                        result.get("shares"), result.get("ticker"), result.get("status"))
            return result
        requested = float(requested_price or 0)
        if requested > 0:
            # Positive = worse than the decision price (paid more, or received less).
            sign = 1.0 if result.get("side") == "BUY" else -1.0
            result["requested_price"] = requested
            result["slippage_bps"] = round(sign * (fill_price / requested - 1.0) * 10_000, 1)
        log.info("ORDER FILL | %s %s/%s %s | fill=$%.4f decision=$%.4f slippage_bps=%s status=%s order_id=%s",
                 result.get("side"), f"{filled:g}", result.get("shares"), result.get("ticker"), fill_price,
                 requested, result.get("slippage_bps"), result.get("status"), result.get("order_id"))
        state = "filled" if result.get("status") == "filled" else "partial_fill"
        try:
            update_order({"client_order_id": result["client_order_id"], "status": state,
                          "event_type": state, "order_id": result.get("order_id"), "payload": dict(result)})
        except Exception as exc:  # the server's reconciliation job picks it up
            log.warning("Could not record the fill: %s", exc)
        return result

    def _protective_stop_orders(self) -> list:
        orders = self.get_open_orders()
        return [o for o in orders
                if str(getattr(o, "client_order_id", "") or "").startswith(PROTECTIVE_STOP_PREFIX)]

    def _cancel_protective_stops(self, ticker: str) -> bool:
        """True when no backstop stop for the ticker is working any more."""
        try:
            stops = [o for o in self._protective_stop_orders() if getattr(o, "symbol", "") == ticker]
            if not stops:
                return True
            for order in stops:
                self._call_with_retry("cancel_order", self._trading.cancel_order_by_id, order.id)
            for _ in range(10):
                time.sleep(0.3)
                if not [o for o in self._protective_stop_orders() if getattr(o, "symbol", "") == ticker]:
                    return True
            log.warning("Backstop stop for %s is still working after cancel", ticker)
            return False
        except Exception as exc:
            # Let the order go to the broker, which refuses it if shares are held.
            log.warning("Could not check backstop stops for %s: %s", ticker, exc)
            return True

    def sync_protective_stops(self, positions: dict[str, float], trail_pct: float | None) -> list[dict]:
        """Keeps one GTC trailing-stop sell per holding at the broker.

        It runs inside Alpaca, so it still protects when this worker is down.
        trail_pct=None removes every backstop stop (feature switched off).
        """
        open_orders = list(self.get_open_orders())
        stops: dict[str, list] = {}
        busy: set[str] = set()
        for order in open_orders:
            symbol = getattr(order, "symbol", "")
            if str(getattr(order, "client_order_id", "") or "").startswith(PROTECTIVE_STOP_PREFIX):
                stops.setdefault(symbol, []).append(order)
            else:
                busy.add(symbol)
        wanted = {t: int(q) for t, q in positions.items() if trail_pct and int(q) >= 1 and t not in busy}
        changes: list[dict] = []
        for symbol, orders in stops.items():
            keep = len(orders) == 1 and int(float(getattr(orders[0], "qty", 0) or 0)) == wanted.get(symbol)
            if keep:
                wanted.pop(symbol)
                continue
            for order in orders:
                self._call_with_retry("cancel_order", self._trading.cancel_order_by_id, order.id)
                changes.append({"action": "cancel", "ticker": symbol})
            if symbol in wanted:
                wanted.pop(symbol)  # re-placed next cycle, once the cancel is done
        for symbol, qty in wanted.items():
            client_order_id = f"{PROTECTIVE_STOP_PREFIX}{symbol}-{int(time.time())}"
            request = TrailingStopOrderRequest(
                symbol=symbol, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.GTC,
                trail_percent=round(float(trail_pct) * 100, 2), client_order_id=client_order_id)
            self._call_with_retry("submit_order", self._trading.submit_order, request)
            changes.append({"action": "place", "ticker": symbol, "qty": qty, "trail_pct": trail_pct})
        for change in changes:
            log.info("BACKSTOP STOP | %s", change)
        return changes

    def _call_with_retry(self, label: str, fn, *args, **kwargs):
        last_exc = None
        for attempt in range(1, 4):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt == 3:
                    break
                delay = 0.25 * (2 ** (attempt - 1))
                log.warning("%s failed (attempt %s/3): %s", label, attempt, exc)
                time.sleep(delay)
        raise last_exc

    def _order_key(self, ticker: str, side: str, shares: int) -> str:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return f"{today}:{ticker}:{side.upper()}:{shares}"

    def _client_order_id_from_key(self, key: str) -> str:
        return f"ATZMA-{key.replace(':', '-')}"

    def _check_duplicate_order(self, ticker: str, side: str, shares: int, client_order_id: str) -> dict | None:
        key = self._order_key(ticker, side, shares)
        if key in self._submitted_keys:
            return {"source": "local_state"}

        try:
            order = self._find_matching_broker_order(ticker, side, shares, client_order_id)
        except Exception as exc:
            log.warning("Duplicate check against broker failed: %s", exc)
            raise RuntimeError("Broker duplicate check unavailable; submission blocked") from exc

        if order is not None:
            return {"source": "broker_history", "order_id": getattr(order, "id", None)}
        return None

    def _retry_id_for_finished_sell(self, ticker: str, shares: int, client_order_id: str) -> str | None:
        """A fresh client id when today's identical SELL has already ended.

        Duplicate protection exists to stop one instruction running twice. Once
        the earlier order is canceled, rejected or filled, it must not block a
        protective sell of shares that are still held. None keeps the guard.
        """
        if GetOrdersRequest is None or QueryOrderStatus is None:
            return None
        try:
            after = datetime.now(timezone.utc) - timedelta(days=max(DUPLICATE_WINDOW_DAYS, 1))
            request = GetOrdersRequest(status=QueryOrderStatus.ALL, limit=RECENT_ORDERS_LIMIT, after=after)
            orders = list(self._call_with_retry("get_orders", self._trading.get_orders, filter=request) or [])
        except Exception:
            return None  # the duplicate check below fails closed on the same error
        earlier = []
        for order in orders:
            cid = str(getattr(order, "client_order_id", "") or "")
            same_id = cid == client_order_id or cid.startswith(client_order_id + "-R")
            same_instruction = (
                getattr(order, "symbol", "") == ticker
                and str(getattr(order, "side", "")).split(".")[-1].upper() == "SELL"
                and int(float(getattr(order, "qty", 0) or 0)) == shares
                and not cid.startswith(PROTECTIVE_STOP_PREFIX)
                and (getattr(order, "submitted_at", None) is None
                     or self._same_utc_day(order.submitted_at, datetime.now(timezone.utc))))
            if same_id or same_instruction:
                earlier.append(order)
        finished = {"filled", "canceled", "cancelled", "expired", "rejected"}
        if not earlier or any(str(getattr(o, "status", "")).split(".")[-1].lower() not in finished for o in earlier):
            return None
        return f"{client_order_id}-R{len(earlier)}"

    def _find_matching_broker_order(self, ticker: str, side: str, shares: int, client_order_id: str):
        if GetOrdersRequest is None or QueryOrderStatus is None:
            return None

        after = datetime.now(timezone.utc) - timedelta(days=max(DUPLICATE_WINDOW_DAYS, 1))
        request = GetOrdersRequest(status=QueryOrderStatus.ALL, limit=RECENT_ORDERS_LIMIT, after=after)
        orders = self._call_with_retry("get_orders", self._trading.get_orders, filter=request)

        for order in orders or []:
            order_side = str(getattr(order, "side", "")).split(".")[-1].upper()
            order_symbol = getattr(order, "symbol", "")
            order_qty = int(float(getattr(order, "qty", 0) or 0))
            order_client_id = getattr(order, "client_order_id", "")
            if order_client_id == client_order_id:
                return order
            if str(order_client_id or "").startswith(PROTECTIVE_STOP_PREFIX):
                continue
            if order_symbol == ticker and order_side == side.upper() and order_qty == shares:
                submitted_at = getattr(order, "submitted_at", None)
                if submitted_at is None or self._same_utc_day(submitted_at, datetime.now(timezone.utc)):
                    return order
        return None

    def _same_utc_day(self, dt1, dt2: datetime) -> bool:
        if dt1 is None:
            return False
        if getattr(dt1, "tzinfo", None) is None:
            dt1 = dt1.replace(tzinfo=timezone.utc)
        return dt1.astimezone(timezone.utc).date() == dt2.astimezone(timezone.utc).date()

    def _load_submitted_orders(self) -> dict[str, dict]:
        try:
            if self._idempotency_path.exists():
                with open(self._idempotency_path, encoding="utf-8") as handle:
                    data = json.load(handle) or {}
                    if isinstance(data, dict):
                        return data
        except Exception as exc:
            log.warning("Could not load submitted order state: %s", exc)
        return {}

    def _save_submitted_orders(self):
        try:
            self._idempotency_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._idempotency_path, "w", encoding="utf-8") as handle:
                json.dump(self._submitted_orders, handle, ensure_ascii=True, indent=2, sort_keys=True)
        except Exception as exc:
            log.warning("Could not save submitted order state: %s", exc)

    def _record_order_key(self, key: str, result: dict):
        self._submitted_keys.add(key)
        self._submitted_orders[key] = {
            "time": result.get("time"),
            "ticker": result.get("ticker"),
            "side": result.get("side"),
            "shares": result.get("shares"),
            "client_order_id": result.get("client_order_id"),
            "order_id": result.get("order_id"),
            "status": result.get("status"),
        }
        self._submitted_orders = self._prune_submitted_orders(self._submitted_orders)
        self._submitted_keys = set(self._submitted_orders.keys())
        self._save_submitted_orders()

    def _prune_submitted_orders(self, submitted: dict[str, dict]) -> dict[str, dict]:
        cutoff = datetime.now(timezone.utc).date() - timedelta(days=max(DUPLICATE_WINDOW_DAYS, 1))
        kept: dict[str, dict] = {}
        for key, payload in submitted.items():
            key_date = key.split(":", 1)[0]
            try:
                day = datetime.strptime(key_date, "%Y-%m-%d").date()
            except ValueError:
                continue
            if day >= cutoff:
                kept[key] = payload
        return kept

    def get_account(self) -> dict:
        acc = self._call_with_retry("get_account", self._trading.get_account)
        return {
            "cash": float(acc.cash),
            "equity": float(acc.equity),
            "last_equity": float(getattr(acc, "last_equity", None) or acc.equity),
            "buying_power": float(acc.buying_power),
            "portfolio_value": float(acc.portfolio_value),
            "status": str(acc.status),
        }

    def get_cash(self) -> float:
        return self.get_account()["cash"]

    def get_open_orders(self) -> list:
        """Pending orders reserve risk; failure to read them must block execution."""
        request = GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
        return list(self._call_with_retry("get_open_orders", self._trading.get_orders, filter=request))

    def recent_sell_tickers(self, days: int) -> set[str]:
        """Symbols with a live or filled SELL order submitted in the last `days` days."""
        if GetOrdersRequest is None or QueryOrderStatus is None or days <= 0:
            return set()
        after = datetime.now(timezone.utc) - timedelta(days=days)
        request = GetOrdersRequest(status=QueryOrderStatus.ALL, limit=500, after=after)
        orders = self._call_with_retry("get_orders", self._trading.get_orders, filter=request)
        sold: set[str] = set()
        for order in orders or []:
            side = str(getattr(order, "side", "")).split(".")[-1].upper()
            status = str(getattr(order, "status", "")).split(".")[-1].lower()
            backstop = str(getattr(order, "client_order_id", "") or "").startswith(PROTECTIVE_STOP_PREFIX)
            if backstop and status != "filled":
                continue  # a waiting stop has sold nothing
            if side == "SELL" and status not in {"canceled", "cancelled", "expired", "rejected"}:
                sold.add(getattr(order, "symbol", ""))
        sold.discard("")
        return sold

    def get_positions(self) -> dict[str, float]:
        positions: dict[str, float] = {}
        try:
            for pos in self._call_with_retry("get_all_positions", self._trading.get_all_positions):
                symbol = getattr(pos, "symbol", None)
                qty = getattr(pos, "qty", None)
                if not symbol or qty in (None, ""):
                    continue
                positions[symbol] = float(qty)
        except Exception as exc:
            log.warning("Could not fetch positions: %s", exc)
            raise
        return positions

    def get_position_details(self) -> dict[str, dict]:
        details: dict[str, dict] = {}
        try:
            for pos in self._call_with_retry("get_all_positions", self._trading.get_all_positions):
                symbol = getattr(pos, "symbol", None)
                qty = getattr(pos, "qty", None)
                if not symbol or qty in (None, ""):
                    continue
                details[str(symbol)] = {
                    "qty": float(qty),
                    "avg_entry_price": float(getattr(pos, "avg_entry_price", 0.0) or 0.0),
                    "market_value": float(getattr(pos, "market_value", 0.0) or 0.0),
                    "unrealized_pl": float(getattr(pos, "unrealized_pl", 0.0) or 0.0),
                    "unrealized_plpc": float(getattr(pos, "unrealized_plpc", 0.0) or 0.0),
                    "side": str(getattr(pos, "side", "") or ""),
                }
        except Exception as exc:
            log.warning("Could not fetch position details: %s", exc)
            raise
        return details

    def reconcile_account_state(self) -> dict:
        try:
            account = self.get_account()
            positions = self.get_positions()
            snapshot = {
                "cash": account["cash"],
                "equity": account["equity"],
                "last_equity": account.get("last_equity", account["equity"]),
                "buying_power": account["buying_power"],
                "portfolio_value": account["portfolio_value"],
                "status": account["status"],
                "positions": positions,
                "position_details": self.get_position_details(),
                "as_of": datetime.now(timezone.utc).isoformat(),
            }
            self._last_snapshot = snapshot
            return snapshot
        except Exception:
            log.warning("Broker snapshot unavailable; execution must stop.")
            raise

    def get_latest_prices(self, tickers: list[str]) -> dict[str, float]:
        """Current price per ticker, from a real trade when one is recent.

        The paper feed is IEX only, whose top of book is thin: the bid/ask midpoint
        swung 3-7% between cycles. 2026-11-16 JPM traded 336.67-346.52 all day, yet the
        midpoint read 353.38 (setting a false trailing high) and later 329.73 (firing a
        false trailing stop). So: a trade at most TRADE_MAX_AGE_SECONDS old wins; else
        the midpoint if the spread is tight; else the midpoint marked reliable=False,
        and LiveTrader neither stops nor trades that ticker in this cycle.
        """
        prices: dict[str, float] = {}
        # A failed refresh must not retain receipts from an earlier fetch.
        self._last_quotes_info = {}
        quotes, trades = {}, {}
        try:
            request = StockLatestQuoteRequest(symbol_or_symbols=tickers)
            quotes = self._call_with_retry("get_stock_latest_quote", self._data.get_stock_latest_quote, request) or {}
        except Exception as exc:
            log.warning("Could not fetch prices: %s", exc)
        if StockLatestTradeRequest is not None:
            try:
                request = StockLatestTradeRequest(symbol_or_symbols=tickers)
                trades = self._call_with_retry("get_stock_latest_trade", self._data.get_stock_latest_trade, request) or {}
            except Exception as exc:
                log.warning("Could not fetch latest trades: %s", exc)
        observed = datetime.now(timezone.utc)
        for ticker in tickers:
            quote = quotes.get(ticker) if hasattr(quotes, "get") else None
            trade = trades.get(ticker) if hasattr(trades, "get") else None
            bid = float(getattr(quote, "bid_price", 0.0) or 0.0)
            ask = float(getattr(quote, "ask_price", 0.0) or 0.0)
            trade_price = float(getattr(trade, "price", 0.0) or 0.0)
            trade_time = getattr(trade, "timestamp", None)
            reliable = True
            if trade_price > 0 and _age_seconds(trade_time, observed) <= TRADE_MAX_AGE_SECONDS:
                price, timestamp, source = trade_price, trade_time, "alpaca_latest_trade"
            elif bid > 0 or ask > 0:
                price = (bid + ask) / 2 if bid > 0 and ask > 0 else (ask or bid)
                timestamp, source = getattr(quote, "timestamp", None), "alpaca_latest_quote"
                reliable = bid > 0 and ask > 0 and (ask - bid) / price <= MAX_QUOTE_SPREAD
            elif trade_price > 0:
                # No quote at all: the old trade is the only evidence; its own
                # timestamp lets the freshness guard judge it.
                price, timestamp, source = trade_price, trade_time, "alpaca_latest_trade"
            else:
                continue
            prices[ticker] = price
            self._last_quotes_info[ticker] = {
                "price": price,
                "timestamp": timestamp.isoformat() if hasattr(timestamp, "isoformat") else (str(timestamp) if timestamp else None),
                "observed_at": observed.isoformat(),
                "source": source,
                "reliable": reliable,
                "bid": execution_cost_number(bid),
                "ask": execution_cost_number(ask),
                "quote_timestamp": (getattr(quote, "timestamp", None).isoformat()
                                    if hasattr(getattr(quote, "timestamp", None), "isoformat") else None),
                "quote_feed": "unspecified",
            }
        return prices

    def get_latest_quotes_info(self, tickers: list[str]) -> dict[str, dict]:
        self.get_latest_prices(tickers)
        return {ticker: dict(self._last_quotes_info.get(ticker, {})) for ticker in tickers}

    def get_historical_bars(
        self,
        tickers: list[str],
        *,
        start: str,
        end: str,
        timeframe=None,
        limit: int | None = None,
    ):
        import pandas as pd

        if not tickers:
            return {}
        if timeframe is None:
            timeframe = TimeFrame(1, TimeFrameUnit.Day) if TimeFrame and TimeFrameUnit else "1Day"

        request = StockBarsRequest(
            symbol_or_symbols=tickers,
            timeframe=timeframe,
            start=start,
            end=end,
            limit=limit,
            adjustment="raw",
            feed="iex" if self.paper else None,
        )
        barset = self._call_with_retry("get_stock_bars", self._data.get_stock_bars, request)
        raw_map = getattr(barset, "data", None) or {}
        frames = {}
        for ticker in tickers:
            ticker_bars = raw_map.get(ticker) or []
            if not ticker_bars:
                continue
            rows = []
            for bar in ticker_bars:
                rows.append({
                    "timestamp": getattr(bar, "timestamp", None),
                    "Open": float(getattr(bar, "open", 0.0) or 0.0),
                    "High": float(getattr(bar, "high", 0.0) or 0.0),
                    "Low": float(getattr(bar, "low", 0.0) or 0.0),
                    "Close": float(getattr(bar, "close", 0.0) or 0.0),
                    "Volume": float(getattr(bar, "volume", 0.0) or 0.0),
                })
            frame = pd.DataFrame(rows)
            if frame.empty:
                continue
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
            frame = frame.set_index("timestamp").sort_index()
            frame.index = frame.index.tz_convert(None)
            frames[ticker] = frame[["Open", "High", "Low", "Close", "Volume"]]
        return frames

    def get_fill_activities(self, after: str, *, max_pages: int = 100) -> list[dict]:
        """Fetch complete FILL history or raise; the page budget is not a network deadline."""
        if type(max_pages) is not int or not 1 <= max_pages <= 100:
            raise ValueError("Fill history page budget must be an integer from 1 to 100")
        fills: list[dict] = []
        token = None
        seen: dict[str, str] = {}
        cursors: set[str] = set()
        for _ in range(max_pages):
            params = {"after": after, "direction": "asc", "page_size": 100}
            if token:
                params["page_token"] = token
            page = self._call_with_retry("fill_activities", self._trading.get,
                                         "/account/activities/FILL", params)
            if not isinstance(page, list) or len(page) > 100:
                raise ValueError("Invalid fill history page; history is incomplete")
            added = 0
            for row in page:
                if not isinstance(row, dict):
                    raise ValueError("Invalid fill history record")
                identity = row.get("id")
                if not isinstance(identity, str) or not identity.strip():
                    raise ValueError("Invalid fill history record identity")
                try:
                    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                except (TypeError, ValueError) as exc:
                    raise ValueError("Invalid fill history record content") from exc
                if identity in seen:
                    if seen[identity] != canonical:
                        raise ValueError("Conflicting fill history records")
                    continue
                seen[identity] = canonical
                fills.append(row)
                added += 1
            if page and not added:
                raise ValueError("Fill history page did not advance")
            if len(page) < 100:
                return fills
            token = page[-1]["id"]
            if token in cursors:
                raise ValueError("Fill history cursor repeated")
            cursors.add(token)
        raise ValueError("Fill history page budget exhausted; history is incomplete")

    def find_order_by_client_order_id(self, client_order_id: str):
        try:
            return self._call_with_retry(
                "get_order_by_client_id",
                self._trading.get_order_by_client_id,
                client_order_id,
            )
        except Exception:
            return None

    def is_market_open(self) -> bool:
        try:
            return bool(self._call_with_retry("get_clock", self._trading.get_clock).is_open)
        except Exception:
            return False

    def next_market_open(self) -> datetime | None:
        try:
            return self._call_with_retry("get_clock", self._trading.get_clock).next_open
        except Exception:
            return None

    def cancel_all_orders(self):
        try:
            self._call_with_retry("cancel_orders", self._trading.cancel_orders)
            log.info("All open orders cancelled.")
        except Exception as exc:
            log.warning("Could not cancel orders: %s", exc)

    def get_account_summary(self) -> dict:
        snapshot = self.reconcile_account_state()
        return {"mode": "PAPER" if self.paper else "LIVE", "auto_approve": self.auto_approve, **snapshot}

    def _get_held_shares(self, ticker: str) -> float:
        return self.get_positions().get(ticker, 0.0)

    def _notify_telegram(self, message: str):
        send_operator_alert(message, markdown=False)

    def _log_rejected(self, order_info: dict) -> dict:
        result = {**order_info, "status": "REJECTED_BY_USER"}
        self._write_log(result)
        return result

    def _write_log(self, entry: dict):
        log.info("TRADE RECORD | %s", entry)
        try:
            Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=True) + "\n")
        except Exception as exc:
            log.warning("Failed to write to trade audit log (%s): %s", LOG_FILE, exc)
        self._write_csv(entry)

    def _write_csv(self, entry: dict):
        fieldnames = ["time", "side", "ticker", "shares", "price", "order_id", "client_order_id", "status"]
        write_header = not os.path.exists(TRADES_CSV)
        try:
            with open(TRADES_CSV, "a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
                writer.writerow({key: entry.get(key, "") for key in fieldnames})
        except Exception as exc:
            log.warning("Failed to write trade to CSV (%s): %s", TRADES_CSV, exc)


class BrokerAPIStub:
    broker_name = "stub"

    def __init__(self, account_id: str = "PAPER_ACCOUNT_001"):
        self.account_id = account_id
        self.positions: dict[str, float] = {}
        self.cash = 0.0
        self.margin_multiplier = 1.0
        self.order_counter = 0
        log.info("[STUB] BrokerAPIStub initialized. Account: %s", account_id)

    def set_margin_multiplier(self, multiplier: float):
        """Simulate a margin account whose buying_power = cash * multiplier
        (e.g. 2.0 for Reg-T standard margin). Default 1.0 = cash account."""
        self.margin_multiplier = float(multiplier)

    def buy(self, ticker: str, shares: float, price: float) -> dict:
        self.order_counter += 1
        order_id = f"STUB-{self.order_counter:06d}"
        self.positions[ticker] = self.positions.get(ticker, 0.0) + shares
        self.cash -= shares * price
        return {
            "order_id": order_id,
            "status": "FILLED_STUB",
            "side": "BUY",
            "ticker": ticker,
            "shares": shares,
            "price": price,
            "filled_qty": shares,
            "filled_avg_price": price,
        }

    def sell(self, ticker: str, shares: float, price: float) -> dict:
        held = self.positions.get(ticker, 0.0)
        shares = min(shares, held)
        if shares <= 0:
            return {"status": "REJECTED", "reason": "no_position"}
        self.order_counter += 1
        order_id = f"STUB-{self.order_counter:06d}"
        self.positions[ticker] = max(0.0, held - shares)
        self.cash += shares * price
        return {
            "order_id": order_id,
            "status": "FILLED_STUB",
            "side": "SELL",
            "ticker": ticker,
            "shares": shares,
            "price": price,
            "filled_qty": shares,
            "filled_avg_price": price,
        }

    def hold(self, ticker: str):
        log.info("[STUB] HOLD %s", ticker)

    def get_cash(self) -> float:
        return self.cash

    def set_cash(self, amount: float):
        self.cash = amount

    def get_positions(self) -> dict:
        return dict(self.positions)

    def get_position_details(self) -> dict[str, dict]:
        return {
            ticker: {
                "qty": float(qty),
                "avg_entry_price": 0.0,
                "market_value": 0.0,
                "unrealized_pl": 0.0,
                "unrealized_plpc": 0.0,
                "side": "long",
            }
            for ticker, qty in self.positions.items()
        }

    def reconcile_account_state(self) -> dict:
        cash = self.get_cash()
        positions = self.get_positions()
        equity = cash
        return {
            "cash": cash,
            "equity": equity,
            "buying_power": cash * self.margin_multiplier,
            "portfolio_value": equity,
            "status": "ACTIVE",
            "positions": dict(positions),
            "position_details": self.get_position_details(),
            "as_of": datetime.now(timezone.utc).isoformat(),
        }

    def is_market_open(self) -> bool:
        return True

    def get_latest_prices(self, tickers: list[str]) -> dict[str, float]:
        return {}

    def get_latest_quotes_info(self, tickers: list[str]) -> dict[str, dict]:
        return {}

    def find_order_by_client_order_id(self, client_order_id: str):
        return None

    def get_account(self) -> dict:
        snapshot = self.reconcile_account_state()
        return {
            "cash": snapshot["cash"],
            "equity": snapshot["equity"],
            "buying_power": snapshot["buying_power"],
            "portfolio_value": snapshot["portfolio_value"],
            "status": snapshot["status"],
        }

    def get_account_summary(self) -> dict:
        return {"mode": "STUB", "cash": self.cash, "positions": self.positions}


BrokerAPI = BrokerAPIStub
