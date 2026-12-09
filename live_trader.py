"""
live_trader.py
==============
לולאת המסחר החי (Live / Paper-Live).
מחבר את מודל ה-RL לממשק Alpaca ומריץ מחזורי החלטה יומיים.

⚠️  לצרכי מחקר בלבד. כל פעולה על כסף אמיתי באחריות המשתמש.
"""

from __future__ import annotations

import json
import hashlib
import time
import logging
import os
import pickle
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from control_plane import can_trade, load_control_state
from decision_journal import write_last_decision
from execution_runtime import load_execution_state, save_execution_state
import risk_state
import model_registry
from research_lab import evaluate_shadows, positive_action_weights
from order_evidence import PROTECTIVE_STOP_PREFIX, confirmed_fill, requires_reconciliation
from execution_runtime import emit_execution_event, emit_risk_event
from multi_agent import MultiAgentDecisionEngine, TREND_HISTORY_ROWS
from research_agents import ResearchAgentPanel
from notifications import send_operator_alert
from regime_detector import RegimeDetector
from alternative_data import AlternativeDataFetcher, enrich_observation

if TYPE_CHECKING:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from broker_api import AlpacaBrokerAPI
    from risk_manager import RiskManager
    from data_manager import DataManager
    from ensemble_agent import EnsembleAgent

log = logging.getLogger("LiveTrader")

# Before the first Paper order of this account; the one-time fill backfill starts here.
FILL_HISTORY_START = "2026-01-01"


def _fail_closed_control_enabled() -> bool:
    return os.getenv("ATZMA_FAIL_CLOSED_CONTROL", "1").strip().lower() not in {"0", "false", "no"}


def _require_fresh_quotes() -> bool:
    return os.getenv("ATZMA_REQUIRE_FRESH_QUOTES", "1").strip().lower() not in {"0", "false", "no"}


def _fresh_quote_max_age_seconds() -> int:
    try:
        return max(5, int(os.getenv("ATZMA_MAX_QUOTE_AGE_SECONDS", "60")))
    except Exception:
        return 60


def _daily_realized_loss_limit() -> float:
    try:
        return max(0.0, float(os.getenv("ATZMA_DAILY_REALIZED_LOSS_LIMIT", "2500")))
    except Exception:
        return 2500.0


def _daily_unrealized_loss_limit() -> float:
    try:
        return max(0.0, float(os.getenv("ATZMA_DAILY_UNREALIZED_LOSS_LIMIT", "4000")))
    except Exception:
        return 4000.0

def _entries_paused() -> bool:
    """Owner pause: no new buys, protective sells keep running."""
    override = os.getenv("ATZMA_ENTRIES_PAUSED", "").strip().lower()
    if override:
        return override not in {"0", "false", "no"}
    return bool(ENTRIES_PAUSED)


def _core_weight() -> float:
    """Share of the whole account held in the core ticker; 0 = no core."""
    override = os.getenv("ATZMA_CORE_WEIGHT", "").strip()
    try:
        value = float(override) if override else float(CORE_WEIGHT)
    except ValueError:
        return 0.0
    return value if 0.0 < value < 1.0 else 0.0


# ─── קבועים (מ-config.yaml) ─────────────────────────────────────────────────
try:
    from config_loader import CFG as _CFG
    WINDOW_SIZE = _CFG.window_size
    MIN_DATA_DAYS = max(_CFG.live_min_data_days, WINDOW_SIZE * 7)
    BUY_THRESHOLD = _CFG.live_buy_threshold
    SELL_THRESHOLD = _CFG.live_sell_threshold
    MAX_CONCENTRATION = _CFG.live_max_concentration
    MAX_GROSS_EXPOSURE = _CFG.live_max_gross_exposure
    MAX_POSITIONS = _CFG.live_max_positions
    MAX_SINGLE_ORDER_NOTIONAL_PCT = _CFG.live_max_single_order_notional_pct
    CASH_BUFFER_PCT = _CFG.live_cash_buffer_pct
    STOP_LOSS_PCT = _CFG.live_stop_loss_pct
    APPROVAL_RULE = _CFG.live_approval_rule
    REENTRY_COOLDOWN_DAYS = _CFG.live_reentry_cooldown_days
    SIGNAL_SOURCE = _CFG.live_signal_source
    ENTRIES_PAUSED = _CFG.live_entries_paused
    CORE_TICKER = _CFG.live_core_ticker
    CORE_WEIGHT = _CFG.live_core_weight
    CORE_BAND = _CFG.live_core_band
    BUY_SIZING = _CFG.live_buy_sizing
    BROKER_STOPS = _CFG.live_broker_stops
    BROKER_STOP_PCT = _CFG.live_broker_stop_pct
    RESEARCH_AGENT_COUNT = _CFG.get("research_agents", "count", default=0)
    NO_MARGIN = _CFG.live_no_margin
    AUTO_DELEVERAGE = _CFG.live_auto_deleverage
    PRICE_MIN = _CFG.live_price_min
    PRICE_MAX = _CFG.live_price_max
    DEFAULT_POLL_SECONDS = _CFG.live_poll_seconds
    MARKET_OPEN_BUFFER_MINUTES = _CFG.live_market_open_buffer_minutes
    MIN_TRADE_VALUE = _CFG.min_trade_value
    MODEL_DIR = _CFG.model_dir
except Exception:
    RESEARCH_AGENT_COUNT = 0
    WINDOW_SIZE = 30
    MIN_DATA_DAYS = 200
    BUY_THRESHOLD = 0.05
    SELL_THRESHOLD = -0.05
    MAX_CONCENTRATION = 0.30
    MAX_GROSS_EXPOSURE = 0.65
    MAX_POSITIONS = 8
    MAX_SINGLE_ORDER_NOTIONAL_PCT = 0.04
    CASH_BUFFER_PCT = 0.05
    STOP_LOSS_PCT = 0.08
    APPROVAL_RULE = "unanimous"
    REENTRY_COOLDOWN_DAYS = 3
    SIGNAL_SOURCE = "model"
    # Without a readable config the safe choice is no new exposure.
    ENTRIES_PAUSED = True
    CORE_TICKER = "SPY"
    CORE_WEIGHT = 0.0
    CORE_BAND = 0.10
    BUY_SIZING = "spread"
    BROKER_STOPS = False
    BROKER_STOP_PCT = 0.08
    NO_MARGIN = True
    AUTO_DELEVERAGE = True
    PRICE_MIN = 1.0
    PRICE_MAX = 10_000.0
    DEFAULT_POLL_SECONDS = 60
    MARKET_OPEN_BUFFER_MINUTES = 5
    MIN_TRADE_VALUE = 500.0
    MODEL_DIR = "models"


def _resolve_model_version() -> str:
    """Identifies which trained model is actually running a cycle.

    An explicit ATZMA_MODEL_VERSION env var always wins (lets an operator
    pin/label a specific deploy). Otherwise fall back to the trained_at
    timestamp main.py stamps into training_meta.pkl at training time, so
    decision snapshots stop saying "unknown" for every single cycle.
    """
    override = os.getenv("ATZMA_MODEL_VERSION", "").strip()
    if override:
        return override
    meta_path = os.path.join(MODEL_DIR, "training_meta.pkl")
    try:
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        trained_at = meta.get("trained_at")
        if trained_at:
            return str(trained_at)
    except Exception:
        pass
    return "unknown"


FEATURE_COLS   = [    # פיצ'רים שהמודל ראה באימון – חייב להתאים ל-DataManager
    "returns", "log_returns",
    "price_to_ma20", "price_to_ma50", "ma_cross",
    "rsi", "macd_hist", "boll_pct", "boll_width",
    "atr_pct", "volume_ratio", "volatility_20",
]


# ══════════════════════════════════════════════════════════════════════════════
class LiveTrader:
    """
    מנהל מחזור ה-RL בזמן אמת:
    1. שולף נתונים היסטוריים עדכניים
    2. בונה תצפית (observation)
    3. מקבל החלטה מהמודל
    4. מתרגם לפקודות ברוקר
    5. מפעיל ניהול סיכונים
    6. שולח לברוקר (עם/בלי אישור)
    """

    # Tickers whose current price is not trustworthy; set per cycle.
    _unreliable_tickers: frozenset = frozenset()
    # Why new buys are refused in this cycle (empty = allowed). Sells are never
    # blocked by these: they only reduce exposure.
    _entry_blocks: tuple = ()
    # Tickers with a sell already sent in this cycle, and whether any sell is
    # still unconfirmed (no buys until the account is known again).
    _exiting_tickers: frozenset = frozenset()
    _unsettled_sell: bool = False

    def __init__(
        self,
        model: "PPO | EnsembleAgent",
        broker: "AlpacaBrokerAPI",
        data_manager: "DataManager",
        risk_manager: "RiskManager",
        vec_norm: "VecNormalize | None",
        tickers: list[str],
        initial_capital: float = 100_000.0,
    ):
        self.model          = model
        self.broker         = broker
        self.data_manager   = data_manager
        self.risk_manager   = risk_manager
        self.vec_norm       = vec_norm      # None when using EnsembleAgent
        self.tickers        = tickers
        self.initial_capital = initial_capital
        self.num_stocks     = len(tickers)

        # Detect ensemble mode (EnsembleAgent has its own normalisation)
        self._is_ensemble = hasattr(model, "members")
        if SIGNAL_SOURCE == "trend":
            # Kelly sizing scales a model's action by its own track record. The
            # rules-based action carries no confidence, so it is sized by the caps
            # (per-order, concentration, gross, cash buffer) and the regime
            # multiplier instead; Kelly would shrink every buy below the threshold.
            risk_manager.use_kelly = False
        self._model_version = _resolve_model_version()

        # Regime detection + alternative data
        self._regime_detector = RegimeDetector()
        self._research_agents = ResearchAgentPanel(RESEARCH_AGENT_COUNT)
        self._multi_agent = MultiAgentDecisionEngine(
            buy_threshold=BUY_THRESHOLD,
            sell_threshold=SELL_THRESHOLD,
            stop_loss_pct=STOP_LOSS_PCT,
            approval_rule=APPROVAL_RULE,
        )
        self._alt_fetcher     = AlternativeDataFetcher()
        self.last_cycle_result: dict | None = None

        # מעקב שווי תיק
        self._peak_net_worth = initial_capital

        # Per-stock trailing stop-loss tracking
        self._entry_prices:   dict[str, float] = {}
        self._trailing_highs: dict[str, float] = {}   # max price since entry
        self._unreliable_tickers: set[str] = set()    # wide quote, no recent trade
        self.stop_loss_pct: float = STOP_LOSS_PCT
        self._alert_days: dict[str, str] = {}
        risk_state.restore(self, load_execution_state())

    # ── Core holding ─────────────────────────────────────────────────────────
    # The account is two sleeves: a core ticker bought and held at a fixed share,
    # and the rules-based system, which manages everything else exactly as if the
    # core money were not there. Its sizing, caps, stops and exposure reduction
    # never see or sell the core. Account-level breakers (daily loss, drawdown
    # halt) still measure the whole account and still block the core's buys.
    def _core(self) -> str | None:
        return CORE_TICKER if _core_weight() > 0 and CORE_TICKER in self.tickers else None

    def _satellite(self, positions: dict[str, float]) -> dict[str, float]:
        core = self._core()
        return {t: q for t, q in positions.items() if t != core}

    def _portfolio_market_value(self, prices: dict[str, float], positions: dict[str, float]) -> float:
        """Market value of what the system manages; the core holding is left out."""
        core = self._core()
        return float(sum(max(0.0, positions.get(t, 0.0)) * max(0.0, prices.get(t, 0.0))
                         for t in self.tickers if t != core))

    def _rebalance_core(self, prices: dict[str, float], cash: float, positions: dict[str, float],
                        equity: float, order_events: list[dict]) -> tuple[float, bool]:
        """Buys or trims the core once it is further than the band from its target share.

        Updates positions in place. Returns (cash, system_may_buy). The system may
        not buy while the core is still under its lower band (it comes first for
        cash, so the system never spends the core's money) or an order is unconfirmed.
        """
        core = self._core()
        if core is None or equity <= 0:
            return cash, True
        price = prices.get(core, 0.0)
        held = max(0.0, positions.get(core, 0.0))
        weight = _core_weight()
        share = held * max(0.0, price) / equity
        funded = share >= weight - CORE_BAND
        if price <= 0 or core in self._unreliable_tickers:
            log.warning("Core %s: no reliable price, no core order this cycle.", core)
            return cash, funded
        pending, buys_blocked = self._pending_order_symbols()
        log.info("Core %s | $%.0f = %.1f%% of the account (target %.0f%% +/- %.0f)",
                 core, held * price, share * 100, weight * 100, CORE_BAND * 100)
        if core in pending:
            return cash, False
        if share > weight + CORE_BAND:
            side, shares = "sell", int((held * price - weight * equity) / price)
        elif not funded:
            if buys_blocked or self._entry_blocks:
                return cash, False
            budget = min(weight * equity - held * price, cash - equity * CASH_BUFFER_PCT)
            if budget < MIN_TRADE_VALUE:
                log.info("Core %s: only $%.0f free after the cash buffer; not buying.", core, max(0.0, budget))
                return cash, False
            side, shares = "buy", int(budget / price)
        else:
            return cash, True
        if shares < 1:
            return cash, funded
        log.info("Core %s -> %s %s @ $%.2f", core, side.upper(), shares, price)
        result = self._place_order(side, core, shares, price)
        order_events.append({"event_type": "core_rebalance", **result})
        filled, fill_price = confirmed_fill(result)
        if filled > 0:
            signed = filled if side == "buy" else -filled
            positions[core] = max(0.0, held + signed)
            cash -= signed * fill_price
        settled = not requires_reconciliation(result)
        if not settled and side == "sell":
            self._unsettled_sell = True
        funded = positions.get(core, held) * price / equity >= weight - CORE_BAND
        return cash, settled and funded

    def _apply_signal_source(self, raw_action: np.ndarray, fresh_data: dict, positions: dict) -> np.ndarray:
        """The model's raw action, or the rules-based trend action when configured."""
        if SIGNAL_SOURCE != "trend":
            return raw_action
        from trend_signal import trend_actions
        core = self._core()
        usable = {t: df for t, df in fresh_data.items() if t != core}
        return trend_actions(usable, self.tickers, self._satellite(positions), top_n=MAX_POSITIONS)

    def _recent_sell_tickers(self) -> set[str]:
        """Tickers the broker shows as sold inside the cooldown window.

        Read from broker history, not process memory: every cycle is a fresh
        process. A failed lookup returns an empty set (no extra block); the
        order path already fails closed on broker errors.
        """
        if REENTRY_COOLDOWN_DAYS <= 0 or not hasattr(self.broker, "recent_sell_tickers"):
            return set()
        try:
            return set(self.broker.recent_sell_tickers(REENTRY_COOLDOWN_DAYS))
        except Exception as exc:
            log.warning("Re-entry cooldown lookup failed: %s", exc)
            return set()

    def _active_positions_count(self, positions: dict[str, float]) -> int:
        return sum(1 for qty in self._satellite(positions).values() if qty and qty > 0)

    def _auto_deleverage_if_needed(
        self,
        prices: dict[str, float],
        positions: dict[str, float],
        cash: float,
        net_worth_total: float,
        order_events: list[dict],
    ) -> tuple[float, dict[str, float]]:
        if not AUTO_DELEVERAGE or net_worth_total <= 0:
            return cash, positions

        reserve_cash = net_worth_total * CASH_BUFFER_PCT
        market_value = self._portfolio_market_value(prices, positions)
        gross_exposure = market_value / net_worth_total if net_worth_total > 0 else 0.0
        needs_deleverage = (NO_MARGIN and cash < reserve_cash) or gross_exposure > MAX_GROSS_EXPOSURE
        if not needs_deleverage:
            return cash, positions

        details = self.broker.get_position_details() if hasattr(self.broker, "get_position_details") else {}
        ranking: list[tuple[float, str, float, float]] = []
        for ticker, held in self._satellite(positions).items():
            price = prices.get(ticker, 0.0)
            if held <= 0 or price <= 0:
                continue
            unrealized = float((details.get(ticker) or {}).get("unrealized_pl", 0.0))
            ranking.append((unrealized, ticker, held, price))

        ranking.sort(key=lambda item: item[0])
        for _, ticker, held, price in ranking:
            market_value = self._portfolio_market_value(prices, positions)
            gross_exposure = market_value / net_worth_total if net_worth_total > 0 else 0.0
            if cash >= reserve_cash and gross_exposure <= MAX_GROSS_EXPOSURE:
                break
            shares_to_sell = max(1, int(np.ceil(held * 0.25)))
            log.warning(
                "AUTO-DELEVERAGING %s: selling %s shares to restore cash/exposure limits.",
                ticker,
                shares_to_sell,
            )
            result = self._place_order("sell", ticker, shares_to_sell, price)
            order_events.append({"event_type": "auto_deleverage", **result})
            filled, fill_price = confirmed_fill(result)
            positions[ticker] = max(0.0, positions.get(ticker, 0.0) - filled)
            cash += filled * fill_price
            if requires_reconciliation(result):
                self._unsettled_sell = True
                break

        return cash, positions

    # ──────────────────────────────────────────────────────────────────────────
    # לולאה ראשית
    # ──────────────────────────────────────────────────────────────────────────

    def run_loop(self, poll_seconds: int = DEFAULT_POLL_SECONDS):
        """
        לולאה אינסופית: בכל פעם שהשוק פתוח – מריץ החלטה אחת ומחכה ליום הבא.

        Parameters
        ----------
        poll_seconds : int
            כמה שניות לחכות בין בדיקות האם השוק פתוח.
        """
        log.info("Live trading loop started. Press Ctrl+C to stop.")
        self._notify_startup()
        try:
            while True:
                try:
                    if self.broker.is_market_open():
                        log.info("Market is OPEN – running decision cycle.")
                        self.run_once()
                        # ישן עד לפתיחת השוק הבאה (+ 5 דקות חיץ)
                        sleep_secs = self._seconds_until_next_open(
                            buffer_minutes=MARKET_OPEN_BUFFER_MINUTES
                        )
                        log.info(
                            f"Decision executed. Sleeping {sleep_secs/3600:.1f}h "
                            f"until next market open."
                        )
                        time.sleep(sleep_secs)
                    else:
                        next_open = self.broker.next_market_open()
                        log.info(
                            f"Market CLOSED. Next open: {next_open}. "
                            f"Checking again in {poll_seconds}s."
                        )
                        time.sleep(poll_seconds)

                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    log.error(f"Unexpected error in live loop: {exc}", exc_info=True)
                    log.info(f"Retrying in {poll_seconds}s ...")
                    time.sleep(poll_seconds)

        except KeyboardInterrupt:
            log.info("Live loop stopped by user (Ctrl+C).")
        finally:
            self._notify_shutdown()

    def run_once(self):
        self.last_cycle_result = None
        self._latest_research_samples = []
        self._latest_account_sample = None
        try:
            return self._run_cycle()
        finally:
            # Persist even on an aborted cycle or a partial execution. State
            # writes are fenced by the database lease/version check.
            save_execution_state(risk_state.snapshot(self))

    def _run_cycle(self):
        """
        מחזור החלטה יחיד:
        בנה תצפית → חזה פעולה → בדוק סיכון → שלח פקודות.
        """
        # ── נתונים עדכניים ──────────────────────────────────────────────────
        emit_execution_event("execution_started", {"tickers": self.tickers, "initial_capital": self.initial_capital})
        blocks: list[str] = []
        self._entry_blocks = blocks
        self._exiting_tickers = set()
        self._unsettled_sell = False
        if _entries_paused():
            blocks.append("owner_pause")
        # Set by the worker when the server allows only risk-reducing orders.
        server_block = os.getenv("ATZMA_ENTRIES_BLOCKED", "").strip()
        if server_block:
            blocks.append(server_block)
        try:
            state = load_control_state()
            allowed, reason = can_trade(state)
            emit_execution_event("control_validated", {
                "allowed": allowed,
                "reason": reason,
                "mode": state.get("mode"),
                "trading_enabled": state.get("trading_enabled"),
                "emergency_stop": state.get("emergency_stop"),
                "command_version": state.get("command_version"),
            })
        except Exception as exc:
            log.warning(f"Control plane unavailable: {exc}")
            allowed, reason = (False, "control_plane_unavailable") if _fail_closed_control_enabled() else (True, None)

        if not allowed and reason == "paused":
            blocks.append("control_paused")
        elif not allowed:
            # Emergency stop is the operator's "send nothing" switch. Without the
            # control plane it cannot be ruled out, so that also sends nothing.
            status = "emergency stop" if reason == "emergency_stop" else "paused"
            if reason == "control_plane_unavailable":
                status = "control plane unavailable"
            log.warning(f"Trading skipped by control plane: {status}")
            emit_execution_event("execution_blocked", {"reason": reason or status})
            self._alert(
                f"control_{reason}",
                f"⏸ *Agent skipped* — control plane is {status}. No orders, including protective sells.\n"
                f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            )
            return

        log.info("Fetching latest market data ...")
        try:
            fresh_data = self._fetch_fresh_data()
        except Exception as exc:
            # Stops need only live prices and the stored highs, so keep going.
            log.error(f"Failed to fetch data: {exc}")
            self._alert("market_data", f"⚠️ Market history unavailable: {exc}. Protective sells only.")
            fresh_data = {}
            blocks.append("market_data_unavailable")

        # ── מחירים נוכחיים ──────────────────────────────────────────────────
        current_prices = self.broker.get_latest_prices(self.tickers)
        quote_info = self.broker.get_latest_quotes_info(self.tickers) if hasattr(self.broker, "get_latest_quotes_info") else {}
        if _require_fresh_quotes():
            # Price and exchange timestamp must describe the same receipt.
            current_prices = {t: info.get("price", 0) for t, info in quote_info.items()}
        if not current_prices:
            current_prices = {
                t: float(fresh_data[t]["close"].iloc[-1])
                for t in self.tickers if t in fresh_data
            }
        current_prices = self.validate_prices(current_prices, fresh_data)
        stale: set[str] = set()
        if not self._quotes_are_fresh(quote_info, current_prices):
            stale = {t for t in self.tickers if not self._quotes_are_fresh(quote_info, current_prices, [t])}
            stale = stale or set(self.tickers)
            blocks.append("stale_quotes")
        self._execution_quotes = quote_info
        self._unreliable_tickers = {t for t, info in quote_info.items() if info.get("reliable") is False} | stale
        if self._unreliable_tickers:
            log.warning("Unreliable quotes, no stops or orders this cycle: %s", sorted(self._unreliable_tickers))
        log.info(f"Prices: {current_prices}")

        # ── שווי תיק עדכני ──────────────────────────────────────────────────
        snapshot = self._reconcile_snapshot()
        if snapshot is None:
            return

        positions = snapshot["positions"]
        cash      = snapshot["cash"]
        buying_power = float(snapshot.get("buying_power", cash) or cash)
        if stale and not any(positions.get(t, 0.0) > 0 and t not in self._unreliable_tickers for t in self.tickers):
            emit_execution_event("execution_aborted", {"reason": "stale_quotes", "quotes": quote_info})
            log.error("Aborting execution due to stale or missing live quotes.")
            return
        self._log_broker_fills()
        self._hydrate_entry_state_from_broker(positions, snapshot, current_prices)
        self._clamp_trailing_highs(fresh_data, current_prices)
        net_worth = float(snapshot["equity"] if snapshot.get("equity") is not None else cash + sum(
            positions.get(t, 0.0) * current_prices.get(t, 0.0) for t in self.tickers))
        if not np.isfinite(net_worth) or not np.isfinite(cash):
            emit_execution_event("execution_aborted", {"reason": "invalid_account_equity"})
            return
        strategy_config_hash = self._strategy_config_hash()
        self._latest_account_sample = {"observed_at": datetime.now(timezone.utc).isoformat(),
            "strategy_config_hash": strategy_config_hash, "signal_source": SIGNAL_SOURCE,
            "equity": net_worth, "cash": cash, "source": "paper_broker_snapshot",
            "model_id": model_registry.artifact_id(Path(MODEL_DIR)),
            "gross_exposure": max(0.0, (net_worth - cash) / net_worth) if net_worth > 0 else None,
            "benchmark_price": current_prices.get("SPY"), "cashflow_adjusted": False}
        if net_worth <= 0:
            emit_execution_event("execution_aborted", {"reason": "nonpositive_account_equity"})
            return
        self.risk_manager.peak_value = max(self.risk_manager.peak_value, self._peak_net_worth)
        self.risk_manager.decay_peak(net_worth, datetime.now(timezone.utc).date())
        self._peak_net_worth = max(self.risk_manager.peak_value, net_worth)
        drawdown = (self._peak_net_worth - net_worth) / (self._peak_net_worth + 1e-9)

        log.info(
            f"Portfolio | Net Worth: ${net_worth:,.0f} | "
            f"Cash: ${cash:,.0f} | Drawdown: {drawdown:.1%}"
        )

        # ── ניהול סיכונים ───────────────────────────────────────────────────
        prev_halted = self.risk_manager.is_halted
        risk_level  = self.risk_manager.update(net_worth)
        emit_risk_event("risk_updated", {"risk_level": risk_level.value, "drawdown": drawdown, "net_worth": net_worth})
        if self._enforce_daily_loss_limits(snapshot, net_worth):
            emit_risk_event("daily_loss_breached", {
                "net_worth": net_worth,
                "drawdown": drawdown,
            })
            blocks.append("daily_loss_limit")
            log.warning("Daily loss circuit breaker triggered. No new buys; protective sells stay active.")
            self._alert("daily_loss", f"🚨 Daily loss limit hit. Net worth ${net_worth:,.0f}. "
                                      "New buys stopped; protective sells stay active.")
        if self.risk_manager.is_halted:
            blocks.append("drawdown_halt")
            log.warning("TRADING HALTED by RiskManager. No new buys; protective sells stay active.")
            if not prev_halted:
                self._notify_halt(net_worth, drawdown)
            emit_risk_event("risk_halted", {"drawdown": drawdown, "net_worth": net_worth})

        # ── Protective sells, before anything that can fail ──────────────────
        self._update_trailing_highs(positions, current_prices)
        # Save protection levels BEFORE any broker mutation.
        save_execution_state(risk_state.snapshot(self))
        protective_events: list[dict] = []
        sold_before = dict(positions)
        cash, positions = self._run_protective_exits(current_prices, cash, positions, protective_events)
        if positions != sold_before:
            refreshed = self._reconcile_snapshot()
            if refreshed is None:
                return self._protective_result(protective_events, net_worth, cash, blocks)
            cash = refreshed["cash"]
            buying_power = float(refreshed.get("buying_power", cash) or cash)
            positions.update(refreshed["positions"])
        if blocks:
            log.warning("New buys blocked this cycle: %s", ", ".join(blocks))
            emit_execution_event("entries_blocked", {"reasons": list(blocks)})
        if not fresh_data:
            self._sync_broker_stops(positions)
            return self._protective_result(protective_events, net_worth, cash, blocks)

        # ── Regime detection ─────────────────────────────────────────────────
        regime_signal = self._detect_regime(fresh_data)
        if regime_signal is not None:
            multiplier = regime_signal.regime.position_multiplier()
            self.risk_manager.set_regime_multiplier(multiplier)
            log.info(
                f"Regime: {regime_signal.regime.value} "
                f"(conf={regime_signal.confidence:.0%}, multiplier={multiplier}) | "
                f"{regime_signal.description}"
            )
            emit_execution_event("regime_detected", {
                "regime": regime_signal.regime.value,
                "confidence": regime_signal.confidence,
                "description": regime_signal.description,
            })

        # ── Alternative data ─────────────────────────────────────────────────
        alt_data = self._alt_fetcher.fetch_all()

        # ── תצפית למודל ─────────────────────────────────────────────────────
        obs = self._build_observation(fresh_data, cash, net_worth, drawdown)
        if obs is None:
            log.error("Could not build observation. Skipping cycle.")
            return self._protective_result(protective_events, net_worth, cash, blocks)

        # ── חיזוי פעולה ─────────────────────────────────────────────────────
        # NOTE: enrich_observation (alt data features) is only appended AFTER
        # normalisation, and only when the model was trained with those extra
        # features (i.e. after a retrain that includes alt-data in obs space).
        # The current deployed model was trained on the original 183-feature obs,
        # so we skip enrichment here to avoid shape mismatch with VecNormalize.
        # Alt data still influences decisions via the regime multiplier above.
        if self._is_ensemble:
            # EnsembleAgent handles normalisation internally per member
            raw_action = self.model.predict(obs[np.newaxis], deterministic=True)
            log.info(f"Ensemble vote summary: {self.model.vote_summary(obs[np.newaxis])}")
        else:
            obs_norm = self.vec_norm.normalize_obs(obs[np.newaxis])  # (1, W, F)
            raw_action, _ = self.model.predict(obs_norm, deterministic=True)
        raw_action = np.array(raw_action).flatten()
        if raw_action.size != self.num_stocks or not np.isfinite(raw_action).all() or (np.abs(raw_action) > 1).any():
            emit_execution_event("execution_aborted", {"reason": "invalid_model_action"})
            return self._protective_result(protective_events, net_worth, cash, blocks)

        raw_action = self._apply_signal_source(raw_action, fresh_data, positions)
        decision_bundle = self._multi_agent.evaluate(
            tickers=self.tickers,
            fresh_data=fresh_data,
            raw_action=raw_action,
            regime_signal=regime_signal,
            positions=self._satellite(positions),
            entry_prices=self._entry_prices,
            trailing_highs=self._trailing_highs,
            current_drawdown=drawdown,
        )
        action = decision_bundle.final_action_vector(self.tickers)
        log.info("Multi-agent summary: %s", decision_bundle.top_summary())
        emit_execution_event("decision_ready", {
            "strategy_config_hash": strategy_config_hash,
            "signal_source": SIGNAL_SOURCE,
            "approval_rule": APPROVAL_RULE,
            "regime": decision_bundle.regime,
            "strategy_mode": decision_bundle.strategy_mode,
            "summary": decision_bundle.top_summary(),
            "decisions": [decision.as_dict() for decision in decision_bundle.decisions],
            "research_agents": self._research_agents.evaluate(fresh_data),
        })

        # התאמת גודל פוזיציה לפי סיכון (with regime multiplier + kelly + correlation)
        price_history = {t: fresh_data[t]["close"] for t in self.tickers if t in fresh_data}
        unscaled = action
        action = self.risk_manager.scale_action(
            action,
            tickers=self.tickers,
            price_history=price_history,
        )
        if self.risk_manager.is_halted:
            # scale_action zeroes everything when halted; exits must survive.
            action = np.minimum(unscaled, 0.0)
        log.info(f"Scaled action: {action.round(3)}")

        # Every independent strategy trades only in a simulated shadow ledger.
        from model_registry import shadow_predictions, artifact_id
        comparators = {}
        for name, prediction in shadow_predictions(fresh_data, obs).items():
            bundle = self._multi_agent.evaluate(tickers=self.tickers, fresh_data=fresh_data,
                raw_action=prediction, regime_signal=regime_signal, positions=self._satellite(positions),
                entry_prices=self._entry_prices, trailing_highs=self._trailing_highs, current_drawdown=drawdown)
            scaled = self.risk_manager.scale_action(bundle.final_action_vector(self.tickers), tickers=self.tickers, price_history=price_history)
            comparators[name] = positive_action_weights(self.tickers, scaled)
        self._shadow_portfolios, research_samples = evaluate_shadows(
            self._shadow_portfolios, fresh_data, current_prices,
            positive_action_weights(self.tickers, action), comparators)
        champion_id = artifact_id(Path(MODEL_DIR))
        for sample in research_samples:
            sample["champion_id"] = champion_id
            sample["decision_regime"] = decision_bundle.regime
        self._latest_research_samples = research_samples
        self._update_trailing_highs(positions, current_prices)
        # Save protection levels and shadow marks BEFORE any broker mutation.
        save_execution_state(risk_state.snapshot(self))

        # ── המרה לפקודות ────────────────────────────────────────────────────
        # Shadow portfolios above keep the strategy's own view; the real orders
        # lose their buy side while entries are blocked.
        orders_action = np.minimum(action, 0.0) if blocks else action
        core_events: list[dict] = []
        cash_before_core = cash
        cash, system_may_buy = self._rebalance_core(current_prices, cash, positions, net_worth, core_events)
        buying_power = max(0.0, buying_power - max(0.0, cash_before_core - cash))
        if not system_may_buy:
            orders_action = np.minimum(orders_action, 0.0)      # exits still run
        broker_orders = protective_events + core_events + (
            self._execute_actions(orders_action, current_prices, cash, positions, buying_power) or [])
        self._sync_broker_stops(positions)
        self.last_cycle_result = {
            "strategy_config_hash": strategy_config_hash,
            "signal_source": SIGNAL_SOURCE,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": champion_id,
            "strategy_version": os.getenv("ATZMA_STRATEGY_VERSION", "default"),
            "regime": decision_bundle.regime,
            "strategy_mode": decision_bundle.strategy_mode,
            "net_worth": float(net_worth),
            "cash": float(cash),
            "drawdown": float(drawdown),
            "risk_level": self.risk_manager.risk_level.value,
            "market_data_source": "alpaca_latest_quote",
            "broker_snapshot_hash": self._snapshot_hash(snapshot),
            "market_snapshot_hash": self._snapshot_hash({"prices": current_prices, "quotes": quote_info}),
            "feature_snapshot_hash": self._snapshot_hash({"tickers": self.tickers, "observation": obs.tolist()}),
            "research_samples": research_samples,
            "broker_snapshot": snapshot,
            "market_snapshot": self._build_market_snapshot(fresh_data, current_prices, quote_info),
            "feature_snapshot": {
                "observation": obs.tolist(),
                "tickers": list(self.tickers),
                "window_size": WINDOW_SIZE,
                "feature_columns": list(FEATURE_COLS),
            },
            "raw_action": [float(x) for x in raw_action.tolist()],
            "scaled_action": [float(x) for x in action.tolist()],
            "summary": decision_bundle.top_summary(),
            "decisions": [decision.as_dict() for decision in decision_bundle.decisions],
            "broker_orders": broker_orders,
            "entry_blocks": list(blocks),
        }
        write_last_decision(self.last_cycle_result)

        # ── דוח יומי לטלגרם ─────────────────────────────────────────────────
        self._send_daily_summary(net_worth, cash, drawdown, action, current_prices, decision_bundle)
        emit_execution_event("execution_completed", {"summary": self.last_cycle_result.get("summary"), "broker_orders": broker_orders})
        return self.last_cycle_result

    def _protective_result(self, events: list[dict], net_worth: float, cash: float, blocks: list[str]) -> dict | None:
        """Result of a cycle that ended before a decision. None when nothing was sent."""
        if not events:
            return None
        self.last_cycle_result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": f"protective sells only: {len(events)} order(s)",
            "net_worth": float(net_worth), "cash": float(cash),
            "broker_orders": events, "entry_blocks": list(blocks),
        }
        emit_execution_event("execution_completed", {"summary": self.last_cycle_result["summary"], "broker_orders": events})
        return self.last_cycle_result

    def _log_broker_fills(self) -> None:
        """Once a day, writes the broker's own execution records to the log.

        The first run records the whole history; later runs the last week. These
        lines are the authoritative buy and sell prices (scripts/reconcile_fills.py
        compares them with what the agent logged).
        """
        fetch = getattr(self.broker, "get_fill_activities", None)
        today = datetime.now(timezone.utc).date()
        if not callable(fetch) or self._alert_days.get("fills_logged") == today.isoformat():
            return
        backfilled = "fills_backfilled" in self._alert_days
        after = (today - timedelta(days=7)).isoformat() if backfilled else FILL_HISTORY_START
        try:
            fills = fetch(after)
            for fill in fills:
                record = {key: fill.get(key) for key in (
                    "id", "order_id", "transaction_time", "symbol", "side", "qty", "price", "type")}
                log.info("BROKER FILL | %s", json.dumps(record, default=str, sort_keys=True))
        except Exception as exc:
            log.warning("Could not read broker fill history: %s", exc)
            return
        log.info("BROKER FILLS COMPLETE | since=%s count=%s", after, len(fills))
        self._alert_days["fills_logged"] = today.isoformat()
        self._alert_days["fills_backfilled"] = self._alert_days.get("fills_backfilled", today.isoformat())

    def _sync_broker_stops(self, positions: dict[str, float]) -> None:
        """Backstop stop orders at the broker (off unless live.broker_stops)."""
        sync = getattr(self.broker, "sync_protective_stops", None)
        if not callable(sync):
            return
        try:
            sync(self._satellite(positions), BROKER_STOP_PCT if BROKER_STOPS else None)
        except Exception as exc:
            log.warning("Broker stop sync failed: %s", exc)
            self._alert("broker_stops", f"⚠️ Broker stop orders could not be updated: {exc}")

    def _seconds_until_next_open(self, buffer_minutes: int = 5) -> float:
        """מחשב שניות עד לפתיחת השוק הבאה (+ חיץ בדקות)."""
        try:
            next_open = self.broker.next_market_open()
            if next_open is not None:
                now = datetime.now(timezone.utc)
                if next_open.tzinfo is None:
                    next_open = next_open.replace(tzinfo=timezone.utc)
                delta = (next_open - now).total_seconds() + buffer_minutes * 60
                return max(delta, 60.0)
        except Exception as exc:
            log.warning(f"Could not get next market open: {exc}")
        # fallback: 23 שעות
        return 23 * 3600

    # ──────────────────────────────────────────────────────────────────────────
    # שליפת נתונים היסטוריים עדכניים
    # ──────────────────────────────────────────────────────────────────────────

    def _fetch_fresh_data(self) -> dict[str, pd.DataFrame]:
        """
        מוריד MIN_DATA_DAYS+ ימים של נתונים היסטוריים (מ-yfinance)
        ומחשב פיצ'רים. זהו אותו DataManager שהשתמשנו בו באימון.
        """
        from zoneinfo import ZoneInfo
        today = datetime.now(ZoneInfo("America/New_York")).date()
        end = today.isoformat()
        # Calendar days are not processed trading rows. Two years leave room
        # for weekends, holidays and feature warm-up before a 200-session trend.
        days_back = max(int(MIN_DATA_DAYS * 1.3), 730)
        start = (today - timedelta(days=days_back)).isoformat()

        # עדכון טמפורלי של DataManager
        self.data_manager.start = start
        self.data_manager.end   = end
        try:
            data = self.data_manager.load_all(force_download=True)
        except Exception as exc:
            log.warning("Primary market data fetch failed: %s. Trying broker bars fallback.", exc)
            data = {}

        required_rows = max(WINDOW_SIZE, TREND_HISTORY_ROWS)
        missing = [
            ticker for ticker in self.tickers
            if ticker not in data or data[ticker] is None or len(data[ticker]) < required_rows
        ]
        if missing:
            log.warning("Market data missing/incomplete for %s. Backfilling from broker bars.", missing)
            fallback = self._fetch_broker_feature_data(start=start, end=end, tickers=missing)
            data.update(fallback)
        incomplete = [ticker for ticker in self.tickers
                      if ticker not in data or data[ticker] is None or len(data[ticker]) < required_rows]
        if incomplete:
            raise ValueError(f"Insufficient processed history ({required_rows} rows required): {incomplete}")
        return data

    def _fetch_broker_feature_data(self, *, start: str, end: str, tickers: list[str]) -> dict[str, pd.DataFrame]:
        get_bars = getattr(self.broker, "get_historical_bars", None)
        compute_features = getattr(self.data_manager, "_compute_features", None)
        if not callable(get_bars) or not callable(compute_features):
            return {}

        frames = get_bars(tickers, start=start, end=end)
        featured: dict[str, pd.DataFrame] = {}
        for ticker, raw in frames.items():
            if raw is None or raw.empty:
                continue
            try:
                featured[ticker] = compute_features(raw.copy(), ticker)
            except Exception as exc:
                log.warning("Broker bar feature build failed for %s: %s", ticker, exc)
        return featured

    def validate_prices(
        self,
        prices: dict[str, float],
        fresh_data: dict[str, pd.DataFrame],
        min_price: float = PRICE_MIN,
        max_price: float = PRICE_MAX,
    ) -> dict[str, float]:
        """
        בודק מחירים חריגים ומחליף ב-fallback (סגירה אחרונה מהנתונים).
        מחיר תקין: min_price <= price <= max_price.
        """
        validated = {}
        for ticker, price in prices.items():
            if min_price <= price <= max_price:
                validated[ticker] = price
            else:
                # fallback: מחיר סגירה אחרון מה-fresh_data
                fallback = None
                if ticker in fresh_data and not fresh_data[ticker].empty:
                    fallback = float(fresh_data[ticker]["close"].iloc[-1])
                if fallback and min_price <= fallback <= max_price:
                    log.warning(
                        f"PRICE INVALID: {ticker}=${price:.2f} out of "
                        f"[{min_price}, {max_price}]. Using fallback ${fallback:.2f}."
                    )
                    validated[ticker] = fallback
                else:
                    log.warning(
                        f"PRICE INVALID: {ticker}=${price:.2f}, no valid fallback. Skipping."
                    )
        return validated

    def _quotes_are_fresh(self, quote_info: dict[str, dict], prices: dict[str, float],
                          tickers: list[str] | None = None) -> bool:
        if not _require_fresh_quotes():
            return True
        if not prices:
            return False
        now = datetime.now(timezone.utc)
        max_age = _fresh_quote_max_age_seconds()
        for ticker in (self.tickers if tickers is None else tickers):
            if ticker not in prices:
                return False
            try:
                if not np.isfinite(float(prices[ticker])) or float(prices[ticker]) <= 0:
                    return False
            except (TypeError, ValueError):
                return False
            info = quote_info.get(ticker) or {}
            try:
                if float(info.get("price", 0)) != float(prices[ticker]):
                    return False
            except (TypeError, ValueError):
                return False
            # Download time does not establish the age of the exchange quote.
            candidates = [info.get("timestamp")]
            fresh = False
            for candidate in candidates:
                if not candidate:
                    continue
                try:
                    quote_time = datetime.fromisoformat(str(candidate).replace("Z", "+00:00"))
                except Exception:
                    continue
                if quote_time.tzinfo is None:
                    quote_time = quote_time.replace(tzinfo=timezone.utc)
                age = (now - quote_time.astimezone(timezone.utc)).total_seconds()
                if 0 <= age <= max_age:
                    fresh = True
                    break
            if not fresh:
                return False
        return True

    # ──────────────────────────────────────────────────────────────────────────
    # בניית תצפית
    # ──────────────────────────────────────────────────────────────────────────

    def _build_observation(
        self,
        data: dict[str, pd.DataFrame],
        cash: float,
        net_worth: float,
        drawdown: float,
    ) -> np.ndarray | None:
        """
        בונה מטריצת תצפית (window_size, num_stocks * features + 3)
        בדיוק כפי שה-TradingEnvironment בונה אותה בזמן אימון.
        """
        frames = []
        for ticker in self.tickers:
            df = data.get(ticker)
            if df is None or len(df) < WINDOW_SIZE:
                log.error(f"Not enough data for {ticker}: {len(df) if df is not None else 0} rows")
                return None

            # בחר עמודות קיימות בלבד
            available = [c for c in FEATURE_COLS if c in df.columns]
            if len(available) < len(FEATURE_COLS):
                missing = set(FEATURE_COLS) - set(available)
                log.warning(f"Missing features for {ticker}: {missing}")

            slice_df = df[available].iloc[-WINDOW_SIZE:].copy()

            # Match TradingEnvironment's float32 population standard deviation.
            # pandas.std() defaults to ddof=1 and changed every nonconstant
            # feature relative to the observations used during training.
            values = np.ascontiguousarray(slice_df.to_numpy(dtype=np.float32))
            np.nan_to_num(values, nan=0.0, copy=False)
            normed = (values - values.mean(axis=0)) / (values.std(axis=0) + 1e-9)
            frames.append(normed)

        if not frames:
            return None

        # פיצ'רי תיק (3 ערכים): cash_ratio, pnl, drawdown
        cash_ratio     = cash / (net_worth + 1e-9)
        unrealized_pnl = (net_worth - self.initial_capital) / self.initial_capital
        portfolio_row  = np.array([cash_ratio, unrealized_pnl, drawdown])
        portfolio_block = np.tile(portfolio_row, (WINDOW_SIZE, 1))

        obs = np.concatenate(frames + [portfolio_block], axis=1).astype(np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return obs

    # ──────────────────────────────────────────────────────────────────────────
    # ביצוע פקודות
    # ──────────────────────────────────────────────────────────────────────────

    def _execute_actions(
        self,
        action: np.ndarray,
        prices: dict[str, float],
        cash: float,
        positions: dict[str, float],
        buying_power: float | None = None,
    ) -> list[dict]:
        """
        ממיר וקטור פעולות [-1,1] לפקודות קנייה/מכירה בפועל.

        אסטרטגיה:
        - action[i] < -0.05  → מכור פרופורציה מהאחזקה
        - action[i] >  0.05  → קנה פרופורציה מהמזומן הפנוי
        - ריכוזיות > 30%     → מדלג על קנייה
        - אחרת → החזק
        """
        order_events: list[dict] = []
        action = np.asarray(action, dtype=float).flatten()
        if action.size != self.num_stocks or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError("Invalid execution action")
        core = self._core()
        if core is not None:
            action = action.copy()
            action[self.tickers.index(core)] = 0.0
        # Do not overlap new exposure with unsettled broker instructions,
        # including orders placed by another client on the same account. A sell
        # of another ticker only reduces risk, so it is still allowed.
        pending, buys_blocked = self._pending_order_symbols()
        buy_threshold = BUY_THRESHOLD
        sell_threshold = SELL_THRESHOLD
        # buying_power is broker-granted (margin) capital, always >= cash. On a
        # cash-only stub/account it equals cash, so this is a no-op there.
        buying_power = float(buying_power) if buying_power is not None else cash

        # ── Trailing Stop-Loss ────────────────────────────────────────────────
        exited_tickers: set[str] = set(self._exiting_tickers) | pending
        cash = self._trailing_stop_exits(prices, cash, positions, order_events, exited_tickers)

        # ── מכירות קודם (לשחרר מזומן) ──────────────────────────────────────
        sells_executed = 0
        for i, ticker in enumerate(self.tickers):
            act   = float(action[i])
            held  = positions.get(ticker, 0.0)
            price = prices.get(ticker, 0.0)

            if (act < sell_threshold and held > 0 and price > 0 and ticker not in self._unreliable_tickers
                    and ticker not in exited_tickers):
                shares_to_sell = max(1, int(held * abs(act)))
                log.info(f"Action {act:.3f} -> SELL {shares_to_sell} {ticker} @ ${price:.2f}")
                result = self._place_order("sell", ticker, shares_to_sell, price)
                exited_tickers.add(ticker)
                order_events.append({"event_type": "sell_signal", **result})
                filled, fill_price = confirmed_fill(result)
                if filled > 0:
                    sells_executed += 1
                    positions[ticker] = max(0.0, held - filled)
                    cash += filled * fill_price
                    # Record outcome for Kelly Criterion — P&L from entry to exit
                    entry = self._entry_prices.get(ticker, 0.0)
                    if entry > 0:
                        pnl_pct = (fill_price - entry) / entry
                        self.risk_manager.record_trade_outcome(ticker, pnl_pct)
                        log.debug(f"Kelly record: {ticker} pnl={pnl_pct:+.2%}")
                if requires_reconciliation(result):
                    self._unsettled_sell = True

        if self._unsettled_sell:
            return order_events

        # ── רענון מזומן אחרי מכירות ─────────────────────────────────────────
        if sells_executed > 0:
            try:
                snapshot = self._reconcile_snapshot()
                if snapshot is None:
                    return order_events
                else:
                    cash = snapshot["cash"]
                    buying_power = float(snapshot.get("buying_power", cash) or cash)
                    positions.update(snapshot["positions"])
                    log.info(f"Cash after sells: ${cash:,.0f}")
            except Exception:
                log.warning("Could not refresh cash after sells; stopping execution.")
                return order_events

        net_worth_total = cash + self._portfolio_market_value(prices, positions)
        cash, positions = self._auto_deleverage_if_needed(prices, positions, cash, net_worth_total, order_events)
        if self._unsettled_sell or (order_events and requires_reconciliation(order_events[-1])):
            return order_events
        if buys_blocked or self._entry_blocks:
            return order_events

        # ── קניות אחר כך ─────────────────────────────────────────────────────
        max_concentration = MAX_CONCENTRATION

        buy_actions = [(i, t) for i, t in enumerate(self.tickers)
                       if float(action[i]) > buy_threshold]

        # חישוב שווי תיק כולל (מזומן + פוזיציות)
        net_worth_total = cash + self._portfolio_market_value(prices, positions)
        reserve_cash = max(0.0, net_worth_total * CASH_BUFFER_PCT)
        available_cash = max(0.0, cash - reserve_cash) if NO_MARGIN else max(0.0, buying_power)
        remaining_gross_room = max(
            0.0,
            net_worth_total * MAX_GROSS_EXPOSURE - self._portfolio_market_value(prices, positions),
        )
        if NO_MARGIN and available_cash < MIN_TRADE_VALUE:
            log.info("Skipping buys: available cash after reserve is below minimum trade value.")
            return order_events

        # A ticker sold in the last REENTRY_COOLDOWN_DAYS is not bought back.
        # 2026-11-05 JNJ: trailing stop sold 26 shares at 19:17, the model asked
        # for the same stock 13 minutes later and the cycle bought it again, so
        # the stop only realised a loss and paid the spread twice.
        cooling_down = self._recent_sell_tickers()

        for i, ticker in buy_actions:
            if ticker in exited_tickers or ticker in self._unreliable_tickers:
                continue
            if ticker in cooling_down:
                log.info("Skipping BUY %s: sold within the last %s days (re-entry cooldown).",
                         ticker, REENTRY_COOLDOWN_DAYS)
                continue
            act   = float(action[i])
            price = prices.get(ticker, 0.0)
            if price <= 0:
                continue
            if positions.get(ticker, 0.0) <= 0 and self._active_positions_count(positions) >= MAX_POSITIONS:
                log.info("Skipping BUY %s: max active positions limit reached (%s).", ticker, MAX_POSITIONS)
                continue

            # בדיקת ריכוזיות: שווי נוכחי + קנייה מתוכננת לא יעלו על 30%
            current_value = positions.get(ticker, 0.0) * price
            max_allowed   = max_concentration * net_worth_total
            if current_value >= max_allowed:
                log.warning(
                    f"CONCENTRATION LIMIT: {ticker} already at "
                    f"{current_value/net_worth_total:.1%} (max {max_concentration:.0%}). Skipping BUY."
                )
                continue

            # תקציב = (available_cash / num_stocks) * act — לא מנורמל לפי
            # סכום כל האותות. נרמול כזה (act/total_buy_signal) גורם למכפיל
            # אחיד — RiskManager.REDUCED (50%) או regime multiplier — *להתבטל
            # מתמטית*: (k·a) / Σ(k·b) = a / Σb. אותו באג בדיוק שתוקן ב-
            # trading_env.py; ראה שם להסבר המלא ולריצת walk-forward שהוכיחה
            # שצמצום סיכון לא השפיע על שום דבר עד לתיקון.
            budget = available_cash * act / self.num_stocks
            if BUY_SIZING == "cap":
                budget = available_cash

            # הגבל את התקציב כך שלא נחרוג מ-30%
            budget = min(
                budget,
                max_allowed - current_value,
                net_worth_total * MAX_SINGLE_ORDER_NOTIONAL_PCT,
                remaining_gross_room,
            )
            if budget < MIN_TRADE_VALUE:
                log.info(
                    f"Skipping BUY {ticker}: budget ${budget:.2f} below minimum ${MIN_TRADE_VALUE:.2f}"
                )
                continue
            shares_to_buy = int(budget / price)
            if shares_to_buy < 1:
                continue

            log.info(f"Action {act:.3f} -> BUY {shares_to_buy} {ticker} @ ${price:.2f}")
            result = self._place_order("buy", ticker, shares_to_buy, price)
            order_events.append({"event_type": "buy_signal", **result})
            filled, fill_price = confirmed_fill(result)
            if filled > 0:
                # עדכון מחיר כניסה ממוצע (weighted average)
                prev_held  = positions.get(ticker, 0.0)
                prev_entry = self._entry_prices.get(ticker, price)
                total_shares = prev_held + filled
                if total_shares > 0:
                    self._entry_prices[ticker] = (
                        (prev_held * prev_entry + filled * fill_price) / total_shares
                    )
                    # Reset trailing high to current price on new buy
                    self._trailing_highs[ticker] = max(
                        self._trailing_highs.get(ticker, fill_price), fill_price
                    )
                    positions[ticker] = total_shares
                    cash = cash - filled * fill_price
                    buying_power = max(0.0, buying_power - filled * fill_price)
                    available_cash = max(0.0, cash - reserve_cash) if NO_MARGIN else max(0.0, buying_power)
                    remaining_gross_room = max(
                        0.0,
                        net_worth_total * MAX_GROSS_EXPOSURE - self._portfolio_market_value(prices, positions),
                    )
            if requires_reconciliation(result):
                return order_events

        return order_events

    def _pending_order_symbols(self) -> tuple[set[str], bool]:
        """(tickers with a working order, whether buys must wait).

        The broker's own backstop stops are not "pending" instructions: they are
        cancelled by the broker adapter right before a sell of the same ticker.
        """
        if not hasattr(self.broker, "get_open_orders"):
            return set(), False
        try:
            orders = list(self.broker.get_open_orders() or [])
        except Exception as exc:
            log.warning("Open orders unreadable; no buys this cycle: %s", exc)
            return set(), True
        symbols: set[str] = set()
        waiting = False
        for order in orders:
            get = order.get if isinstance(order, dict) else lambda key, _o=order: getattr(_o, key, None)
            if str(get("client_order_id") or "").startswith(PROTECTIVE_STOP_PREFIX):
                continue
            waiting = True
            if get("symbol"):
                symbols.add(str(get("symbol")))
        if waiting:
            emit_execution_event("execution_blocked", {"reason": "open_broker_orders"})
        return symbols, waiting

    def _update_trailing_highs(self, positions: dict[str, float], prices: dict[str, float]) -> None:
        for ticker, held in self._satellite(positions).items():
            price = prices.get(ticker, 0.0)
            if held > 0 and price > 0 and ticker not in self._unreliable_tickers:
                self._trailing_highs[ticker] = max(self._trailing_highs.get(ticker, price), price)

    def _run_protective_exits(self, prices: dict[str, float], cash: float, positions: dict[str, float],
                              order_events: list[dict]) -> tuple[float, dict[str, float]]:
        """Trailing stops and exposure reduction. Needs no history, model or regime."""
        positions = dict(positions)
        pending, _ = self._pending_order_symbols()
        exited = set(self._exiting_tickers) | pending
        cash = self._trailing_stop_exits(prices, cash, positions, order_events, exited)
        if not self._unsettled_sell:
            net_worth = cash + self._portfolio_market_value(prices, positions)
            # Deleverage needs a price for every holding to measure exposure.
            if all(t not in self._unreliable_tickers for t, q in self._satellite(positions).items() if q > 0):
                before = len(order_events)
                cash, positions = self._auto_deleverage_if_needed(prices, positions, cash, net_worth, order_events)
                exited.update(str(e.get("ticker")) for e in order_events[before:] if e.get("ticker"))
        self._exiting_tickers = set(self._exiting_tickers) | (exited - pending)
        return cash, positions

    def _trailing_stop_exits(self, prices: dict[str, float], cash: float, positions: dict[str, float],
                             order_events: list[dict], exited_tickers: set[str]) -> float:
        """Sells every holding that fell stop_loss_pct below its high-water mark.

        Updates positions and exited_tickers in place and returns the new cash.
        One unconfirmed sell does not hold back the stops of other tickers.
        """
        for ticker in list(self._satellite(positions)):
            held  = positions.get(ticker, 0.0)
            price = prices.get(ticker, 0.0)
            entry = self._entry_prices.get(ticker, 0.0)
            if (held <= 0 or entry <= 0 or price <= 0 or ticker in self._unreliable_tickers
                    or ticker in exited_tickers):
                continue

            # Update trailing high-water mark
            prev_high = self._trailing_highs.get(ticker, entry)
            trail_high = max(prev_high, price)
            self._trailing_highs[ticker] = trail_high

            # Check if price has fallen stop_loss_pct below the trailing high
            drop_pct = (trail_high - price) / trail_high
            if drop_pct >= self.stop_loss_pct:
                log.warning(
                    f"TRAILING STOP triggered: {ticker} dropped {drop_pct:.1%} "
                    f"from high ${trail_high:.2f} → now ${price:.2f}. Selling all."
                )
                result = self._place_order("sell", ticker, int(held), price)
                exited_tickers.add(ticker)
                order_events.append({"event_type": "trailing_stop_exit", **result})
                filled, fill_price = confirmed_fill(result)
                if filled > 0:
                    # Record Kelly outcome
                    entry = self._entry_prices.get(ticker, 0.0)
                    if entry > 0:
                        pnl_pct = (fill_price - entry) / entry
                        self.risk_manager.record_trade_outcome(ticker, pnl_pct)
                    positions[ticker] = max(0.0, held - filled)
                    cash += filled * fill_price
                    if positions[ticker] == 0:
                        self._entry_prices.pop(ticker, None)
                        self._trailing_highs.pop(ticker, None)
                    self._telegram(
                        f"🛑 *Trailing Stop triggered*\n"
                        f"{ticker}: -{drop_pct:.1%} from high\n"
                        f"High: ${trail_high:.2f} → Now: ${price:.2f}\n"
                        f"Confirmed sold {filled:g} shares at ${fill_price:.2f}."
                    )
                if requires_reconciliation(result):
                    self._unsettled_sell = True
                    if result.get("status") != "REJECTED":
                        self._exiting_tickers = set(self._exiting_tickers) | {ticker}
                if str(result.get("status", "")).upper() in {"REJECTED", "ERROR"}:
                    self._alert(f"stop_failed_{ticker}",
                                f"🚨 Protective sell of {ticker} failed: {result.get('reason') or result.get('error')}")
        return cash

    def _place_order(self, side: str, ticker: str, shares: int, price: float) -> dict:
        reducing = side == "sell"
        if not reducing and self._entry_blocks:
            return {"status": "REJECTED", "reason": "entries_blocked", "ticker": ticker}
        # Model/data work can take time. A pause or aged quote must also stop
        # orders after the initial cycle check, including later orders in a batch.
        if hasattr(self, "_execution_quotes"):
            try:
                allowed, reason = can_trade(load_control_state())
            except Exception:
                allowed, reason = False, "control_plane_unavailable"
            if not allowed and reducing and reason == "paused":
                allowed = True
            # A sell needs only its own ticker's quote to be current.
            scope = [ticker] if reducing else None
            quotes = {t: q.get("price", 0) for t, q in self._execution_quotes.items()}
            if not allowed or not self._quotes_are_fresh(self._execution_quotes, quotes, scope):
                return {"status": "REJECTED", "reason": reason if not allowed else "stale_quotes_before_submission"}
            if hasattr(self.broker, "is_market_open") and not self.broker.is_market_open():
                return {"status": "REJECTED", "reason": "market_closed_before_submission"}
        return getattr(self.broker, side)(ticker, shares, price)

    def _clamp_trailing_highs(self, fresh_data: dict[str, pd.DataFrame], prices: dict[str, float]) -> None:
        """Lowers a stored trailing high that the market never traded at.

        Highs persisted from bad quotes would otherwise fire the stop on a real price.
        """
        for ticker, high in list(self._trailing_highs.items()):
            df = fresh_data.get(ticker)
            if df is None or df.empty or "high" not in df.columns:
                continue
            live = 0.0 if ticker in self._unreliable_tickers else prices.get(ticker, 0.0)
            cap = max(float(df["high"].tail(60).max()), self._entry_prices.get(ticker, 0.0), live)
            if np.isfinite(cap) and high > cap:
                log.warning("Trailing high for %s lowered from $%.2f to the traded high $%.2f", ticker, high, cap)
                self._trailing_highs[ticker] = cap

    def _hydrate_entry_state_from_broker(
        self,
        positions: dict[str, float],
        snapshot: dict,
        current_prices: dict[str, float],
    ) -> None:
        """Recovers trailing-stop tracking for positions this process didn't open itself.

        _entry_prices/_trailing_highs are in-memory only (see class docstring
        risk: a worker crash/redeploy resets them to {}). Without this, a
        held position survives the restart but `_execute_actions`'s trailing
        stop loop silently skips it forever (`entry <= 0` guard), leaving it
        unprotected until it happens to be bought again. The broker's own
        avg_entry_price is authoritative for cost basis; the true historical
        high-water mark isn't recoverable, so seed it at max(entry, current
        price) — conservative (may trigger a stop slightly earlier than a
        mark that saw the real peak, never later).
        """
        position_details = snapshot.get("position_details") or {}
        for ticker in list(self._entry_prices):
            if positions.get(ticker, 0) <= 0 or ticker == self._core():
                self._entry_prices.pop(ticker, None)
                self._trailing_highs.pop(ticker, None)
        for ticker, held in self._satellite(positions).items():
            if held <= 0 or ticker in self._entry_prices:
                continue
            avg_entry = float((position_details.get(ticker) or {}).get("avg_entry_price", 0.0) or 0.0)
            if avg_entry <= 0:
                avg_entry = current_prices.get(ticker, 0.0)
                if avg_entry <= 0:
                    continue
                log.warning(
                    "No broker avg_entry_price for existing position %s; "
                    "seeding trailing-stop entry at current price as a fallback.",
                    ticker,
                )
            else:
                log.info("Recovered entry price for %s from broker: $%.2f", ticker, avg_entry)
            self._entry_prices[ticker] = avg_entry
            live = avg_entry if ticker in self._unreliable_tickers else current_prices.get(ticker, avg_entry)
            self._trailing_highs[ticker] = max(avg_entry, live)

    def _reconcile_snapshot(self) -> dict | None:
        try:
            snapshot = self.broker.reconcile_account_state()
        except Exception as exc:
            log.error(f"Account reconciliation failed: {exc}")
            return None

        if not isinstance(snapshot, dict):
            log.error("Account reconciliation failed: invalid snapshot type")
            return None
        if "cash" not in snapshot or "positions" not in snapshot:
            log.error("Account reconciliation failed: missing cash or positions")
            return None
        return snapshot

    def _enforce_daily_loss_limits(self, snapshot: dict, net_worth: float) -> bool:
        position_details = snapshot.get("position_details") or {}
        unrealized_pnl = 0.0
        if isinstance(position_details, dict):
            for ticker, details in position_details.items():
                # A long-held core below its purchase price is not a trading loss
                # of the system. Today's move of the whole account, core included,
                # is still limited through the equity change below.
                if ticker != self._core() and isinstance(details, dict):
                    unrealized_pnl += float(details.get("unrealized_pl", 0.0) or 0.0)
        # The old baseline (current equity minus unrealized P&L) made
        # realized_pnl identically zero. Broker prior-close equity survives
        # process restarts; current equity cannot serve as a daily baseline.
        baseline = float(snapshot.get("last_equity") or self.initial_capital)
        # Current unrealized P&L includes positions carried from prior days;
        # subtracting it from today's equity change is not realized daily P&L.
        # Use a realized value only when supplied, and independently enforce
        # the equity-change limit for the normal Alpaca account snapshot.
        realized_pnl = float(snapshot.get("daily_realized_pnl", 0.0) or 0.0)
        realized_loss = max(0.0, -realized_pnl)
        unrealized_loss = max(0.0, -unrealized_pnl)
        daily_equity_loss = max(0.0, baseline - float(net_worth))
        emit_risk_event("daily_loss_state", {
            "trading_day": datetime.now(timezone.utc).date().isoformat(),
            "baseline_equity": baseline,
            "current_equity": net_worth,
            "realized_pnl": realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "daily_equity_loss": daily_equity_loss,
            "pnl_basis": "prior_close_equity",
            "daily_realized_pnl_available": "daily_realized_pnl" in snapshot,
            "realized_loss_limit": _daily_realized_loss_limit(),
            "unrealized_loss_limit": _daily_unrealized_loss_limit(),
        })
        return max(realized_loss, daily_equity_loss) >= _daily_realized_loss_limit() or unrealized_loss >= _daily_unrealized_loss_limit()

    def _strategy_config_hash(self) -> str:
        """Measurement provenance only; never a replacement for model release gates."""
        settings = {name: _CFG.get(name, default={}) for name in ("live", "risk", "costs", "universe")}
        settings["effective"] = {
            "signal_source": SIGNAL_SOURCE, "approval_rule": APPROVAL_RULE,
            "core_weight": _core_weight(), "entries_paused": _entries_paused(),
            "daily_realized_loss_limit": _daily_realized_loss_limit(),
            "daily_unrealized_loss_limit": _daily_unrealized_loss_limit(),
            "strategy_version": os.getenv("ATZMA_STRATEGY_VERSION", "default"),
            "tickers": list(self.tickers),
        }
        encoded = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _snapshot_hash(self, payload: dict) -> str:
        import hashlib
        import json

        encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _build_market_snapshot(
        self,
        fresh_data: dict[str, pd.DataFrame],
        current_prices: dict[str, float],
        quote_info: dict[str, dict],
    ) -> dict:
        snapshot: dict[str, dict] = {
            "prices": {ticker: float(price) for ticker, price in current_prices.items()},
            "quotes": quote_info,
            "tickers": list(self.tickers),
        }
        bars: dict[str, dict] = {}
        for ticker, df in fresh_data.items():
            if df is None or df.empty:
                continue
            tail = df.tail(WINDOW_SIZE).copy()
            bars[ticker] = {
                "columns": [str(col) for col in tail.columns],
                "index": [str(idx) for idx in tail.index.tolist()],
                "rows": tail.astype(float, errors="ignore").replace({np.nan: None}).values.tolist(),
            }
        snapshot["bars"] = bars
        return snapshot

    # ──────────────────────────────────────────────────────────────────────────
    # התראות Telegram
    # ──────────────────────────────────────────────────────────────────────────

    def _telegram(self, msg: str) -> bool:
        """שליחת הודעה גנרית לטלגרם. True only when a channel accepted it."""
        return bool(send_operator_alert(msg, markdown=True))

    def _alert(self, key: str, msg: str) -> bool:
        """Sends a repeating condition at most once per UTC day once delivered."""
        today = datetime.now(timezone.utc).date().isoformat()
        if self._alert_days.get(key) == today:
            return False
        delivered = self._telegram(msg)
        if delivered:
            self._alert_days[key] = today
        return delivered

    def _notify_startup(self):
        """הודעה בהפעלת הסוכן."""
        try:
            equity = self.broker.get_account().get("equity", self.initial_capital)
        except Exception:
            equity = self.initial_capital
        delivered = self._telegram(
            f"🟢 *Agent STARTED*\n"
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"Tickers: {len(self.tickers)} stocks\n"
            f"Equity: ${equity:,.0f}\n"
            f"Mode: Paper Trading"
        )
        log.info("Startup notification delivered: %s", delivered)

    def _notify_shutdown(self):
        """הודעה בסגירת הסוכן."""
        self._telegram(
            f"🔴 *Agent STOPPED*\n"
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"Reason: process exited (manual stop or error)\n"
            f"Restart: run `python main.py --mode live_paper --auto-approve`"
        )
        log.info("Shutdown notification processed.")

    def _notify_halt(self, net_worth: float, drawdown: float):
        """שולח התראה דחופה לטלגרם כשהמסחר מועצר."""
        pnl = net_worth - self.initial_capital
        delivered = self._alert(
            "drawdown_halt",
            f"🚨 *TRADING HALTED*\n"
            f"\n"
            f"Drawdown reached {drawdown:.1%} — automatic halt triggered.\n"
            f"\n"
            f"💰 Net Worth: ${net_worth:,.0f}\n"
            f"📉 Loss from peak: ${pnl:,.0f} ({drawdown:.1%})\n"
            f"\n"
            f"No new buys until the drawdown recovers; protective sells stay active."
        )
        log.info("HALT alert delivered: %s", delivered)

    # ──────────────────────────────────────────────────────────────────────────
    # Regime detection helper
    # ──────────────────────────────────────────────────────────────────────────

    def _detect_regime(self, fresh_data: dict[str, "pd.DataFrame"]):
        """
        Uses SPY from the current market snapshot when available and only
        falls back to a direct download if needed.
        Returns RegimeSignal or None on failure.
        """
        try:
            vix_value = self._alt_fetcher.fetch_vix_raw()
            check = getattr(self._alt_fetcher, "last_vix_check", {})
            if vix_value is None:
                self._alert("vix", "⚠️ VIX unavailable from every source; regime uses realised volatility.")
            elif check.get("status") == "mismatch":
                self._alert("vix", f"⚠️ VIX sources disagree ({check}); using the higher value {vix_value:.2f}.")

            spy_df = fresh_data.get("SPY")
            if spy_df is not None and not spy_df.empty and "close" in spy_df.columns:
                return self._regime_detector.detect(spy_df.reset_index(drop=True), vix_value=vix_value)

            import yfinance as yf
            spy_raw = yf.download("SPY", period="300d", progress=False, auto_adjust=True)
            if spy_raw.empty:
                log.warning("SPY data empty - skipping regime detection.")
                return None
            if isinstance(spy_raw.columns, pd.MultiIndex):
                spy_raw.columns = [col[0].lower() for col in spy_raw.columns]
            else:
                spy_raw.columns = [c.lower() for c in spy_raw.columns]
            return self._regime_detector.detect(spy_raw.reset_index(drop=True), vix_value=vix_value)
        except Exception as exc:
            log.warning(f"Regime detection failed: {exc}")
            return None

    # ──────────────────────────────────────────────────────────────────────────
    # דוח יומי
    # ──────────────────────────────────────────────────────────────────────────

    def _send_daily_summary(
        self,
        net_worth: float,
        cash: float,
        drawdown: float,
        action: np.ndarray,
        prices: dict[str, float],
        decision_bundle=None,
    ):
        """שולח סיכום יומי לטלגרם, פעם אחת ביום."""
        today = datetime.now(timezone.utc).date().isoformat()
        if self._alert_days.get("daily_summary") == today:
            return
        pnl_pct = (net_worth - self.initial_capital) / self.initial_capital * 100
        pnl_abs = net_worth - self.initial_capital
        sign = "+" if pnl_abs >= 0 else ""

        rs = self.risk_manager.get_status()
        lines = [
            f"📊 *Daily Trading Report* — {datetime.now().strftime('%Y-%m-%d')}",
            f"",
            f"💰 Net Worth:  ${net_worth:,.0f}",
            f"💵 Cash:       ${cash:,.0f}",
            f"📈 Total P&L:  {sign}{pnl_abs:,.0f} ({sign}{pnl_pct:.1f}%)",
            f"📉 Drawdown:   {drawdown:.1%}",
            f"⚠️  Risk Level: {rs['risk_level']}",
            f"🌐 Regime mult: {rs['regime_multiplier']:.2f}",
            f"",
            f"🎯 *Actions taken:*",
        ]

        for i, ticker in enumerate(self.tickers):
            act   = float(action[i])
            price = prices.get(ticker, 0.0)
            if act > 0.05:
                lines.append(f"  BUY  {ticker} (signal={act:+.2f}, ${price:.2f})")
            elif act < -0.05:
                lines.append(f"  SELL {ticker} (signal={act:+.2f}, ${price:.2f})")

        if self._entry_blocks:
            lines.append(f"⏸ New buys blocked: {', '.join(self._entry_blocks)}")
        if self._core():
            lines.append(f"🧱 Core {self._core()}: target {_core_weight():.0%} of the account")
        delivered = self._alert("daily_summary", "\n".join(lines))
        log.info("Daily summary delivered: %s", delivered)
