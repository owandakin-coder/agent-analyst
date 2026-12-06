"""Prequential research learner. Immutable forecasts, delayed labels, no broker authority."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

FEATURES = ("ret_1m", "ret_3m", "ret_6m", "ret_12_1", "volatility", "from_high",
            "score_momentum", "score_growth", "score_quality", "score_value", "score_balance",
            "headline_tone", "market_trend", "market_volatility")
MODELS = ("base_v1", "linear_v1", "trees_v1", "text_v1")
HORIZON = 21
MIN_DATES = 12
MIN_ROWS = 120
EMBARGO_DAYS = 7
COST = .002  # estimated round-trip cost, not measured broker fees


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def stamp(value):
    d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("Timezone required")
    return d.astimezone(timezone.utc)


def read(root: Path) -> list[dict]:
    path = root / "learning_v1.jsonl"
    rows, previous = [], "0" * 64
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            value = {k: v for k, v in row.items() if k != "hash"}
            if value.get("previous_hash") != previous or digest(value) != row.get("hash"):
                raise ValueError("Learning memory integrity failure")
            previous = row["hash"]
            rows.append(row)
    return rows


def append(root: Path, events: list[dict]) -> int:
    """Append batches under the existing single-writer ops-archive concurrency group."""
    existing = read(root)
    ids = {r["id"]: {k: v for k, v in r.items() if k not in {"hash", "previous_hash"}} for r in existing}
    previous = existing[-1]["hash"] if existing else "0" * 64
    lines = []
    for event in events:
        if event["id"] in ids:
            if ids[event["id"]] != event:
                raise ValueError("Conflicting immutable learning event")
            continue
        value = {**event, "previous_hash": previous}
        row = {**value, "hash": digest(value)}
        previous = row["hash"]
        ids[event["id"]] = event
        lines.append(canonical(row) + "\n")
    if lines:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "learning_v1.jsonl").open("a", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
    return len(lines)


def clean_features(values: dict) -> dict:
    result = {}
    for key in FEATURES:
        try:
            v = float(values.get(key))
            result[key] = v if math.isfinite(v) else None
        except (TypeError, ValueError):
            result[key] = None
    return result


def text_of(row):
    return " ".join(str(v)[:500] for v in row.get("rationale", {}).get("headlines", [])[:10])


def resolve(root: Path, closes: pd.DataFrame, asof: str) -> int:
    """Label only completed sessions after issuance; never backfill missing exit prices."""
    events = read(root)
    done = {r["forecast_id"] for r in events if r["kind"] == "outcome"}
    cutoff = stamp(asof).astimezone(ZoneInfo("America/New_York")).date()
    table = closes.copy()
    table.index = pd.DatetimeIndex(table.index).tz_localize(None)
    if table.index.has_duplicates or not table.index.is_monotonic_increasing:
        raise ValueError("Price dates must be unique and increasing")
    table = table[[d.date() < cutoff for d in table.index]]
    results = []
    for row in events:
        if row["kind"] != "forecast" or row["id"] in done:
            continue
        issued_day = stamp(row["issued_at"]).astimezone(ZoneInfo("America/New_York")).date()
        future = table[[d.date() > issued_day for d in table.index]]
        if len(future) <= HORIZON:
            continue
        window = future.iloc[:HORIZON + 1]
        available = datetime.combine(window.index[-1].date(), datetime.min.time(), timezone.utc) + timedelta(hours=23, minutes=59)
        value = {"id": "outcome:" + row["id"], "kind": "outcome", "forecast_id": row["id"],
                 "available_at": available.isoformat(), "start": str(window.index[0].date()),
                 "end": str(window.index[-1].date()), "status": "censored_missing_prices"}
        ticker = row["ticker"]
        if ticker in window and "SPY" in window:
            pair = window[[ticker, "SPY"]].to_numpy(float)
            if np.isfinite(pair).all() and (pair > 0).all():
                stock, market = pair[-1] / pair[0] - 1
                drawdown = float(np.max(1 - pair[:, 0] / np.maximum.accumulate(pair[:, 0])))
                value.update(status="resolved", stock_return=float(stock), benchmark_return=float(market),
                             max_drawdown=drawdown,
                             net_excess=float(stock - market - COST), success=int(stock - market > COST))
        results.append(value)
    return append(root, results)


def training_rows(events: list[dict], asof: str) -> list[dict]:
    cutoff = stamp(asof) - timedelta(days=EMBARGO_DAYS)
    forecasts = {r["id"]: r for r in events if r["kind"] == "forecast"}
    rows = []
    for outcome in events:
        forecast = forecasts.get(outcome.get("forecast_id"))
        if outcome["kind"] != "outcome" or outcome.get("status") != "resolved" or not forecast:
            continue
        if stamp(outcome["available_at"]) >= cutoff or stamp(forecast["issued_at"]) >= cutoff:
            continue
        # A rolling three-year training window adapts without erasing the audit memory.
        if stamp(forecast["issued_at"]) < stamp(asof) - timedelta(days=3 * 366):
            continue
        rows.append({**forecast, "label": outcome})
    return rows


def audit(events: list[dict], asof: str) -> dict:
    rows = training_rows(events, asof)
    by_model = {}
    for model in MODELS:
        scored = [r for r in rows if r.get("models", {}).get(model)]
        cohorts = {}
        for r in scored:
            p = r["models"][model]
            loss = (p["probability"] - r["label"]["success"]) ** 2
            cohorts.setdefault(r["issued_at"][:10], []).append((loss, abs(p["expected_net_excess"] - r["label"]["net_excess"])))
        if cohorts:
            days = np.array([np.mean(v, axis=0) for _, v in sorted(cohorts.items())])
            pairs = [(r["models"][model]["probability"], r["label"]["success"]) for r in scored]
            bins = []
            for lo in np.arange(0, 1, .2):
                group = [(p, y) for p, y in pairs if lo <= p < lo + .2 + (1e-9 if lo > .79 else 0)]
                if group:
                    bins.append({"count": len(group), "predicted": float(np.mean([p for p, _ in group])),
                                 "observed": float(np.mean([y for _, y in group]))})
            by_model[model] = {"cohorts": len(days), "brier": float(days[:, 0].mean()),
                               "mae_net_excess": float(days[:, 1].mean()),
                               "recent_brier": float(days[-8:, 0].mean()), "calibration_bins": bins,
                               "log_loss": float(np.mean([-y * np.log(max(p, .001)) - (1-y)*np.log(max(1-p,.001)) for p,y in pairs]))}
    drift = "insufficient_evidence"
    baseline = [r for r in rows if r.get("models", {}).get("base_v1")]
    daily = {}
    for r in baseline:
        daily.setdefault(r["issued_at"][:10], []).append((r["models"]["base_v1"]["probability"] - r["label"]["success"]) ** 2)
    losses = np.array([np.mean(v) for _, v in sorted(daily.items())])
    if len(losses) >= 16:
        old, recent = losses[:-8], losses[-8:]
        drift = "watch" if recent.mean() > old.mean() + 2 * old.std(ddof=1) / np.sqrt(8) else "stable"
    return {"resolved_rows": len(rows), "models": by_model, "drift": drift,
            "censored_outcomes": sum(r["kind"] == "outcome" and r.get("status") != "resolved" for r in events),
            "qualified": False, "execution_authority": False}


def predict(events: list[dict], batch: list[dict], asof: str) -> tuple[list[dict], dict]:
    """Fit fixed families only on available outcomes. No random CV or tuning on the test cohort."""
    rows = training_rows(events, asof)
    dates = {r["issued_at"][:10] for r in rows}
    card = audit(events, asof)
    card["training_digest"] = digest([(r["id"], r["label"]["available_at"], r["label"]["net_excess"]) for r in rows])
    if len(dates) < MIN_DATES or len(rows) < MIN_ROWS:
        return [{"status": "insufficient_matured_evidence", "models": {}} for _ in batch], card
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
    from sklearn.base import clone

    x = np.array([[r["features"].get(k) for k in FEATURES] for r in rows], dtype=float)
    future = np.array([[r["features"].get(k) for k in FEATURES] for r in batch], dtype=float)
    y = np.array([r["label"]["net_excess"] for r in rows])
    risk_y = np.array([r["label"].get("max_drawdown", np.nan) for r in rows])
    success = np.array([r["label"]["success"] for r in rows])
    counts = {d: sum(r["issued_at"][:10] == d for r in rows) for d in dates}
    weight = np.array([1 / counts[r["issued_at"][:10]] for r in rows])
    probability = float((np.dot(weight, success) + 1) / (weight.sum() + 2))
    expected = float(np.average(y, weights=weight))
    forecasts = {"base_v1": (np.repeat(expected, len(batch)), np.repeat(probability, len(batch)))}
    risks = {"base_v1": np.repeat(float(np.average(risk_y, weights=weight)), len(batch))} if np.isfinite(risk_y).all() else {}
    for name, reg, clf in (
        ("linear_v1", Ridge(alpha=10), LogisticRegression(C=.1, max_iter=300, random_state=17)),
        ("trees_v1", HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=7, l2_regularization=1, random_state=17),
         HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=7, l2_regularization=1, random_state=17))):
        model = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), reg)
        model.fit(x, y, **{model.steps[-1][0] + "__sample_weight": weight * len(rows) / weight.sum()})
        mu = model.predict(future)
        if np.isfinite(risk_y).all():
            risk_model = clone(model)
            risk_model.fit(x, risk_y, **{model.steps[-1][0] + "__sample_weight": weight * len(rows) / weight.sum()})
            risks[name] = np.clip(risk_model.predict(future), 0, 1)
        p = np.repeat(probability, len(batch))
        if len(set(success)) == 2:
            classifier = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), clf)
            classifier.fit(x, success, **{classifier.steps[-1][0] + "__sample_weight": weight * len(rows) / weight.sum()})
            p = classifier.predict_proba(future)[:, 1]
        forecasts[name] = (mu, np.clip(p, .01, .99))
    text_rows = [i for i, r in enumerate(rows) if text_of(r)]
    if len(text_rows) >= MIN_ROWS and len({rows[i]["issued_at"][:10] for i in text_rows}) >= MIN_DATES and any(text_of(r) for r in batch):
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = [text_of(rows[i]) for i in text_rows]
        vectorizer = TfidfVectorizer(max_features=512, ngram_range=(1, 2), min_df=2)
        try:
            tx = vectorizer.fit_transform(texts)
        except ValueError:  # no repeated vocabulary is not usable text evidence
            tx = None
        if tx is not None:
            vx = vectorizer.transform([text_of(r) for r in batch])
            reg = Ridge(alpha=10, solver="lsqr").fit(tx, y[text_rows], sample_weight=weight[text_rows])
            p = np.repeat(probability, len(batch))
            if len(set(success[text_rows])) == 2:
                clf = LogisticRegression(C=.1, max_iter=300, random_state=17).fit(tx, success[text_rows], sample_weight=weight[text_rows])
                p = clf.predict_proba(vx)[:, 1]
            forecasts["text_v1"] = (reg.predict(vx), np.clip(p, .01, .99))
            if np.isfinite(risk_y[text_rows]).all():
                risks["text_v1"] = np.clip(Ridge(alpha=10, solver="lsqr").fit(tx, risk_y[text_rows], sample_weight=weight[text_rows]).predict(vx), 0, 1)
    active = tuple(forecasts)
    losses = np.array([card["models"].get(n, {}).get("recent_brier", .25) for n in active])
    exp = np.exp(-5 * (losses - losses.min()))
    mix = .5 / len(active) + .5 * exp / exp.sum()
    if card["drift"] == "watch":
        mix = .5 * mix + .5 * np.array([1] + [0] * (len(active) - 1))
    card["research_weights"] = dict(zip(active, map(float, mix)))
    # Calibrate only against immutable earlier OOS forecasts, never fitted predictions.
    calibration = {}
    for name in active:
        prior = [r for r in rows if r.get("models", {}).get(name, {}).get("raw_probability") is not None]
        cohorts = {r["issued_at"][:10] for r in prior}
        if len(prior) >= MIN_ROWS and len(cohorts) >= MIN_DATES and len({r["label"]["success"] for r in prior}) == 2:
            probabilities = np.clip([r["models"][name]["raw_probability"] for r in prior], .01, .99)
            logit = np.log(probabilities / (1 - probabilities)).reshape(-1, 1)
            w = np.array([1 / sum(x["issued_at"][:10] == r["issued_at"][:10] for x in prior) for r in prior])
            calibration[name] = LogisticRegression(C=.1, random_state=17).fit(logit, [r["label"]["success"] for r in prior], sample_weight=w)
    result = []
    for i in range(len(batch)):
        models = {}
        for n in active:
            if n == "text_v1" and not text_of(batch[i]):
                continue
            raw_p = float(forecasts[n][1][i])
            p = float(calibration[n].predict_proba([[np.log(raw_p / (1 - raw_p))]])[0, 1]) if n in calibration else raw_p
            models[n] = {"probability": p, "raw_probability": raw_p,
                         "expected_max_drawdown": float(risks[n][i]) if n in risks else None,
                         "calibration": "past_oos_sigmoid" if n in calibration else "insufficient_oos_calibration",
                         "expected_net_excess": float(forecasts[n][0][i])}
        row_weights = {n: float(mix[j]) for j, n in enumerate(active) if n in models}
        row_weights = {n: w / sum(row_weights.values()) for n, w in row_weights.items()}
        mu = float(sum(w * models[n]["expected_net_excess"] for n, w in row_weights.items()))
        p = float(sum(w * models[n]["probability"] for n, w in row_weights.items()))
        dd = float(sum(w * models[n]["expected_max_drawdown"] for n, w in row_weights.items())) if all(models[n]["expected_max_drawdown"] is not None for n in row_weights) else None
        # Interval uses only previously issued OOS forecast errors, never training residuals.
        prior = [r for r in rows if r.get("ensemble")]
        residual = [r["label"]["net_excess"] - r["ensemble"]["expected_net_excess"] for r in prior]
        interval = [mu + float(q) for q in np.quantile(residual, [.1, .9])] if len(residual) >= MIN_ROWS and len({r["issued_at"][:10] for r in prior}) >= MIN_DATES else None
        result.append({"status": "research_forecast", "models": models,
                       "research_weights": row_weights,
                       "ensemble": {"probability": p, "expected_net_excess": mu,
                                    "expected_max_drawdown": dd, "risk_scope": "21_session_close_mark_drawdown",
                                    "empirical_interval_80": interval}, "training_cohorts": len(dates)})
    return result, card


def record(root: Path, snapshots: list[dict], issued_at: str) -> dict:
    events = read(root)
    known = {r["id"] for r in events}
    batch = []
    for value in snapshots[:100]:
        identity = digest({"ticker": value["ticker"], "day": stamp(issued_at).date().isoformat(), "schema": 1})
        if identity in known:
            continue
        if stamp(value["available_at"]) > stamp(issued_at):
            raise ValueError("Feature snapshot was unavailable at issuance")
        batch.append({"id": identity, "kind": "forecast", "ticker": value["ticker"],
                      "issued_at": stamp(issued_at).isoformat(), "available_at": value["available_at"],
                      "features": clean_features(value["features"]), "provenance": value["provenance"],
                      "rationale": value.get("rationale", {}),
                      "research_context": value.get("research_context", {}),
                      "learner_code_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "horizon_sessions": HORIZON, "round_trip_cost": COST})
    if not batch:
        return {"recorded": 0, **audit(events, issued_at)}
    forecasts, card = predict(events, batch, issued_at)
    for row, forecast in zip(batch, forecasts):
        row.update(forecast)
        row["training_digest"] = card.get("training_digest")
        row.setdefault("research_weights", card.get("research_weights", {}))
    return {"recorded": append(root, batch), **card}


def scan_snapshots(ranking: pd.DataFrame, closes: pd.DataFrame, asof: str, observed_scan_date: str | None = None) -> list[dict]:
    """Fuse current SEC/technical/news snapshots; legacy undated scans cannot be ML history."""
    from discovery.news import available_items, tone
    now = stamp(asof)
    market = {}
    if "SPY" in closes:
        series = closes["SPY"].dropna()
        series = series[[pd.Timestamp(d).date() < now.astimezone(ZoneInfo("America/New_York")).date() for d in series.index]]
        if len(series) >= 200:
            market = {"market_trend": float(series.iloc[-1] / series.iloc[-200:].mean() - 1),
                      "market_volatility": float(series.pct_change().iloc[-60:].std() * np.sqrt(252))}
    snapshots = []
    for row in ranking.head(100).to_dict("records"):
        legacy_observed_now = False
        try:
            available = stamp(row["snapshot_available_at"])
            if not now - timedelta(days=7) <= available <= now:
                continue
        except (ValueError, KeyError, TypeError):
            if not observed_scan_date:
                continue
            scan_day = pd.Timestamp(observed_scan_date).date()
            if not now.date() - timedelta(days=7) <= scan_day <= now.date():
                continue
            # Import as a new observation NOW, never as a forecast on the old scan date.
            available, legacy_observed_now = now, True
        try:
            raw_news = json.loads(row.get("headline_items") or "[]")
        except (ValueError, TypeError):
            raw_news = []
        items = available_items([{"title": v.get("title"), "pubDate": v.get("published_at")} for v in raw_news if isinstance(v, dict)], available)
        titles = [v["title"] for v in items]
        values = {**row, **market, "headline_tone": tone(titles) if titles else None}
        snapshots.append({"ticker": row["ticker"], "available_at": now.isoformat(),
                          "features": values,
                          "provenance": {"source": "current_scan_snapshot", "source_hash": digest(clean_features(values)),
                                         "legacy_observed_now": legacy_observed_now,
                                         "scan_available_at": available.isoformat(), "text_hash": digest(titles),
                                         "fundamentals_scope": "observed_snapshot_not_historical_filing_reconstruction",
                                         "news_scope": "timestamp_filtered_headlines"},
                          "rationale": {"rank": str(row.get("rank", "")), "themes": str(row.get("themes", "")),
                                        "headlines": titles}})
    return snapshots
