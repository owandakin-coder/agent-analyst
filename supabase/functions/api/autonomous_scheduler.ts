// Keep market-clock validation independent so it can be tested without secrets.
export function isFreshOpenClock(clock: Record<string, unknown>, now = Date.now()): boolean {
  const timestamp = Date.parse(String(clock.timestamp ?? ""));
  const close = Date.parse(String(clock.next_close ?? ""));
  return clock.is_open === true && Number.isFinite(timestamp) && Number.isFinite(close)
    && Math.abs(now - timestamp) <= 120_000 && close > now;
}

// A pause still schedules cycles: they may only sell (see entriesBlockedReason).
export function schedulingAllowed(control: Record<string, unknown>): boolean {
  return typeof control.trading_enabled === "boolean" && control.emergency_stop === false && control.mode === "paper";
}

// Why a cycle may not add exposure; null means buys are allowed.
export function entriesBlockedReason(control: Record<string, unknown>, dailyRisk: Record<string, unknown> | null): string | null {
  if (control.trading_enabled !== true) return "control_paused";
  if (dailyRisk && dailyRisk.reset_required) return "daily_loss_reset_required";
  return null;
}
