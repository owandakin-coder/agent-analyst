/**
 * ATZMA - Supabase Edge API
 * Public market data + authenticated user profile/preferences + trading control plane.
 */

import { entriesBlockedReason, isFreshOpenClock, schedulingAllowed } from "./autonomous_scheduler.ts";
import { summarizeFills } from "./research_evidence.ts";
import { readStoredBrokerSecrets, replacementBrokerSecrets } from "./broker_secrets.ts";
import { brokerOrderEventPolicy } from "./broker_order_events.ts";
import { ownsLease } from "./execution_lease.ts";
import { eligibleAssets, screenSnapshots } from "./market_scanner.ts";
import { ttlCached, type TtlEntry } from "./ttl_cache.ts";

const PROJECT_REF = "sofowpweliticltlbxrj";
const SUPABASE_URL = Deno.env.get("SUPABASE_URL") ?? Deno.env.get("ATZMA_SUPABASE_URL") ?? `https://${PROJECT_REF}.supabase.co`;
const SUPABASE_ANON_KEY = Deno.env.get("SUPABASE_ANON_KEY") ?? Deno.env.get("ATZMA_SUPABASE_ANON_KEY") ?? "";
const SUPABASE_SERVICE_ROLE_KEY = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") ?? Deno.env.get("ATZMA_SUPABASE_SERVICE_ROLE_KEY") ?? "";

const ALPACA_KEY = Deno.env.get("ALPACA_API_KEY") ?? "";
const ALPACA_SECRET = Deno.env.get("ALPACA_SECRET_KEY") ?? "";
const ALPACA_BASE = "https://paper-api.alpaca.markets/v2";
const BROKER_CREDENTIAL_KEY = Deno.env.get("ATZMA_BROKER_CREDENTIAL_KEY") ?? "";

const GITHUB_REPO = Deno.env.get("GITHUB_REPOSITORY") ?? "owandakin-coder/agent-analyst";
const WORKER_SHARED_TOKEN = Deno.env.get("ATZMA_WORKER_SHARED_TOKEN") ?? "";
const ALLOW_LEGACY_CONTROL_FALLBACK = (Deno.env.get("ATZMA_ALLOW_LEGACY_CONTROL_FALLBACK") ?? "").toLowerCase() === "1";

// Product decision: ATZMA does not offer live (real-money) trading until
// this has been reviewed by a securities/fintech attorney. This is the
// single authoritative gate — client input is never trusted for it, since
// the dashboard toggle can always be bypassed by calling the API directly.
// Flip ATZMA_LIVE_TRADING_ENABLED=1 only after that review.
const LIVE_TRADING_ENABLED = (Deno.env.get("ATZMA_LIVE_TRADING_ENABLED") ?? "").toLowerCase() === "1";

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PUT, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, apikey",
};

const SECURITY_HEADERS = {
  "Cache-Control": "no-store",
  "Pragma": "no-cache",
  "Referrer-Policy": "same-origin",
  "X-Content-Type-Options": "nosniff",
};

const AUTH_RATE_LIMIT_WINDOW_MS = 60_000;
const AUTH_RATE_LIMIT_MAX = 5;
const NETWORK_RETRY_ATTEMPTS = 3;
const JOB_DEDUPE_WINDOW_MINUTES = 10;
const authRateLimit = new Map<string, { count: number; resetAt: number }>();

type JsonMap = Record<string, unknown>;

type BrokerConnectionRow = {
  id: string;
  user_id: string;
  broker_name: string;
  account_label: string | null;
  trading_mode: string;
  base_url: string;
  api_key_encrypted: string | null;
  secret_key_encrypted: string | null;
  enabled: boolean;
  last_verified_at: string | null;
  last_verified_status: string;
  last_error: string | null;
  metadata: JsonMap | null;
  key_version?: number | null;
  kms_key_id?: string | null;
  encrypted_data_key?: string | null;
  rotated_at?: string | null;
  updated_at?: string;
};

type ExecutionRequestRow = {
  id: string;
  user_id: string;
  broker_connection_id: string | null;
  broker_account_id?: string | null;
  strategy_id: string;
  trigger_type: string;
  requested_mode: string;
  idempotency_key: string;
  priority: number;
  status: string;
  actor: string | null;
  payload: JsonMap | null;
  result: JsonMap | null;
  error_text: string | null;
  run_after: string;
  attempt_count: number;
  max_attempts: number;
  lease_expires_at: string | null;
  worker_id: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
};

type BrokerOrderRow = {
  id: string;
  user_id: string;
  execution_request_id: string | null;
  broker_connection_id: string | null;
  broker_name: string;
  broker_order_id: string | null;
  client_order_id: string | null;
  symbol: string | null;
  side: string | null;
  quantity: number | null;
  requested_price: number | null;
  status: string;
  idempotency_key?: string | null;
  payload: JsonMap | null;
  created_at: string;
  updated_at: string;
};

type TransitionResult = BrokerOrderRow[];

type AlpacaSession = {
  apiKey: string;
  secretKey: string;
  baseUrl: string;
  scoped: boolean;
  mode: string;
};

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS, ...SECURITY_HEADERS },
  });
}

function getClientIp(req: Request): string {
  const forwarded = req.headers.get("x-forwarded-for") ?? "";
  const realIp = req.headers.get("x-real-ip") ?? "";
  return (forwarded.split(",")[0] || realIp || "unknown").trim();
}

function enforceAuthRateLimit(req: Request, action: "signup" | "signin" | "resend"): void {
  const now = Date.now();
  const ip = getClientIp(req);
  const key = `${action}:${ip}`;
  const current = authRateLimit.get(key);
  if (!current || current.resetAt <= now) {
    authRateLimit.set(key, { count: 1, resetAt: now + AUTH_RATE_LIMIT_WINDOW_MS });
    return;
  }
  current.count += 1;
  authRateLimit.set(key, current);
  if (current.count > AUTH_RATE_LIMIT_MAX) {
    throw new Error("Rate limit exceeded");
  }
}

function getBearerToken(req: Request): string | null {
  const auth = req.headers.get("Authorization") ?? "";
  return auth.startsWith("Bearer ") ? auth.slice(7).trim() : null;
}

function base64Encode(bytes: Uint8Array): string {
  return btoa(String.fromCharCode(...bytes));
}

function base64Decode(value: string): Uint8Array<ArrayBuffer> {
  return Uint8Array.from(atob(value), (c) => c.charCodeAt(0));
}

async function getBrokerCryptoKey() {
  if (!BROKER_CREDENTIAL_KEY) throw new Error("ATZMA_BROKER_CREDENTIAL_KEY secret is missing");
  const source = new TextEncoder().encode(BROKER_CREDENTIAL_KEY);
  const digest = await crypto.subtle.digest("SHA-256", source);
  return crypto.subtle.importKey("raw", digest, { name: "AES-GCM" }, false, ["encrypt", "decrypt"]);
}

async function encryptSecret(value: string): Promise<string> {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const key = await getBrokerCryptoKey();
  const cipher = await crypto.subtle.encrypt(
    { name: "AES-GCM", iv },
    key,
    new TextEncoder().encode(value),
  );
  return `${base64Encode(iv)}.${base64Encode(new Uint8Array(cipher))}`;
}

async function decryptSecret(payload: string | null | undefined): Promise<string> {
  if (!payload) return "";
  const [ivPart, cipherPart] = payload.split(".", 2);
  if (!ivPart || !cipherPart) throw new Error("Invalid encrypted secret format");
  const key = await getBrokerCryptoKey();
  const plain = await crypto.subtle.decrypt(
    { name: "AES-GCM", iv: base64Decode(ivPart) },
    key,
    base64Decode(cipherPart),
  );
  return new TextDecoder().decode(plain);
}

function maskCredential(value: string | null | undefined): string | null {
  if (!value) return null;
  if (value.length <= 8) return value;
  return `${value.slice(0, 4)}••••${value.slice(-4)}`;
}

function createJobClaimToken(): string {
  return crypto.randomUUID().replace(/-/g, "");
}

function sanitizeJob(job: JsonMap | null | undefined): JsonMap | null {
  if (!job) return null;
  const payload = typeof job.payload === "object" && job.payload ? { ...(job.payload as JsonMap) } : {};
  delete payload.claim_token;
  return { ...job, payload };
}

function buildAlpacaUrl(baseUrl: string, path: string, params = ""): string {
  const root = baseUrl.endsWith("/v2") ? baseUrl : `${baseUrl.replace(/\/$/, "")}/v2`;
  let url = `${root}${path}`;
  if (params) url += `?${params}`;
  return url;
}

async function alpacaGetWithSession(session: AlpacaSession, path: string, params = ""): Promise<unknown> {
  const url = buildAlpacaUrl(session.baseUrl, path, params);
  const res = await fetchWithRetry(url, {
    headers: {
      "APCA-API-KEY-ID": session.apiKey,
      "APCA-API-SECRET-KEY": session.secretKey,
      "Accept": "application/json",
    },
  });
  if (!res.ok) throw new Error(`Alpaca ${path} returned ${res.status}`);
  return res.json();
}

async function alpacaGet(path: string, params = ""): Promise<unknown> {
  return alpacaGetWithSession({
    apiKey: ALPACA_KEY,
    secretKey: ALPACA_SECRET,
    baseUrl: ALPACA_BASE.replace(/\/v2$/, ""),
    scoped: false,
    mode: "paper",
  }, path, params);
}

async function fetchYF(symbol: string): Promise<JsonMap> {
  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${symbol}?range=1d&interval=1d`;
  try {
    const res = await fetchWithRetry(url, {
      headers: {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Referer": "https://finance.yahoo.com/",
      },
    });
    const data = await res.json() as { chart: { result: Array<{ meta: Record<string, number> }> } };
    const meta = data.chart.result[0].meta;
    const prev = meta.regularMarketPreviousClose ?? meta.previousClose ?? meta.regularMarketPrice ?? 0;
    return { symbol, price: meta.regularMarketPrice ?? 0, prevClose: prev };
  } catch (e) {
    return { symbol, error: String(e) };
  }
}

async function wait(ms: number): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

function shouldRetryStatus(status: number): boolean {
  return status === 408 || status === 409 || status === 425 || status === 429 || status >= 500;
}

async function fetchWithRetry(url: string, init: RequestInit = {}, attempts = NETWORK_RETRY_ATTEMPTS): Promise<Response> {
  let lastError: unknown = null;
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      const res = await fetch(url, init);
      if (res.ok || !shouldRetryStatus(res.status) || attempt === attempts) {
        return res;
      }
      await wait(250 * (2 ** (attempt - 1)));
    } catch (error) {
      lastError = error;
      if (attempt === attempts) break;
      await wait(250 * (2 ** (attempt - 1)));
    }
  }
  throw lastError instanceof Error ? lastError : new Error("Network request failed");
}

function defaultControlState() {
  const now = new Date().toISOString();
  return {
    mode: "paper",
    trading_enabled: true,
    emergency_stop: false,
    status: "running",
    executor: "worker_pool",
    executor_label: "ATZMA Worker Pool",
    last_command: "bootstrap",
    last_command_at: now,
    updated_at: now,
    updated_by: "system",
    note: "Paper engine is allowed to execute.",
    command_version: 1,
  };
}

function normalizeControlState(input: JsonMap | null | undefined) {
  const state = { ...defaultControlState(), ...(input ?? {}) } as JsonMap;
  if (state.emergency_stop) {
    state.status = "stopped";
    state.trading_enabled = false;
  } else if (!state.trading_enabled) {
    state.status = "paused";
  } else {
    state.status = "running";
  }
  return state;
}

async function loadControlState(): Promise<JsonMap> {
  try {
    const stateRes = await restAdmin("/control_state?id=eq.global&select=*");
    if (stateRes.ok) {
      const rows = await stateRes.json() as Array<{ state?: JsonMap; updated_by?: string; command_version?: number }>;
      const row = rows[0];
      if (row?.state) {
        return {
          ...normalizeControlState(row.state),
          _source: "control_state",
          updated_by: row.updated_by ?? null,
          command_version: row.command_version ?? 1,
          can_dispatch: false,
        };
      }
    }
  } catch {
    if (!ALLOW_LEGACY_CONTROL_FALLBACK) throw new Error("Control state unavailable");
  }
  if (!ALLOW_LEGACY_CONTROL_FALLBACK) throw new Error("Authoritative control state missing");
  try {
    const dbRes = await restAdmin("/audit_events?event_type=eq.control_state&select=event_payload,created_at&order=created_at.desc&limit=1");
    if (dbRes.ok) {
      const rows = await dbRes.json() as Array<{ event_payload?: JsonMap }>;
      const payload = rows[0]?.event_payload ?? {};
      return { ...normalizeControlState(payload), _source: "supabase_db", can_dispatch: false };
    }
  } catch {
    // Fall through to default control state for older deployments.
  }
  return { ...defaultControlState(), _source: "default", can_dispatch: false };
}

async function saveControlState(state: JsonMap, actor: string): Promise<JsonMap> {
  const normalized = normalizeControlState(state);
  try {
    const controlRes = await restAdmin("/control_state?id=eq.global", {
      method: "PATCH",
      headers: { "Prefer": "return=representation" },
      body: JSON.stringify({
        state: normalized,
        updated_at: new Date().toISOString(),
        updated_by: actor,
        command_version: Number(normalized.command_version ?? 1),
      }),
    });
    if (controlRes.ok) {
      const saved = { ...normalized, _source: "control_state", can_dispatch: false };
      await appendControlEvent("control_state_updated", saved, null, null, Number(normalized.command_version ?? 1));
      return saved;
    }
  } catch {
    if (!ALLOW_LEGACY_CONTROL_FALLBACK) throw new Error("Could not persist authoritative control state");
  }
  if (!ALLOW_LEGACY_CONTROL_FALLBACK) throw new Error("Authoritative control state write failed");
  try {
    const res = await restAdmin("/audit_events", {
      method: "POST",
      headers: { "Prefer": "return=minimal" },
      body: JSON.stringify({
        user_id: null,
        event_type: "control_state",
        event_payload: normalized,
      }),
    });
    if (res.ok) {
      return { ...normalized, _source: "supabase_db", can_dispatch: false };
    }
  } catch {
    // Fall through to explicit failure for older deployments.
  }
  throw new Error("Authoritative control state write failed");
}

async function applyControlAction(action: string, actor: string): Promise<JsonMap> {
  const state = await loadControlState();
  const next = { ...state } as JsonMap;
  const now = new Date().toISOString();
  const normalizedAction = action.trim().toLowerCase();

  if (normalizedAction === "pause") {
    next.trading_enabled = false;
    next.emergency_stop = false;
    next.note = "Trading paused by operator.";
  } else if (normalizedAction === "resume") {
    next.trading_enabled = true;
    next.emergency_stop = false;
    next.note = "Trading resumed by operator.";
  } else if (normalizedAction === "stop" || normalizedAction === "emergency_stop") {
    next.trading_enabled = false;
    next.emergency_stop = true;
    next.note = "Emergency stop is active. No new execution is allowed.";
  } else if (normalizedAction === "paper") {
    next.mode = "paper";
    next.note = "Paper mode selected from control surface.";
  } else if (normalizedAction === "live") {
    next.mode = "live";
    next.note = "Live mode selected from control surface.";
  } else {
    throw new Error(`Unsupported control action: ${action}`);
  }

  next.updated_by = actor;
  next.updated_at = now;
  next.last_command = normalizedAction;
  next.last_command_at = now;
  next.command_version = Number(next.command_version ?? 1) + 1;
  return saveControlState(next, actor);
}

// Short-lived per-isolate cache with in-flight sharing. The page fires /account and
// /positions together, and each used to repeat the same auth + broker-row lookups.
// Failures are never cached. TTLs are kept short because other isolates and the
// database can change underneath a cached value.
const USER_CACHE_TTL_MS = 20_000;
const BROKER_SESSION_TTL_MS = 20_000;
const HEALTH_TTL_MS = 10_000;

const userCache = new Map<string, TtlEntry<JsonMap>>();
const brokerSessionCache = new Map<string, TtlEntry<AlpacaSession>>();
const healthCache = new Map<string, TtlEntry<JsonMap>>();

async function authRequest(path: string, init: RequestInit = {}, useServiceRole = false): Promise<Response> {
  const headers = new Headers(init.headers);
  const apiKey = useServiceRole ? SUPABASE_SERVICE_ROLE_KEY : SUPABASE_ANON_KEY;
  if (!apiKey) throw new Error("Supabase auth secret is missing");
  headers.set("apikey", apiKey);
  if (!headers.has("Content-Type") && init.body) headers.set("Content-Type", "application/json");
  return fetchWithRetry(`${SUPABASE_URL}${path}`, { ...init, headers });
}

async function restAdmin(path: string, init: RequestInit = {}): Promise<Response> {
  if (!SUPABASE_SERVICE_ROLE_KEY) throw new Error("SUPABASE_SERVICE_ROLE_KEY secret is missing");
  const headers = new Headers(init.headers);
  headers.set("apikey", SUPABASE_SERVICE_ROLE_KEY);
  headers.set("Authorization", `Bearer ${SUPABASE_SERVICE_ROLE_KEY}`);
  if (!headers.has("Content-Type") && init.body) headers.set("Content-Type", "application/json");
  if (path.startsWith("/broker_connections") && (init.method ?? "GET").toUpperCase() !== "GET") brokerSessionCache.clear();
  return fetchWithRetry(`${SUPABASE_URL}/rest/v1${path}`, { ...init, headers });
}

async function restRpc<T>(fn: string, payload: JsonMap = {}): Promise<T> {
  if (!SUPABASE_SERVICE_ROLE_KEY) throw new Error("SUPABASE_SERVICE_ROLE_KEY secret is missing");
  const res = await fetchWithRetry(`${SUPABASE_URL}/rest/v1/rpc/${fn}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "apikey": SUPABASE_SERVICE_ROLE_KEY,
      "Authorization": `Bearer ${SUPABASE_SERVICE_ROLE_KEY}`,
    },
    body: JSON.stringify(payload),
  });
  const body = await readJsonSafe<T | JsonMap>(res);
  if (!res.ok) {
    throw new Error(extractServiceError(body, `RPC ${fn} failed`));
  }
  return body as T;
}

async function readJsonSafe<T>(res: Response): Promise<T | null> {
  try {
    return await res.json() as T;
  } catch {
    return null;
  }
}

function extractServiceError(payload: unknown, fallback: string): string {
  if (payload && typeof payload === "object") {
    const record = payload as Record<string, unknown>;
    if (typeof record.message === "string" && record.message.trim()) return record.message.trim();
    if (typeof record.error === "string" && record.error.trim()) return record.error.trim();
    if (typeof record.hint === "string" && record.hint.trim()) return record.hint.trim();
  }
  return fallback;
}

async function requireUser(req: Request): Promise<JsonMap> {
  const token = getBearerToken(req);
  if (!token) throw new Error("Unauthorized");
  return ttlCached(userCache, token, USER_CACHE_TTL_MS, async () => {
    const res = await authRequest("/auth/v1/user", {
      headers: { "Authorization": `Bearer ${token}` },
    });
    if (!res.ok) throw new Error("Unauthorized");
    return await res.json() as JsonMap;
  });
}

// One request each instead of PATCH, SELECT, INSERT-if-missing (profiles) and
// SELECT, INSERT-if-missing (user_preferences): about five sequential round trips
// per call, on a path that runs at every sign-in. Both id columns are primary keys,
// so on_conflict is safe. The profile row is overwritten with the sign-in identity
// exactly as the PATCH did; an existing preferences row is left untouched.
function upsertUserRows(user: JsonMap, returnProfile: boolean): [Promise<Response>, Promise<Response>] {
  const id = String(user.id);
  const email = String(user.email ?? "");
  const rawMeta = (user.user_metadata ?? {}) as JsonMap;
  const displayName = String(rawMeta.display_name ?? email.split("@")[0] ?? "Member");
  const profile = restAdmin("/profiles?on_conflict=id", {
    method: "POST",
    headers: { "Prefer": `resolution=merge-duplicates,return=${returnProfile ? "representation" : "minimal"}` },
    body: JSON.stringify({ id, email, display_name: displayName, active_executor: "worker_pool" }),
  });
  const preferences = restAdmin("/user_preferences?on_conflict=user_id", {
    method: "POST",
    headers: { "Prefer": "resolution=ignore-duplicates,return=minimal" },
    body: JSON.stringify({ user_id: id }),
  });
  return [profile, preferences];
}

async function ensureUserRows(user: JsonMap): Promise<void> {
  await Promise.all(upsertUserRows(user, false));
}

// /me: create-or-refresh the rows and read them back in one round trip for an
// existing user (the preferences SELECT runs alongside the writes; a brand-new user,
// whose row may not exist yet at that instant, gets one more read).
async function ensureUserBundle(user: JsonMap) {
  const id = String(user.id);
  const [[profileRes, prefsWrite], prefsRead] = await Promise.all([
    Promise.all(upsertUserRows(user, true)),
    restAdmin(`/user_preferences?user_id=eq.${encodeURIComponent(id)}&select=*`),
  ]);
  if (!profileRes.ok || !prefsWrite.ok) return await fetchUserBundle(id);
  const profile = ((await profileRes.json()) as JsonMap[])[0] ?? null;
  let preferences = prefsRead.ok ? ((await prefsRead.json()) as JsonMap[])[0] ?? null : null;
  if (!preferences) {
    const again = await restAdmin(`/user_preferences?user_id=eq.${encodeURIComponent(id)}&select=*`);
    preferences = ((await again.json()) as JsonMap[])[0] ?? null;
  }
  if (profile) profile.active_executor = "worker_pool";
  return { profile, preferences };
}

async function fetchUserBundle(userId: string) {
  const [profileRes, prefsRes] = await Promise.all([
    restAdmin(`/profiles?id=eq.${encodeURIComponent(userId)}&select=*`),
    restAdmin(`/user_preferences?user_id=eq.${encodeURIComponent(userId)}&select=*`),
  ]);
  const profile = ((await profileRes.json()) as JsonMap[])[0] ?? null;
  const preferences = ((await prefsRes.json()) as JsonMap[])[0] ?? null;
  if (profile) {
    profile.active_executor = "worker_pool";
  }
  return { profile, preferences };
}

async function audit(userId: string, eventType: string, payload: JsonMap = {}) {
  try {
    await restAdmin("/audit_events", {
      method: "POST",
      headers: { "Prefer": "return=minimal" },
      body: JSON.stringify({ user_id: userId, event_type: eventType, event_payload: payload }),
    });
  } catch {
    // Best effort only.
  }
}

async function appendExecutionEvent(userId: string, executionRequestId: string, stage: string, payload: JsonMap = {}) {
  await restAdmin("/execution_events", {
    method: "POST",
    headers: { "Prefer": "return=minimal" },
    body: JSON.stringify({
      user_id: userId,
      execution_request_id: executionRequestId,
      stage,
      payload,
    }),
  });
}

async function appendControlEvent(eventType: string, payload: JsonMap = {}, executionRequestId?: string | null, userId?: string | null, commandVersion?: number | null) {
  await restAdmin("/control_events", {
    method: "POST",
    headers: { "Prefer": "return=minimal" },
    body: JSON.stringify({
      user_id: userId ?? null,
      execution_request_id: executionRequestId ?? null,
      command_version: commandVersion ?? null,
      event_type: eventType,
      payload,
    }),
  });
}

async function appendRiskEvent(userId: string, executionRequestId: string, eventType: string, payload: JsonMap = {}) {
  await restAdmin("/risk_events", {
    method: "POST",
    headers: { "Prefer": "return=minimal" },
    body: JSON.stringify({
      user_id: userId,
      execution_request_id: executionRequestId,
      event_type: eventType,
      risk_level: typeof payload.risk_level === "string" ? payload.risk_level : null,
      drawdown: typeof payload.drawdown === "number" ? payload.drawdown : null,
      payload,
    }),
  });
  if (eventType === "daily_loss_state" || eventType === "daily_loss_breached") {
    const tradingDay = typeof payload.trading_day === "string" ? payload.trading_day : new Date().toISOString().slice(0, 10);
    await restRpc("record_daily_risk_event", {
      p_user_id: userId, p_trading_day: tradingDay,
      p_breached: eventType === "daily_loss_breached", p_payload: payload,
    });
  }
}

async function appendPositionSnapshot(userId: string, executionRequestId: string, snapshotType: string, payload: JsonMap = {}) {
  await restAdmin("/position_snapshots", {
    method: "POST",
    headers: { "Prefer": "return=minimal" },
    body: JSON.stringify({
      user_id: userId,
      execution_request_id: executionRequestId,
      snapshot_type: snapshotType,
      snapshot_hash: typeof payload.snapshot_hash === "string" ? payload.snapshot_hash : null,
      payload,
    }),
  });
}

async function upsertBrokerOrder(request: ExecutionRequestRow, payload: JsonMap): Promise<BrokerOrderRow | null> {
  const userId = String(request.user_id);
  const clientOrderId = typeof payload.client_order_id === "string" ? payload.client_order_id : null;
  if (!clientOrderId) return null;
  const existingRes = await restAdmin(`/broker_orders?client_order_id=eq.${encodeURIComponent(clientOrderId)}&select=*`);
  const existingRows = await readJsonSafe<BrokerOrderRow[] | JsonMap>(existingRes);
  if (existingRes.ok && Array.isArray(existingRows) && existingRows[0]) {
    brokerOrderEventPolicy(request, existingRows[0], null);
    return existingRows[0];
  }
  const res = await restAdmin("/broker_orders", {
    method: "POST",
    headers: { "Prefer": "return=representation" },
    body: JSON.stringify({
      user_id: userId,
      execution_request_id: request.id,
      broker_connection_id: request.broker_connection_id,
      broker_account_id: request.broker_account_id ?? "",
      broker_name: typeof payload.broker_name === "string" ? payload.broker_name : "alpaca",
      broker_order_id: typeof payload.order_id === "string" ? payload.order_id : null,
      client_order_id: clientOrderId,
      symbol: typeof payload.ticker === "string" ? payload.ticker : null,
      side: typeof payload.side === "string" ? payload.side : null,
      quantity: typeof payload.shares === "number" ? payload.shares : null,
      requested_price: typeof payload.requested_price === "number"
        ? payload.requested_price
        : (typeof payload.price === "number" ? payload.price : null),
      status: typeof payload.status === "string" ? payload.status.toLowerCase() : "created",
      idempotency_key: typeof payload.idempotency_key === "string" ? payload.idempotency_key : null,
      submitted_at: typeof payload.status === "string" && ["submit_requested", "submit_acknowledged"].includes(payload.status) ? new Date().toISOString() : null,
      reconciled_at: typeof payload.status === "string" && ["reconciled", "filled", "cancelled", "rejected"].includes(payload.status) ? new Date().toISOString() : null,
      payload,
    }),
  });
  const rows = await readJsonSafe<BrokerOrderRow[] | JsonMap>(res);
  if (!res.ok) {
    throw new Error(extractServiceError(rows, "Could not persist broker order"));
  }
  return Array.isArray(rows) ? rows[0] ?? null : null;
}

async function patchBrokerOrderByClientOrderId(clientOrderId: string, patch: JsonMap): Promise<BrokerOrderRow | null> {
  const nextStatus = typeof patch.status === "string" ? patch.status : null;
  if (!nextStatus) {
    throw new Error("Missing broker order status transition");
  }
  const rows = await restRpc<TransitionResult>("transition_broker_order_state", {
    p_client_order_id: clientOrderId,
    p_next_status: nextStatus,
    p_payload: typeof patch.payload === "object" && patch.payload ? patch.payload : {},
    p_broker_order_id: typeof patch.broker_order_id === "string" ? patch.broker_order_id : null,
    p_event_type: typeof patch.event_type === "string" ? patch.event_type : null,
  });
  return rows[0] ?? null;
}

async function appendBrokerOrderEvent(userId: string, executionRequestId: string, brokerOrderId: string | null, eventType: string, payload: JsonMap = {}) {
  await restAdmin("/broker_order_events", {
    method: "POST",
    headers: { "Prefer": "return=minimal" },
    body: JSON.stringify({
      user_id: userId,
      broker_order_id: brokerOrderId,
      execution_request_id: executionRequestId,
      event_type: eventType,
      payload,
    }),
  });
}

async function reconcileBrokerOrdersForRequest(request: ExecutionRequestRow, brokerRow: BrokerConnectionRow, clientOrderId?: string | null): Promise<JsonMap[]> {
  const session = {
    apiKey: await decryptSecret(brokerRow.api_key_encrypted),
    secretKey: await decryptSecret(brokerRow.secret_key_encrypted),
    baseUrl: brokerRow.base_url,
    scoped: true,
    mode: brokerRow.trading_mode,
  } satisfies AlpacaSession;
  const filter = clientOrderId
    ? `client_order_id=eq.${encodeURIComponent(clientOrderId)}`
    : `execution_request_id=eq.${encodeURIComponent(request.id)}&status=in.(submit_requested,submit_acknowledged,partial_fill,reconciliation_pending,cancel_requested,reconciled)`;
  const orderRes = await restAdmin(`/broker_orders?${filter}&select=*`);
  const orders = await orderRes.json() as BrokerOrderRow[];
  const reconciled: JsonMap[] = [];
  for (const order of orders) {
    const currentClientOrderId = String(order.client_order_id ?? "").trim();
    if (!currentClientOrderId) continue;
    try {
      const brokerOrder = await alpacaGetWithSession(session, "/orders:by_client_order_id", `client_order_id=${encodeURIComponent(currentClientOrderId)}`) as JsonMap;
      const brokerStatus = String(brokerOrder.status ?? "").toLowerCase();
      let mappedStatus = "reconciled";
      if (brokerStatus === "partially_filled") mappedStatus = "partial_fill";
      else if (brokerStatus === "filled") mappedStatus = "filled";
      else if (brokerStatus === "canceled") mappedStatus = "cancelled";
      else if (brokerStatus === "rejected") mappedStatus = "rejected";
      else if (brokerStatus === "accepted" || brokerStatus === "new" || brokerStatus === "pending_new") mappedStatus = "submit_acknowledged";
      const patched = await patchBrokerOrderByClientOrderId(currentClientOrderId, {
        broker_order_id: String(brokerOrder.id ?? order.broker_order_id ?? ""),
        status: mappedStatus,
        payload: brokerOrder,
        event_type: "reconciled_poll",
      });
      await appendBrokerOrderEvent(String(request.user_id), request.id, patched?.id ?? order.id, mappedStatus, brokerOrder);
      reconciled.push({ client_order_id: currentClientOrderId, status: mappedStatus });
    } catch (error) {
      await appendBrokerOrderEvent(String(request.user_id), request.id, order.id, "reconciliation_mismatch", {
        client_order_id: currentClientOrderId,
        error: String(error),
      });
      reconciled.push({ client_order_id: currentClientOrderId, status: "mismatch", error: String(error) });
    }
  }
  await appendExecutionEvent(String(request.user_id), request.id, "reconciliation_completed", { orders: reconciled });
  return reconciled;
}

async function fetchBrokerConnection(userId: string): Promise<BrokerConnectionRow | null> {
  const res = await restAdmin(`/broker_connections?user_id=eq.${encodeURIComponent(userId)}&select=*`);
  const rows = await res.json() as BrokerConnectionRow[];
  return rows[0] ?? null;
}

async function fetchExecutionRequest(requestId: string): Promise<ExecutionRequestRow | null> {
  const res = await restAdmin(`/execution_requests?id=eq.${encodeURIComponent(requestId)}&select=*`);
  const rows = await res.json() as ExecutionRequestRow[];
  return rows[0] ?? null;
}

async function resolveScopedBrokerSession(req: Request): Promise<AlpacaSession | null> {
  if (!getBearerToken(req)) return null;
  try {
    const user = await requireUser(req);
    const row = await fetchBrokerConnection(String(user.id));
    if (!row?.enabled || row.last_verified_status !== "verified" || !row.api_key_encrypted || !row.secret_key_encrypted) {
      return null;
    }
    return {
      apiKey: await decryptSecret(row.api_key_encrypted),
      secretKey: await decryptSecret(row.secret_key_encrypted),
      baseUrl: row.base_url,
      scoped: true,
      mode: row.trading_mode,
    };
  } catch {
    return null;
  }
}

async function requireScopedBrokerSession(req: Request): Promise<AlpacaSession> {
  const user = await requireUser(req);
  const userId = String(user.id);
  return ttlCached(brokerSessionCache, userId, BROKER_SESSION_TTL_MS, async () => {
    const row = await fetchBrokerConnection(userId);
    if (!row?.enabled || row.last_verified_status !== "verified" || !row.api_key_encrypted || !row.secret_key_encrypted) {
      throw new Error("Verified broker connection required");
    }
    return {
      apiKey: await decryptSecret(row.api_key_encrypted),
      secretKey: await decryptSecret(row.secret_key_encrypted),
      baseUrl: row.base_url,
      scoped: true,
      mode: row.trading_mode,
    };
  });
}

function serializeBrokerConnection(row: BrokerConnectionRow | null, decryptedApiKey = "", decryptedSecretKey = "") {
  if (!row) {
    return {
      connected: false,
      broker_name: "alpaca",
      trading_mode: "paper",
      base_url: "https://paper-api.alpaca.markets",
      enabled: false,
      last_verified_status: "pending",
      last_verified_at: null,
      last_error: null,
      account_label: null,
      masked_api_key: null,
      masked_secret_key: null,
    };
  }
  return {
    id: row.id,
    connected: !!row.api_key_encrypted && !!row.secret_key_encrypted,
    broker_name: row.broker_name,
    trading_mode: row.trading_mode,
    base_url: row.base_url,
    enabled: row.enabled,
    last_verified_status: row.last_verified_status,
    last_verified_at: row.last_verified_at,
    updated_at: row.updated_at ?? null,
    last_error: row.last_error,
    account_label: row.account_label,
    masked_api_key: maskCredential(decryptedApiKey),
    masked_secret_key: maskCredential(decryptedSecretKey),
    metadata: row.metadata ?? {},
  };
}

function sanitizeBrokerInput(body: JsonMap, existing?: BrokerConnectionRow | null) {
  const requestedLive = typeof body.trading_mode === "string" && body.trading_mode.toLowerCase() === "live";
  const tradingMode = requestedLive && LIVE_TRADING_ENABLED ? "live" : "paper";
  const fallbackBaseUrl = existing?.base_url ?? (tradingMode === "live" ? "https://api.alpaca.markets" : "https://paper-api.alpaca.markets");
  let baseUrl = fallbackBaseUrl;
  if (typeof body.base_url === "string" && body.base_url.trim()) {
    try {
      const parsed = new URL(body.base_url.trim());
      const host = parsed.hostname.toLowerCase();
      if (host === "app.alpaca.markets") {
        baseUrl = tradingMode === "live" ? "https://api.alpaca.markets" : "https://paper-api.alpaca.markets";
      } else if (host === "paper-api.alpaca.markets") {
        baseUrl = "https://paper-api.alpaca.markets";
      } else if (host === "api.alpaca.markets") {
        baseUrl = tradingMode === "live" ? "https://api.alpaca.markets" : "https://paper-api.alpaca.markets";
      } else {
        baseUrl = `${parsed.protocol}//${parsed.host}`;
      }
    } catch {
      baseUrl = fallbackBaseUrl;
    }
  }
  const accountLabel = typeof body.account_label === "string"
    ? body.account_label.replace(/[<>{}]/g, "").trim().slice(0, 80)
    : existing?.account_label ?? null;
  return { tradingMode, baseUrl, accountLabel };
}

function sanitizeBrokerError(error: unknown): string {
  const text = String(error || "").toLowerCase();
  if (text.includes("unauthorized") || text.includes("forbidden") || text.includes("revoked")) {
    return "Alpaca rejected these keys. Confirm Paper vs Live mode and use a matching API Key + Secret Key pair.";
  }
  if (text.includes("timeout") || text.includes("network") || text.includes("fetch")) {
    return "Alpaca could not be reached right now. Try again in a minute.";
  }
  return "Broker verification failed. Review your Alpaca credentials and try again.";
}

function sanitizeExecutionRequest(request: ExecutionRequestRow | JsonMap | null | undefined): JsonMap | null {
  if (!request) return null;
  const payload = typeof request.payload === "object" && request.payload ? { ...(request.payload as JsonMap) } : {};
  delete payload.claim_token;
  return { ...request, payload };
}

function buildExecutionIdempotencyKey(userId: string, brokerConnectionId: string, requestedMode: string, triggerType: string): string {
  const bucket = Math.floor(Date.now() / (JOB_DEDUPE_WINDOW_MINUTES * 60_000));
  return `${triggerType}:${userId}:${brokerConnectionId}:${requestedMode}:${bucket}`;
}

async function findOpenTradeRequest(userId: string): Promise<ExecutionRequestRow | null> {
  const path = `/execution_requests?user_id=eq.${encodeURIComponent(userId)}&strategy_id=eq.default&status=in.(queued,leased,running,retrying,reconcile_pending)&order=created_at.desc&limit=1`;
  const res = await restAdmin(path);
  const rows = await res.json() as ExecutionRequestRow[];
  return rows[0] ?? null;
}

async function findOpenTradeJob(userId: string): Promise<JsonMap | null> {
  const since = new Date(Date.now() - (JOB_DEDUPE_WINDOW_MINUTES * 60_000)).toISOString();
  const path = `/execution_jobs?user_id=eq.${encodeURIComponent(userId)}&job_type=eq.trade_once&status=in.(queued,running)&requested_at=gte.${encodeURIComponent(since)}&order=requested_at.desc&limit=1`;
  const res = await restAdmin(path);
  const rows = await res.json() as JsonMap[];
  return rows[0] ?? null;
}

async function verifyAlpacaCredentials(apiKey: string, secretKey: string, baseUrl: string): Promise<JsonMap> {
  const endpoint = `${baseUrl.replace(/\/$/, "")}/v2/account`;
  const res = await fetchWithRetry(endpoint, {
    headers: {
      "APCA-API-KEY-ID": apiKey,
      "APCA-API-SECRET-KEY": secretKey,
      "Accept": "application/json",
    },
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof payload?.message === "string" ? payload.message : `Broker verification returned ${res.status}`;
    throw new Error(detail);
  }
  return payload as JsonMap;
}

function workerAuthorized(req: Request, expectedToken = ""): boolean {
  const token = req.headers.get("x-atzma-worker-token") ?? "";
  return !!expectedToken && token === expectedToken;
}

function sharedWorkerAuthorized(req: Request): boolean {
  const token = req.headers.get("x-atzma-worker-token") ?? "";
  return !!WORKER_SHARED_TOKEN && token === WORKER_SHARED_TOKEN;
}

let lastScheduleCheck = 0;
async function schedulePaperExecutions(): Promise<void> {
  if (Date.now() - lastScheduleCheck < 60_000) return;
  const control = await loadControlState();
  if (!schedulingAllowed(control)) return;
  const res = await restAdmin("/broker_connections?enabled=eq.true&last_verified_status=eq.verified&trading_mode=eq.paper&select=*&limit=100");
  if (!res.ok) throw new Error(`Scheduler broker lookup failed: ${res.status}`);
  const brokers = await res.json() as BrokerConnectionRow[];
  if (!brokers.length) { lastScheduleCheck = Date.now(); return; }
  // A clock read never places an order. Try another verified connection if
  // one account has revoked credentials, so it cannot stall everyone else.
  let clockRead = false;
  for (const broker of brokers) {
    if (broker.base_url !== "https://paper-api.alpaca.markets") continue;
    try {
      const clockRes = await fetchWithRetry(buildAlpacaUrl(broker.base_url, "/clock"), {
        headers: {
          "APCA-API-KEY-ID": await decryptSecret(broker.api_key_encrypted),
          "APCA-API-SECRET-KEY": await decryptSecret(broker.secret_key_encrypted),
        },
      }, 1);
      if (!clockRes.ok) continue;
      const clock = await clockRes.json() as JsonMap;
      // Stale or malformed clocks fail closed, rather than pretending that
      // the market is closed and silently stopping the scheduler.
      const timestamp = Date.parse(String(clock.timestamp ?? ""));
      if (!Number.isFinite(timestamp) || Math.abs(Date.now() - timestamp) > 120_000
        || typeof clock.is_open !== "boolean"
        || (clock.is_open && !isFreshOpenClock(clock))) continue;
      await restRpc<number>("schedule_paper_executions", { p_market_open: isFreshOpenClock(clock) });
      clockRead = true;
      break;
    } catch { /* Try another connection; report failure if none works. */ }
  }
  if (!clockRead) throw new Error("Scheduler could not obtain a fresh broker market clock");
  lastScheduleCheck = Date.now();
}

async function enqueueExecutionRequest(user: JsonMap, broker: BrokerConnectionRow, triggerType: "manual" | "control_plane", sourcePayload: JsonMap = {}): Promise<ExecutionRequestRow> {
  const userId = String(user.id);
  const requestedMode = broker.trading_mode === "live" ? "live" : "paper";
  const idempotencyKey = typeof sourcePayload.idempotency_key === "string" && sourcePayload.idempotency_key.trim()
    ? sourcePayload.idempotency_key.trim()
    : buildExecutionIdempotencyKey(userId, broker.id, requestedMode, triggerType);
  const actor = String((user.user_metadata as JsonMap | undefined)?.display_name ?? user.email ?? user.id);
  const claimToken = createJobClaimToken();
  const res = await restAdmin("/execution_requests", {
    method: "POST",
    headers: { "Prefer": "return=representation,resolution=merge-duplicates" },
    body: JSON.stringify({
      user_id: userId,
      broker_connection_id: broker.id,
      broker_account_id: String(broker.metadata?.account_number ?? ""),
      strategy_id: "default",
      trigger_type: triggerType,
      requested_mode: requestedMode,
      idempotency_key: idempotencyKey,
      priority: triggerType === "control_plane" ? 50 : 100,
      status: "queued",
      actor,
      payload: { ...sourcePayload, claim_token: claimToken },
    }),
  });
  const rowsPayload = await readJsonSafe<ExecutionRequestRow[] | JsonMap>(res);
  if (!res.ok) {
    if (res.status === 409) {
      const existing = await findOpenTradeRequest(userId);
      if (existing) return existing;
    }
    throw new Error(extractServiceError(rowsPayload, "Could not queue execution request"));
  }
  const rows = Array.isArray(rowsPayload) ? rowsPayload : [];
  return rows[0];
}

async function persistExecutionArtifacts(request: ExecutionRequestRow, result: JsonMap = {}): Promise<void> {
  const userId = String(request.user_id);
  const research = Array.isArray(result.research_samples) ? result.research_samples as JsonMap[] : [];
  if (research.length) {
    const response = await restAdmin("/research_observations", {
      method: "POST", headers: { "Prefer": "resolution=ignore-duplicates,return=minimal" },
      body: JSON.stringify(research.map(sample => ({ execution_request_id: request.id, user_id: userId,
        strategy: sample.strategy, observed_at: sample.timestamp, equity: sample.equity, payload: sample,
        broker_account_id: request.broker_account_id ?? "" }))),
    });
    if (!response.ok) throw new Error("Could not persist research observations");
  }
  await restAdmin("/decision_events", {
    method: "POST",
    headers: { "Prefer": "return=minimal" },
    body: JSON.stringify({
      user_id: userId,
      execution_request_id: request.id,
      broker_account_id: request.broker_account_id ?? "",
      model_version: typeof result.model_version === "string" ? result.model_version : null,
      feature_snapshot_hash: typeof result.feature_snapshot_hash === "string" ? result.feature_snapshot_hash : null,
      market_data_source: typeof result.market_data_source === "string" ? result.market_data_source : "alpaca+yfinance",
      regime: typeof result.regime === "string" ? result.regime : null,
      strategy_mode: typeof result.strategy_mode === "string" ? result.strategy_mode : null,
      summary: typeof result.decision_summary === "string" ? result.decision_summary : null,
      raw_action: Array.isArray(result.raw_action) ? result.raw_action : [],
      scaled_action: Array.isArray(result.scaled_action) ? result.scaled_action : [],
      decisions: Array.isArray(result.decisions) ? result.decisions : [],
      payload: typeof result.payload === "object" && result.payload ? result.payload : result,
    }),
  });
  await appendExecutionEvent(userId, request.id, "execution_result_persisted", {
    model_version: typeof result.model_version === "string" ? result.model_version : null,
    strategy_version: typeof result.strategy_version === "string" ? result.strategy_version : null,
    market_snapshot_hash: typeof result.market_snapshot_hash === "string" ? result.market_snapshot_hash : null,
    broker_snapshot_hash: typeof result.broker_snapshot_hash === "string" ? result.broker_snapshot_hash : null,
    feature_snapshot_hash: typeof result.feature_snapshot_hash === "string" ? result.feature_snapshot_hash : null,
  });

  if (typeof result.broker_snapshot_hash === "string") {
    await appendPositionSnapshot(userId, request.id, "post_execution", {
      snapshot_hash: result.broker_snapshot_hash,
      snapshot: typeof result.broker_snapshot === "object" && result.broker_snapshot ? result.broker_snapshot : result,
    });
  }
  if (typeof result.market_snapshot_hash === "string" && typeof result.market_snapshot === "object" && result.market_snapshot) {
    await appendPositionSnapshot(userId, request.id, "market_snapshot", {
      snapshot_hash: result.market_snapshot_hash,
      snapshot: result.market_snapshot,
    });
  }
  if (typeof result.feature_snapshot_hash === "string" && typeof result.feature_snapshot === "object" && result.feature_snapshot) {
    await appendPositionSnapshot(userId, request.id, "feature_snapshot", {
      snapshot_hash: result.feature_snapshot_hash,
      snapshot: result.feature_snapshot,
    });
  }

  const brokerOrders = Array.isArray(result.broker_orders) ? result.broker_orders : [];
  for (const order of brokerOrders) {
    const orderPayload = typeof order === "object" && order ? order as JsonMap : {};
    const brokerOrder = await upsertBrokerOrder(request, orderPayload);
    if (brokerOrder?.id) {
      await appendBrokerOrderEvent(
        userId,
        request.id,
        brokerOrder.id,
        typeof orderPayload.event_type === "string" ? orderPayload.event_type : "submitted",
        orderPayload,
      );
    }
  }

  if (typeof result.risk_level === "string" || typeof result.drawdown === "number") {
    await appendRiskEvent(userId, request.id, "execution_cycle", {
      risk_level: result.risk_level ?? null,
      drawdown: result.drawdown ?? null,
    });
  }
}

Deno.serve(async (req: Request): Promise<Response> => {
  if (req.method === "OPTIONS") return new Response(null, { headers: CORS_HEADERS });

  const url = new URL(req.url);
  const rawPath = url.pathname;
  const funcIdx = rawPath.indexOf("/api");
  const path = funcIdx >= 0 ? rawPath.slice(funcIdx + 4) || "/" : rawPath;
  const qs = url.searchParams;

  try {
    if (path === "/health") {
      const runtime = await ttlCached(healthCache, "runtime", HEALTH_TTL_MS, () => restRpc<JsonMap>("autonomous_runtime_status"));
      return json({
        ok: true,
        system: "ATZMA",
        timestamp: new Date().toISOString(),
        github_repo: GITHUB_REPO,
        control_plane: true,
        executor: "worker_pool",
        can_dispatch: false,
        broker_credentials_encryption: !!BROKER_CREDENTIAL_KEY,
        autonomous_mode: "paper",
        schedule_interval_seconds: 900,
        ...runtime,
      });
    }

    if (path === "/account") {
      const session = await requireScopedBrokerSession(req);
      const data = await alpacaGetWithSession(session, "/account") as Record<string, string>;
      return json({
        equity: parseFloat(data.equity ?? "0"),
        last_equity: parseFloat(data.last_equity ?? "0"),
        cash: parseFloat(data.cash ?? "0"),
        buying_power: parseFloat(data.buying_power ?? "0"),
        portfolio_value: parseFloat(data.portfolio_value ?? "0"),
        account_type: data.account_blocked ? "restricted" : session.mode,
        id: data.account_number ?? data.id ?? "",
        status: data.status ?? "active",
        scoped_user: true,
      });
    }

    if (path === "/positions") {
      const session = await requireScopedBrokerSession(req);
      const positions = await alpacaGetWithSession(session, "/positions") as Array<Record<string, string>>;
      return json(positions.map((p) => ({
        symbol: p.symbol,
        qty: parseFloat(p.qty ?? "0"),
        avg_entry: parseFloat(p.avg_entry_price ?? "0"),
        current_price: parseFloat(p.current_price ?? "0"),
        market_value: parseFloat(p.market_value ?? "0"),
        unrealized_pl: parseFloat(p.unrealized_pl ?? "0"),
        unrealized_plpc: parseFloat(p.unrealized_plpc ?? "0"),
        change_today: parseFloat(p.change_today ?? "0"),
      })));
    }

    if (path === "/orders") {
      const session = await requireScopedBrokerSession(req);
      const orders = await alpacaGetWithSession(session, "/orders", "status=closed&limit=50&direction=desc") as Array<Record<string, string>>;
      return json(orders
        .filter((o) => o.filled_at && o.filled_avg_price)
        .map((o) => ({
          id: o.id,
          symbol: o.symbol,
          side: o.side,
          qty: parseFloat(o.filled_qty ?? o.qty ?? "0"),
          price: parseFloat(o.filled_avg_price ?? "0"),
          time: o.filled_at ?? "",
          type: o.type ?? "",
        })));
    }

    if (path === "/history") {
      const period = qs.get("period") ?? "1M";
      const timeframe = qs.get("timeframe") ?? "1D";
      const session = await requireScopedBrokerSession(req);
      const data = await alpacaGetWithSession(
        session,
        "/account/portfolio/history",
        `period=${period}&timeframe=${timeframe}&intraday_reporting=market_hours`,
      ) as { timestamp: number[]; equity: number[] };
      return json({ timestamps: data.timestamp ?? [], equity: data.equity ?? [] });
    }

    if (path === "/quotes") {
      const symbolsStr = qs.get("symbols") ?? "AAPL,MSFT,GOOGL,NVDA,AMZN,META,TSLA,JPM,V,BAC,JNJ,UNH,XOM,WMT,SPY";
      const symbols = symbolsStr.split(",").map((s) => s.trim()).filter(Boolean);
      const quotes = await Promise.all(symbols.map(fetchYF));
      return json({ quotes });
    }

    if (path === "/auth/signup" && req.method === "POST") {
      enforceAuthRateLimit(req, "signup");
      const body = await req.json().catch(() => ({})) as { email?: string; password?: string; display_name?: string };
      if (!body.email || !body.password) return json({ error: "email and password are required" }, 400);
      const res = await authRequest("/auth/v1/signup", {
        method: "POST",
        body: JSON.stringify({
          email: body.email,
          password: body.password,
          data: { display_name: body.display_name ?? body.email.split("@")[0] },
        }),
      });
      const payload = await res.json();
      if (!res.ok) return json(payload, res.status);
      const user = payload.user as JsonMap | undefined;
      if (user?.id) {
        await ensureUserRows(user);
        await audit(String(user.id), "auth_signup", { email: body.email });
      }
      return json(payload, 201);
    }

    if (path === "/auth/signin" && req.method === "POST") {
      enforceAuthRateLimit(req, "signin");
      const body = await req.json().catch(() => ({})) as { email?: string; password?: string };
      if (!body.email || !body.password) return json({ error: "email and password are required" }, 400);
      const res = await authRequest("/auth/v1/token?grant_type=password", {
        method: "POST",
        body: JSON.stringify({ email: body.email, password: body.password }),
      });
      const payload = await res.json();
      if (!res.ok) return json(payload, res.status);
      const user = payload.user as JsonMap | undefined;
      if (user?.id) {
        await ensureUserRows(user);
        await audit(String(user.id), "auth_signin", { email: body.email });
      }
      return json(payload);
    }

    if (path === "/auth/resend" && req.method === "POST") {
      enforceAuthRateLimit(req, "resend");
      const body = await req.json().catch(() => ({})) as { email?: string };
      if (!body.email) return json({ error: "email is required" }, 400);
      const res = await authRequest("/auth/v1/resend", {
        method: "POST",
        body: JSON.stringify({
          type: "signup",
          email: body.email,
        }),
      });
      const payload = await res.json();
      if (!res.ok) return json(payload, res.status);
      return json({ ok: true, ...payload });
    }

    if (path === "/auth/verify" && req.method === "POST") {
      const body = await req.json().catch(() => ({})) as { token_hash?: string; type?: string; email?: string; token?: string };
      if (!body.type) return json({ error: "type is required" }, 400);
      if (!body.token_hash && !body.token) return json({ error: "token_hash or token is required" }, 400);
      const res = await authRequest("/auth/v1/verify", {
        method: "POST",
        body: JSON.stringify({
          type: body.type,
          token_hash: body.token_hash,
          email: body.email,
          token: body.token,
        }),
      });
      const payload = await res.json();
      if (!res.ok) return json(payload, res.status);
      return json(payload);
    }

    if (path === "/auth/me" && req.method === "GET") {
      const user = await requireUser(req);
      await ensureUserRows(user);
      return json({ user });
    }

    if (path === "/me" && req.method === "GET") {
      const user = await requireUser(req);
      const bundle = await ensureUserBundle(user);
      return json({ user, ...bundle });
    }

    if (path === "/me/profile" && req.method === "PUT") {
      const user = await requireUser(req);
      const body = await req.json().catch(() => ({})) as JsonMap;
      const payload = {
        email: typeof body.email === "string" ? body.email : user.email,
        display_name: typeof body.display_name === "string" ? body.display_name : null,
        phone: typeof body.phone === "string" ? body.phone : null,
        timezone: typeof body.timezone === "string" ? body.timezone : "Asia/Jerusalem",
        account_tier: typeof body.account_tier === "string" ? body.account_tier : "paper",
        trading_mode: typeof body.trading_mode === "string" ? body.trading_mode : "paper",
        active_executor: typeof body.active_executor === "string" ? body.active_executor : "worker_pool",
      };
      const res = await restAdmin(`/profiles?id=eq.${encodeURIComponent(String(user.id))}`, {
        method: "PATCH",
        headers: { "Prefer": "return=representation" },
        body: JSON.stringify(payload),
      });
      const rows = await res.json() as JsonMap[];
      await audit(String(user.id), "profile_update", payload);
      return json({ profile: rows[0] ?? payload });
    }

    if (path === "/me/preferences" && req.method === "PUT") {
      const user = await requireUser(req);
      const body = await req.json().catch(() => ({})) as JsonMap;
      const payload = {
        daily_email: typeof body.daily_email === "string" ? body.daily_email : null,
        risk_level: typeof body.risk_level === "string" ? body.risk_level : "Normal",
        risk_note: typeof body.risk_note === "string" ? body.risk_note : "Max drawdown threshold: 15%",
        auto_trade: body.auto_trade === undefined ? true : !!body.auto_trade,
        stop_loss: body.stop_loss === undefined ? true : !!body.stop_loss,
        kelly: body.kelly === undefined ? true : !!body.kelly,
        push_alerts: body.push_alerts === undefined ? false : !!body.push_alerts,
        watchlist: Array.isArray(body.watchlist) ? body.watchlist : [],
        ui: typeof body.ui === "object" && body.ui ? body.ui : {},
        notifications: typeof body.notifications === "object" && body.notifications ? body.notifications : {},
      };
      const res = await restAdmin(`/user_preferences?user_id=eq.${encodeURIComponent(String(user.id))}`, {
        method: "PATCH",
        headers: { "Prefer": "return=representation" },
        body: JSON.stringify(payload),
      });
      const rows = await res.json() as JsonMap[];
      await audit(String(user.id), "preferences_update", payload);
      return json({ preferences: rows[0] ?? payload });
    }

    if (path === "/me/audit" && req.method === "GET") {
      const user = await requireUser(req);
      const res = await restAdmin(`/audit_events?user_id=eq.${encodeURIComponent(String(user.id))}&select=*&order=created_at.desc&limit=30`);
      return json({ events: await res.json() });
    }

    if (path === "/me/broker" && req.method === "GET") {
      const user = await requireUser(req);
      const row = await fetchBrokerConnection(String(user.id));
      const secrets = await readStoredBrokerSecrets(row, decryptSecret);
      const visibleRow = row && !secrets.readable ? { ...row, last_verified_status: "failed", last_error: "Stored broker credentials are unreadable. Replace both Paper keys, save and verify." } : row;
      return json({ connection: serializeBrokerConnection(visibleRow, secrets.apiKey, secrets.secretKey) });
    }

    if (path === "/me/broker" && req.method === "PUT") {
      const user = await requireUser(req);
      const body = await req.json().catch(() => ({})) as JsonMap;
      const userId = String(user.id);
      const existing = await fetchBrokerConnection(userId);
      const sanitized = sanitizeBrokerInput(body, existing);
      const stored = await readStoredBrokerSecrets(existing, decryptSecret);
      const replacement = replacementBrokerSecrets(stored, body.api_key, body.secret_key);
      const apiKeyPlain = replacement.apiKey, secretKeyPlain = replacement.secretKey;
      const credentialsChanged = !existing || !stored.readable || apiKeyPlain !== stored.apiKey
        || secretKeyPlain !== stored.secretKey
        || sanitized.baseUrl !== existing.base_url || sanitized.tradingMode !== existing.trading_mode;
      const payload = {
        user_id: userId,
        broker_name: "alpaca",
        account_label: sanitized.accountLabel,
        trading_mode: sanitized.tradingMode,
        base_url: sanitized.baseUrl,
        enabled: body.enabled === undefined ? (existing?.enabled ?? true) : !!body.enabled,
        api_key_encrypted: apiKeyPlain ? await encryptSecret(apiKeyPlain) : null,
        secret_key_encrypted: secretKeyPlain ? await encryptSecret(secretKeyPlain) : null,
        last_error: existing?.last_error ?? null,
        last_verified_status: credentialsChanged ? "pending" : existing?.last_verified_status ?? "pending",
      };
      const method = existing ? "PATCH" : "POST";
      const pathSuffix = existing ? `/broker_connections?id=eq.${encodeURIComponent(existing.id)}` : "/broker_connections";
      const res = await restAdmin(pathSuffix, {
        method,
        headers: { "Prefer": "return=representation" },
        body: JSON.stringify(payload),
      });
      const rowsPayload = await readJsonSafe<BrokerConnectionRow[] | JsonMap>(res);
      if (!res.ok) {
        throw new Error(extractServiceError(rowsPayload, "Could not save broker connection"));
      }
      const rows = Array.isArray(rowsPayload) ? rowsPayload : [];
      await audit(userId, "broker_connection_saved", {
        trading_mode: sanitized.tradingMode,
        base_url: sanitized.baseUrl,
        enabled: payload.enabled,
      });
      return json({ connection: serializeBrokerConnection(rows[0] ?? existing ?? null, apiKeyPlain, secretKeyPlain) });
    }

    if (path === "/me/broker/verify" && req.method === "POST") {
      const user = await requireUser(req);
      const body = await req.json().catch(() => ({})) as JsonMap;
      const userId = String(user.id);
      let row = await fetchBrokerConnection(userId);
      const sanitized = sanitizeBrokerInput(body, row);
      const apiKey = typeof body.api_key === "string" && body.api_key.trim()
        ? body.api_key.trim()
        : row ? await decryptSecret(row.api_key_encrypted) : "";
      const secretKey = typeof body.secret_key === "string" && body.secret_key.trim()
        ? body.secret_key.trim()
        : row ? await decryptSecret(row.secret_key_encrypted) : "";

      if ((!row || body.api_key || body.secret_key || body.base_url || body.account_label || body.trading_mode) && apiKey && secretKey) {
        const payload = {
          user_id: userId,
          broker_name: "alpaca",
          account_label: sanitized.accountLabel,
          trading_mode: sanitized.tradingMode,
          base_url: sanitized.baseUrl,
          enabled: body.enabled === undefined ? (row?.enabled ?? true) : !!body.enabled,
          api_key_encrypted: await encryptSecret(apiKey),
          secret_key_encrypted: await encryptSecret(secretKey),
          last_error: row?.last_error ?? null,
          last_verified_status: (body.api_key || body.secret_key || body.base_url || body.trading_mode) ? "pending" : row?.last_verified_status ?? "pending",
        };
        const method = row ? "PATCH" : "POST";
        const pathSuffix = row ? `/broker_connections?id=eq.${encodeURIComponent(row.id)}` : "/broker_connections";
        const saveRes = await restAdmin(pathSuffix, {
          method,
          headers: { "Prefer": "return=representation" },
          body: JSON.stringify(payload),
        });
        const savePayload = await readJsonSafe<BrokerConnectionRow[] | JsonMap>(saveRes);
        if (!saveRes.ok) {
          throw new Error(extractServiceError(savePayload, "Could not save broker connection"));
        }
        const saveRows = Array.isArray(savePayload) ? savePayload : [];
        row = saveRows[0] ?? row;
      }

      if (!row) return json({ error: "Save your broker connection first, then verify it." }, 404);
      if (!apiKey || !secretKey) return json({ error: "Enter both the Alpaca API Key and Secret Key before verification." }, 400);
      try {
        const account = await verifyAlpacaCredentials(apiKey, secretKey, row.base_url);
        const res = await restAdmin(`/broker_connections?id=eq.${encodeURIComponent(row.id)}`, {
          method: "PATCH",
          headers: { "Prefer": "return=representation" },
          body: JSON.stringify({
            enabled: true,
            last_verified_status: "verified",
            last_verified_at: new Date().toISOString(),
            last_error: null,
            metadata: { ...(row.metadata ?? {}), account_number: account.account_number ?? account.id ?? null },
          }),
        });
        const rows = await res.json() as BrokerConnectionRow[];
        await audit(String(user.id), "broker_connection_verified", {});
        return json({
          connection: serializeBrokerConnection(rows[0] ?? row, apiKey, secretKey),
          account: {
            id: account.id ?? null,
            account_number: account.account_number ?? null,
            status: account.status ?? null,
            buying_power: account.buying_power ?? null,
          },
        });
      } catch (e) {
        const safeError = sanitizeBrokerError(e);
        await restAdmin(`/broker_connections?id=eq.${encodeURIComponent(row.id)}`, {
          method: "PATCH",
          headers: { "Prefer": "return=minimal" },
          body: JSON.stringify({
            last_verified_status: "failed",
            last_verified_at: new Date().toISOString(),
            last_error: safeError,
          }),
        });
        return json({ error: safeError }, 400);
      }
    }

    if (path === "/me/execution/jobs" && req.method === "GET") {
      const user = await requireUser(req);
      const res = await restAdmin(`/execution_requests?user_id=eq.${encodeURIComponent(String(user.id))}&select=*&order=created_at.desc&limit=30`);
      const jobs = await res.json() as ExecutionRequestRow[];
      return json({ jobs: jobs.map((job) => sanitizeExecutionRequest(job)) });
    }

    if (path === "/me/market-scan" && req.method === "GET") {
      const user = await requireUser(req);
      const broker = await fetchBrokerConnection(String(user.id));
      if (!broker || !broker.enabled || broker.last_verified_status !== "verified" || broker.trading_mode !== "paper") {
        return json({scan:null, reason:"verified_paper_required"});
      }
      const res = await restAdmin(`/market_scans?user_id=eq.${user.id}&broker_connection_id=eq.${broker.id}&select=*`);
      if (!res.ok) throw new Error("Market scan unavailable");
      const scan = (await res.json() as JsonMap[])[0];
      const matches = scan && String(scan.broker_account_id) === String(broker.metadata?.account_number ?? "")
        && Date.parse(String(scan.credential_version)) === Date.parse(String(broker.updated_at));
      if (scan) { delete scan.attempt_id; delete scan.credential_version; delete scan.user_id; }
      return json({scan:matches ? scan : null, research_only:true});
    }

    if (path === "/worker/scanner/connections" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({error:"Unauthorized"},401);
      const body = await req.json() as {after?:string};
      if (body.after && !/^[0-9a-f-]{36}$/.test(body.after)) return json({error:"Invalid cursor"},400);
      const res = await restAdmin(`/broker_connections?enabled=eq.true&last_verified_status=eq.verified&trading_mode=eq.paper&base_url=eq.https://paper-api.alpaca.markets&select=id&order=id&limit=100${body.after ? `&id=gt.${body.after}` : ""}`);
      if (!res.ok) throw new Error("Scanner connections unavailable");
      return json({connections:await res.json()});
    }

    if (path === "/worker/scanner/run" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({error:"Unauthorized"},401);
      const body = await req.json() as {connection_id:string};
      if (!/^[0-9a-f-]{36}$/.test(body.connection_id ?? "")) return json({error:"Invalid connection"},400);
      const attempt = crypto.randomUUID();
      if (!await restRpc<boolean>("claim_market_scan", {p_connection_id:body.connection_id,p_attempt_id:attempt})) {
        return json({status:"skipped",reason:"already_scanned_or_active_or_unverified"});
      }
      const target = `/market_scans?broker_connection_id=eq.${body.connection_id}&attempt_id=eq.${attempt}`;
      try {
        const lookup = await restAdmin(`/broker_connections?id=eq.${body.connection_id}&select=*`);
        if (!lookup.ok) throw new Error("broker_unavailable");
        const broker = (await lookup.json() as BrokerConnectionRow[])[0];
        if (!broker?.enabled || broker.last_verified_status !== "verified" || broker.trading_mode !== "paper"
          || broker.base_url !== "https://paper-api.alpaca.markets") throw new Error("broker_unavailable");
        const session = {apiKey:await decryptSecret(broker.api_key_encrypted),secretKey:await decryptSecret(broker.secret_key_encrypted),baseUrl:broker.base_url,mode:"paper",scoped:true};
        const raw = await alpacaGetWithSession(session,"/assets","status=active&asset_class=us_equity");
        if (!Array.isArray(raw)) throw new Error("invalid_assets");
        const assets = eligibleAssets(raw);
        if (!assets.length) throw new Error("empty_universe");
        const headers = {"APCA-API-KEY-ID":session.apiKey,"APCA-API-SECRET-KEY":session.secretKey};
        const snapshotBatch = async (batch:typeof assets, feed:string) => {
          const response = await fetch(`https://data.alpaca.markets/v2/stocks/snapshots?feed=${feed}&symbols=${encodeURIComponent(batch.map(a=>a.symbol).join(","))}`,
            {headers,signal:AbortSignal.timeout(20000)});
          return response;
        };
        let feed = "sip";
        let first = await snapshotBatch(assets.slice(0,200),feed);
        if (first.status === 403) { feed="iex"; first=await snapshotBatch(assets.slice(0,200),feed); }
        if (!first.ok) throw new Error(`data_http_${first.status}`);
        let candidates:JsonMap[]=[];
        const excluded = {missing:0,stale:0,price:0,liquidity:0};
        const consume = (batch:typeof assets, data:JsonMap) => {
          if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("invalid_snapshots");
          const result=screenSnapshots(batch,data);
          candidates.push(...result.candidates);
          for (const key of Object.keys(excluded) as (keyof typeof excluded)[]) excluded[key]+=result.excluded[key];
        };
        consume(assets.slice(0,200),await first.json());
        // Small sequential batches respect the basic plan's request budget.
        for (let i=200;i<assets.length;i+=200) {
          const batch=assets.slice(i,i+200), response=await snapshotBatch(batch,feed);
          if (!response.ok) throw new Error(`data_http_${response.status}`);
          consume(batch,await response.json());
        }
        if (excluded.missing+excluded.stale===assets.length) throw new Error("no_fresh_data");
        candidates.sort((a,b)=>Number(b.score)-Number(a.score) || String(a.symbol).localeCompare(String(b.symbol)));
        const eligible = candidates.length;
        candidates=candidates.slice(0,30);
        // Never publish results from a connection changed while the scan was running.
        const check=await fetchBrokerConnection(broker.user_id);
        if (!check || check.id!==broker.id || check.updated_at!==broker.updated_at || !check.enabled || check.last_verified_status!=="verified") throw new Error("connection_changed");
        const report={research_only:true,source:"alpaca",feed,universe_count:raw.length,scanned_count:assets.length,
          eligible_count:eligible,excluded,candidates,filters:{min_price:5,min_feed_dollar_volume:1000000},
          history_validated:false,sector_diversification_validated:false};
        const saved=await restAdmin(target,{method:"PATCH",body:JSON.stringify({status:"completed",completed_at:new Date().toISOString(),report,error_code:null})});
        if (!saved.ok) throw new Error("storage_failed");
        return json({status:"completed",scanned:assets.length,eligible,feed});
      } catch (error) {
        const message=error instanceof Error ? error.message : "";
        const code=/^(data_http_[0-9]{3}|broker_unavailable|invalid_assets|empty_universe|invalid_snapshots|no_fresh_data|connection_changed|storage_failed)$/.test(message) ? message : "scan_unavailable";
        await restAdmin(target,{method:"PATCH",body:JSON.stringify({status:"failed",error_code:code,report:null})});
        return json({status:"failed",error:code},502);
      }
    }

    if (path === "/me/research" && req.method === "GET") {
      const user = await requireUser(req);
      const userId = encodeURIComponent(String(user.id));
      const broker = await fetchBrokerConnection(String(user.id));
      const accountId = encodeURIComponent(String(broker?.metadata?.account_number ?? ""));
      if (!broker || broker.last_verified_status !== "verified" || broker.trading_mode !== "paper" || !accountId) return json({error:"Verified Paper account required"},409);
      const connectionId = encodeURIComponent(String(broker.id));
      const evidenceAsOf = new Date().toISOString();
      // Keep complete cycles and enough history for daily comparisons. Stable ordering makes pagination deterministic.
      const observationRows: JsonMap[] = [];
      let observationsTruncated = false;
      for (let offset = 0; offset < 6000; offset += 1000) {
        const response = await restAdmin(`/research_observations?user_id=eq.${userId}&broker_account_id=eq.${accountId}&observed_at=lte.${encodeURIComponent(evidenceAsOf)}&execution_requests.broker_connection_id=eq.${connectionId}&execution_requests.requested_mode=eq.paper&order=observed_at.desc,execution_request_id.desc,strategy.asc&offset=${offset}&limit=1000&select=execution_request_id,strategy,observed_at,equity,payload,execution_requests!inner(broker_connection_id,requested_mode)`);
        if (!response.ok) throw new Error("Research evidence is unavailable");
        const batch = await response.json() as JsonMap[];
        observationRows.push(...batch.map(({execution_requests: _request, ...sample}) => sample));
        if (batch.length < 1000) break;
        observationsTruncated = offset === 5000;
      }
      const [decisions, marks, orders] = await Promise.all([
        restAdmin(`/decision_events?user_id=eq.${userId}&broker_account_id=eq.${accountId}&order=created_at.desc&limit=30&select=summary,model_version,created_at,regime,payload`),
        restAdmin(`/paper_account_marks?user_id=eq.${userId}&broker_account_id=eq.${accountId}&order=observed_at.desc&limit=1000&select=observed_at,equity,payload`),
        restAdmin(`/broker_orders?user_id=eq.${userId}&broker_account_id=eq.${accountId}&order=updated_at.desc&limit=100&select=symbol,side,quantity,requested_price,status,payload,updated_at`),
      ]);
      if (!decisions.ok || !orders.ok || !marks.ok) throw new Error("Research evidence is unavailable");
      const orderRows = await orders.json() as JsonMap[];
      const strategySummary = await restRpc<JsonMap[]>("research_summary", {p_user_id: String(user.id)});
      const currentBroker = await fetchBrokerConnection(String(user.id));
      if (currentBroker?.id !== broker.id || currentBroker.updated_at !== broker.updated_at ||
          currentBroker.last_verified_status !== "verified" || currentBroker.trading_mode !== "paper" ||
          currentBroker.metadata?.account_number !== broker.metadata?.account_number) return json({error:"Broker connection changed; refresh evidence"},409);
      return json({ observations: observationRows, observations_truncated: observationsTruncated, evidence_as_of:evidenceAsOf,
        decisions: await decisions.json(), orders: orderRows,
        fill_summary: summarizeFills(orderRows), strategy_summary: strategySummary,
        account_marks: await marks.json(), source: "paper_broker_and_separate_shadow_simulations", performance_verified: false });
    }

    if ((path === "/worker/state/load" || path === "/worker/state/save") && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json() as {request_id: string; worker_id: string; expected_version?: number; state?: JsonMap};
      const request = await fetchExecutionRequest(body.request_id);
      if (!ownsLease(request, body.worker_id)) return json({ error: "Active owned lease required" }, 409);
      if (!request) return json({ error: "Request not found" }, 404);
      if (path.endsWith("/save")) {
        const version = await restRpc<number>("save_strategy_runtime_state", { p_request_id: request.id, p_worker_id: body.worker_id,
          p_expected_version: body.expected_version, p_state: body.state });
        return json({ version });
      }
      const broker = await fetchBrokerConnection(String(request.user_id));
      const accountId = encodeURIComponent(String(broker?.metadata?.account_number ?? ""));
      if (String(request.broker_account_id ?? "") !== String(broker?.metadata?.account_number ?? "")) return json({error:"Broker account changed during execution"},409);
      const response = await restAdmin(`/strategy_runtime_state?user_id=eq.${request.user_id}&broker_connection_id=eq.${request.broker_connection_id}&strategy_id=eq.${encodeURIComponent(request.strategy_id)}&broker_account_id=eq.${accountId}&select=version,state`);
      if (!response.ok) throw new Error("Risk state unavailable");
      const rows = await response.json() as JsonMap[];
      return json(rows[0] ?? { version: 0, state: {} });
    }

    if (path === "/worker/research/evidence" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as {offset?: number};
      const offset = Math.max(0, Math.floor(Number(body.offset ?? 0)));
      const response = await restAdmin(`/research_observations?order=observed_at.asc,execution_request_id.asc,strategy.asc&offset=${offset}&limit=1000&select=user_id,broker_account_id,execution_request_id,strategy,observed_at,equity,payload`);
      if (!response.ok) throw new Error("Research evidence unavailable");
      return json({ observations: await response.json() });
    }

    if (path === "/me/execution/run" && req.method === "POST") {
      const user = await requireUser(req);
      const broker = await fetchBrokerConnection(String(user.id));
      if (!broker?.enabled || !broker.api_key_encrypted || !broker.secret_key_encrypted) {
        return json({ error: "Verify your Alpaca broker connection before requesting a run." }, 400);
      }
      const existingJob = await findOpenTradeRequest(String(user.id));
      if (existingJob) {
        return json({ job: sanitizeExecutionRequest(existingJob), duplicate: true }, 202);
      }
      const body = await req.json().catch(() => ({})) as JsonMap;
      const sourcePayload = typeof body.payload === "object" && body.payload ? body.payload as JsonMap : {};
      const job = await enqueueExecutionRequest(user, broker, "manual", sourcePayload);
      const dispatch: JsonMap = { status: "queued", executor: "worker_pool" };
      await audit(String(user.id), "execution_request_queued", { request_id: job?.id ?? null });
      return json({ job: sanitizeExecutionRequest(job), dispatch }, 202);
    }

    if (path === "/control" && req.method === "GET") {
      return json(await loadControlState());
    }

    if (path === "/control" && req.method === "POST") {
      const user = await requireUser(req);
      const body = await req.json().catch(() => ({})) as { action?: string };
      if (!body.action) return json({ error: "action is required" }, 400);
      const state = await applyControlAction(body.action, String((user.user_metadata as JsonMap | undefined)?.display_name ?? user.email ?? user.id));
      await audit(String(user.id), "control_action", { action: body.action });
      return json(state);
    }

    if (path === "/control/reset_daily_loss" && req.method === "POST") {
      const user = await requireUser(req);
      const today = new Date().toISOString().slice(0, 10);
      await restAdmin(`/daily_risk_state?user_id=eq.${encodeURIComponent(String(user.id))}&trading_day=eq.${today}`, {
        method: "PATCH",
        headers: { "Prefer": "return=minimal" },
        body: JSON.stringify({
          breached: false,
          breached_at: null,
          reset_required: false,
          metadata: { reset_by: String((user.user_metadata as JsonMap | undefined)?.display_name ?? user.email ?? user.id), reset_at: new Date().toISOString() },
        }),
      });
      await appendControlEvent("daily_loss_reset", { trading_day: today }, null, String(user.id));
      return json({ ok: true, trading_day: today });
    }

    if (path === "/control/run_once" && req.method === "POST") {
      const user = await requireUser(req);
      const broker = await fetchBrokerConnection(String(user.id));
      if (broker?.enabled && broker.api_key_encrypted && broker.secret_key_encrypted) {
        const existingJob = await findOpenTradeRequest(String(user.id));
        if (existingJob) {
          return json({ job: sanitizeExecutionRequest(existingJob), duplicate: true }, 202);
        }
        const actor = String((user.user_metadata as JsonMap | undefined)?.display_name ?? user.email ?? user.id);
        const job = await enqueueExecutionRequest(user, broker, "control_plane");
        const result = { status: "queued", executor: "worker_pool", actor };
        await audit(String(user.id), "run_once_dispatch", { request_id: job?.id ?? null });
        return json({ ...result, job: sanitizeExecutionRequest(job) }, 202);
      }
      return json({ error: "Verify your Alpaca broker connection before changing live controls." }, 400);
    }

    if (path === "/worker/execution/claim-next" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { worker_id?: string; lease_seconds?: number; capacity?: number };
      const workerId = String(body.worker_id ?? "").trim();
      if (!workerId) return json({ error: "worker_id is required" }, 400);

      await restRpc<number>("requeue_expired_execution_requests");
      await schedulePaperExecutions();
      const claimed = await restRpc<ExecutionRequestRow[]>("claim_execution_request", {
        p_worker_id: workerId,
        p_lease_seconds: Math.max(15, Math.min(Number(body.lease_seconds ?? 90), 600)),
      });
      const request = claimed[0] ?? null;
      await restAdmin("/worker_heartbeats", {
        method: "POST",
        headers: { "Prefer": "resolution=merge-duplicates,return=minimal" },
        body: JSON.stringify({
          worker_id: workerId,
          version: "v2",
          capacity: Math.max(1, Number(body.capacity ?? 1)),
          active_jobs: request ? 1 : 0,
          metadata: { source: "edge_api" },
          last_seen_at: new Date().toISOString(),
        }),
      });
      if (!request) {
        return json({ request: null, worker_id: workerId });
      }
      await appendExecutionEvent(String(request.user_id), request.id, "execution_leased", {
        worker_id: workerId,
        lease_expires_at: request.lease_expires_at,
      });

      const brokerRow = request.broker_connection_id ? await fetchBrokerConnection(String(request.user_id)) : null;
      const profileRes = await restAdmin(`/profiles?id=eq.${encodeURIComponent(String(request.user_id))}&select=*`);
      const profile = ((await profileRes.json()) as JsonMap[])[0] ?? null;
      if (brokerRow) {
        await audit(String(request.user_id), "broker_secret_decrypt", { request_id: request.id, worker_id: workerId });
      }
      const secrets = await readStoredBrokerSecrets(brokerRow, decryptSecret);
      if (!secrets.readable) {
        // Never return ciphertext, keys or raw crypto errors. End the owned
        // lease explicitly instead of leaking it into repeated expiry retries.
        await restRpc("transition_execution_request", {
          p_request_id: request.id, p_worker_id: workerId,
          p_from_status: "leased", p_to_status: "failed",
          p_error_text: "broker_credentials_unreadable_reverification_required",
        });
        await appendExecutionEvent(String(request.user_id), request.id, "broker_credentials_unreadable", {});
        if (brokerRow?.updated_at) {
          await restAdmin(`/broker_connections?id=eq.${encodeURIComponent(brokerRow.id)}&updated_at=eq.${encodeURIComponent(brokerRow.updated_at)}`, {
            method: "PATCH", headers: { "Prefer": "return=minimal" },
            body: JSON.stringify({last_verified_status:"failed",last_error:"Stored credentials are unreadable. Replace both Paper keys, save and verify."}),
          });
        }
        return json({ request: null, worker_id: workerId, blocked: "broker_reverification_required" });
      }
      return json({
        request: sanitizeExecutionRequest(request),
        profile,
        broker_connection: brokerRow ? {
          id: brokerRow.id,
          broker_name: brokerRow.broker_name,
          trading_mode: brokerRow.trading_mode,
          base_url: brokerRow.base_url,
          account_label: brokerRow.account_label,
          api_key: secrets.apiKey,
          secret_key: secrets.secretKey,
        } : null,
      });
    }

    if (path === "/worker/execution/start" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { request_id?: string; worker_id?: string };
      if (!body.request_id || !body.worker_id) return json({ error: "request_id and worker_id are required" }, 400);
      const request = await fetchExecutionRequest(body.request_id);
      if (!request) return json({ error: "Request not found" }, 404);
      if (!ownsLease(request, body.worker_id, "leased")) {
        return json({ error: "Request is not leased by this worker" }, 409);
      }
      const control = await loadControlState();
      const connection = await fetchBrokerConnection(String(request.user_id));
      const brokerAllowed = connection?.enabled && connection.last_verified_status === "verified"
        && connection.id === request.broker_connection_id && connection.trading_mode === "paper"
        && String(request.broker_account_id ?? "") === String(connection.metadata?.account_number ?? "");
      // Pause and a daily-loss breach still run, for protective sells only.
      const allowed = !control.emergency_stop && !!brokerAllowed;
      const today = new Date().toISOString().slice(0, 10);
      const dailyRiskRes = await restAdmin(`/daily_risk_state?user_id=eq.${encodeURIComponent(String(request.user_id))}&trading_day=eq.${today}&select=*`);
      const dailyRiskRows = await dailyRiskRes.json() as JsonMap[];
      const dailyRisk = dailyRiskRows[0] ?? null;
      const entriesBlocked = entriesBlockedReason(control, dailyRisk);
      await appendControlEvent("execution_control_check", {
        request_id: request.id,
        worker_id: body.worker_id,
        allowed,
        entries_blocked_reason: entriesBlocked,
        control,
      }, request.id, String(request.user_id), Number(control.command_version ?? 1));
      if (!allowed) {
        await restRpc<ExecutionRequestRow[]>("transition_execution_request", {
          p_request_id: request.id,
          p_worker_id: body.worker_id,
          p_from_status: "leased",
          p_to_status: "cancelled",
          p_error_text: "control_plane_blocked",
        });
        return json({ error: "Control plane blocked execution" }, 409);
      }
      const transitioned = await restRpc<ExecutionRequestRow[]>("transition_execution_request", {
        p_request_id: request.id,
        p_worker_id: body.worker_id,
        p_from_status: "leased",
        p_to_status: "running",
      });
      const row = transitioned[0] ?? null;
      if (!row) return json({ error: "Could not transition request to running" }, 409);
      await appendExecutionEvent(String(request.user_id), request.id, "execution_running", {
        worker_id: body.worker_id,
        control_version: control.command_version ?? 1,
      });
      return json({ ok: true, request: sanitizeExecutionRequest(row), control, entries_blocked_reason: entriesBlocked });
    }

    if (path === "/worker/execution/event" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { request_id?: string; stage?: string; payload?: JsonMap };
      if (!body.request_id || !body.stage) return json({ error: "request_id and stage are required" }, 400);
      const request = await fetchExecutionRequest(body.request_id);
      if (!request) return json({ error: "Request not found" }, 404);
      await appendExecutionEvent(String(request.user_id), request.id, body.stage, body.payload ?? {});
      if (body.stage === "execution_aborted" || body.stage === "execution_blocked") {
        await appendControlEvent(body.stage, body.payload ?? {}, request.id, String(request.user_id));
      }
      return json({ ok: true });
    }

    if (path === "/worker/risk/event" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { request_id?: string; event_type?: string; payload?: JsonMap };
      if (!body.request_id || !body.event_type) return json({ error: "request_id and event_type are required" }, 400);
      const request = await fetchExecutionRequest(body.request_id);
      if (!request) return json({ error: "Request not found" }, 404);
      await appendRiskEvent(String(request.user_id), request.id, body.event_type, body.payload ?? {});
      return json({ ok: true });
    }

    if (path === "/worker/orders/prepare" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { request_id?: string; worker_id?: string; order?: JsonMap };
      if (!body.request_id || !body.order) return json({ error: "request_id and order are required" }, 400);
      const request = await fetchExecutionRequest(body.request_id);
      if (!request) return json({ error: "Request not found" }, 404);
      if (!ownsLease(request, body.worker_id)) return json({ error: "Active owned lease required before broker submission" }, 409);
      const broker = await fetchBrokerConnection(String(request.user_id));
      if (!broker?.enabled || broker.last_verified_status !== "verified"
        || String(request.broker_account_id ?? "") !== String(broker.metadata?.account_number ?? "")) return json({error:"Broker verification changed during execution"},409);
      // Server-side guard: only sells pass while entries are blocked.
      const control = await loadControlState();
      if (control.emergency_stop) return json({ error: "Emergency stop is active" }, 409);
      if (String(body.order.side ?? "").toUpperCase() !== "SELL") {
        const today = new Date().toISOString().slice(0, 10);
        const riskRes = await restAdmin(`/daily_risk_state?user_id=eq.${encodeURIComponent(String(request.user_id))}&trading_day=eq.${today}&select=*`);
        if (!riskRes.ok) throw new Error("Daily risk state unavailable");
        const riskRows = await riskRes.json() as JsonMap[];
        const blocked = entriesBlockedReason(control, riskRows[0] ?? null);
        if (blocked) return json({ error: `Entries are blocked: ${blocked}` }, 409);
      }
      const order = await upsertBrokerOrder(request, body.order);
      if (!order) return json({ error: "client_order_id is required" }, 400);
      await appendBrokerOrderEvent(String(request.user_id), request.id, order.id, "created", body.order);
      return json({ ok: true, order_id: order.id, client_order_id: order.client_order_id });
    }

    if (path === "/worker/orders/update" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { request_id?: string; order?: JsonMap };
      if (!body.request_id || !body.order) return json({ error: "request_id and order are required" }, 400);
      const request = await fetchExecutionRequest(body.request_id);
      if (!request) return json({ error: "Request not found" }, 404);
      const orderPayload = body.order;
      const clientOrderId = String(orderPayload.client_order_id ?? "").trim();
      if (!clientOrderId) return json({ error: "client_order_id is required" }, 400);
      const existingRes = await restAdmin(`/broker_orders?client_order_id=eq.${encodeURIComponent(clientOrderId)}&select=*`);
      if (!existingRes.ok) throw new Error("Broker order lookup unavailable");
      const existingOrders = await existingRes.json() as BrokerOrderRow[];
      const existingOrder = existingOrders[0];
      if (!existingOrder) return json({error:"Broker order not found"},404);
      const eventPolicy = brokerOrderEventPolicy(request, existingOrder, orderPayload.event_type);
      if (eventPolicy === "event_only") {
        await appendBrokerOrderEvent(String(request.user_id), request.id, existingOrder.id, "duplicate_blocked", orderPayload);
        return json({ok:true,broker_order_id:existingOrder.id,preserved_status:existingOrder.status});
      }
      const patched = await patchBrokerOrderByClientOrderId(clientOrderId, {
        broker_order_id: typeof orderPayload.order_id === "string" ? orderPayload.order_id : null,
        status: typeof orderPayload.status === "string" ? orderPayload.status.toLowerCase() : "created",
        payload: orderPayload,
        submitted_at: typeof orderPayload.status === "string" && ["submit_requested", "submit_acknowledged"].includes(orderPayload.status) ? new Date().toISOString() : undefined,
        reconciled_at: typeof orderPayload.status === "string" && ["reconciled", "filled", "cancelled", "rejected", "partial_fill"].includes(orderPayload.status) ? new Date().toISOString() : undefined,
      });
      if (!patched) return json({ error: "Broker order not found" }, 404);
      const eventType = typeof orderPayload.event_type === "string" ? orderPayload.event_type : String(orderPayload.status ?? "updated");
      await appendBrokerOrderEvent(String(request.user_id), request.id, patched.id, eventType, orderPayload);
      return json({ ok: true, broker_order_id: patched.id });
    }

    if (path === "/worker/execution/reconcile" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { request_id?: string; client_order_id?: string };
      if (!body.request_id) return json({ error: "request_id is required" }, 400);
      const request = await fetchExecutionRequest(body.request_id);
      if (!request) return json({ error: "Request not found" }, 404);
      const brokerRow = await fetchBrokerConnection(String(request.user_id));
      if (!brokerRow) return json({ error: "Broker connection missing" }, 404);
      const reconciled = await reconcileBrokerOrdersForRequest(request, brokerRow, body.client_order_id ?? null);
      return json({ ok: true, orders: reconciled });
    }

    if (path === "/worker/reconcile/open" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { limit?: number };
      const limit = Math.max(1, Math.min(Number(body.limit ?? 20), 100));
      const ordersRes = await restAdmin(`/broker_orders?status=in.(submit_requested,submit_acknowledged,partial_fill,reconciliation_pending,cancel_requested,reconciled)&order=updated_at.asc&limit=${limit}&select=execution_request_id`);
      const rows = await ordersRes.json() as Array<{ execution_request_id?: string | null }>;
      const requestIds = [...new Set(rows.map((row) => String(row.execution_request_id ?? "")).filter(Boolean))];
      const results: JsonMap[] = [];
      for (const requestId of requestIds) {
        const request = await fetchExecutionRequest(requestId);
        if (!request) continue;
        const brokerRow = await fetchBrokerConnection(String(request.user_id));
        if (!brokerRow) continue;
        const reconciled = await reconcileBrokerOrdersForRequest(request, brokerRow, null);
        results.push({ request_id: request.id, orders: reconciled });
      }
      return json({ ok: true, reconciled: results });
    }

    if (path === "/worker/execution/complete" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { request_id?: string; status?: string; result?: JsonMap; error?: string; worker_id?: string };
      if (!body.request_id || !body.status) return json({ error: "request_id and status are required" }, 400);
      const request = await fetchExecutionRequest(body.request_id);
      if (!request) return json({ error: "Request not found" }, 404);
      if (request.worker_id !== body.worker_id) {
        return json({ error: "Worker ownership mismatch" }, 409);
      }
      const normalizedStatus = ["succeeded", "failed", "skipped", "cancelled", "dead_letter", "reconcile_pending"].includes(body.status)
        ? body.status
        : "failed";
      if (request.status === normalizedStatus) return json({ ok: true, duplicate: true });
      if (!ownsLease(request, body.worker_id)) {
        return json({ error: "Active owned lease required to complete execution" }, 409);
      }
      // Do not mark a run successful before its evidence is durably recorded.
      if (body.result && typeof body.result === "object") await persistExecutionArtifacts(request, body.result);
      const completed = await restAdmin(`/execution_requests?id=eq.${encodeURIComponent(body.request_id)}&worker_id=eq.${encodeURIComponent(String(body.worker_id))}&status=eq.running&lease_expires_at=gt.${encodeURIComponent(new Date().toISOString())}`, {
        method: "PATCH",
        headers: { "Prefer": "return=representation" },
        body: JSON.stringify({
          status: normalizedStatus,
          completed_at: new Date().toISOString(),
          result: body.result ?? {},
          error_text: body.error ?? null,
          worker_id: body.worker_id ?? request.worker_id ?? null,
          lease_expires_at: null,
        }),
      });
      const completedRows = await completed.json() as JsonMap[];
      if (!completed.ok || !completedRows.length) return json({ error: "Execution lease changed during completion" }, 409);
      await appendExecutionEvent(String(request.user_id), request.id, "execution_completed", {
        status: normalizedStatus,
        worker_id: body.worker_id ?? request.worker_id ?? null,
      });
      await audit(String(request.user_id), "execution_request_completed", {
        request_id: request.id,
        status: normalizedStatus,
        worker_id: body.worker_id ?? request.worker_id ?? null,
      });
      return json({ ok: true, request_id: body.request_id, status: normalizedStatus });
    }

    if (path === "/worker/execution/heartbeat" && req.method === "POST") {
      if (!sharedWorkerAuthorized(req)) return json({ error: "Unauthorized" }, 401);
      const body = await req.json().catch(() => ({})) as { worker_id?: string; request_id?: string; lease_seconds?: number; active_jobs?: number; capacity?: number };
      const workerId = String(body.worker_id ?? "").trim();
      if (!workerId) return json({ error: "worker_id is required" }, 400);
      await restAdmin("/worker_heartbeats", {
        method: "POST",
        headers: { "Prefer": "resolution=merge-duplicates,return=minimal" },
        body: JSON.stringify({
          worker_id: workerId,
          version: "v2",
          capacity: Math.max(1, Number(body.capacity ?? 1)),
          active_jobs: Math.max(0, Number(body.active_jobs ?? 0)),
          metadata: { source: "edge_api" },
          last_seen_at: new Date().toISOString(),
        }),
      });
      let renewed = true;
      if (body.request_id) {
        renewed = await restRpc<boolean>("renew_execution_request_lease", {
          p_request_id: body.request_id,
          p_worker_id: workerId,
          p_lease_seconds: Math.max(15, Math.min(Number(body.lease_seconds ?? 90), 600)),
        });
      }
      return json({ ok: true, worker_id: workerId, renewed });
    }

    if (path === "/worker/jobs/claim" && req.method === "POST") {
      const body = await req.json().catch(() => ({})) as { job_id?: string };
      if (!body.job_id) return json({ error: "job_id is required" }, 400);
      const jobRes = await restAdmin(`/execution_jobs?id=eq.${encodeURIComponent(body.job_id)}&select=*`);
      const jobRows = await jobRes.json() as JsonMap[];
      const job = jobRows[0];
      if (!job) return json({ error: "Job not found" }, 404);
      const expectedToken = String(((job.payload as JsonMap | undefined)?.claim_token ?? ""));
      if (!workerAuthorized(req, expectedToken)) return json({ error: "Unauthorized" }, 401);
      if (!["queued", "claimed"].includes(String(job.status ?? ""))) {
        return json({ error: "Job is not claimable", job: sanitizeJob(job) }, 409);
      }
      await restAdmin(`/execution_jobs?id=eq.${encodeURIComponent(body.job_id)}`, {
        method: "PATCH",
        headers: { "Prefer": "return=representation" },
        body: JSON.stringify({
          status: "running",
          started_at: new Date().toISOString(),
        }),
      });
      const broker = job.broker_connection_id
        ? await restAdmin(`/broker_connections?id=eq.${encodeURIComponent(String(job.broker_connection_id))}&select=*`)
        : null;
      const brokerRow = broker ? ((await broker.json()) as BrokerConnectionRow[])[0] ?? null : null;
      const profileRes = await restAdmin(`/profiles?id=eq.${encodeURIComponent(String(job.user_id))}&select=*`);
      const profile = ((await profileRes.json()) as JsonMap[])[0] ?? null;
      return json({
        job: sanitizeJob({
          ...job,
          status: "running",
        }),
        profile,
        broker_connection: brokerRow ? {
          id: brokerRow.id,
          broker_name: brokerRow.broker_name,
          trading_mode: brokerRow.trading_mode,
          base_url: brokerRow.base_url,
          account_label: brokerRow.account_label,
          api_key: await decryptSecret(brokerRow.api_key_encrypted),
          secret_key: await decryptSecret(brokerRow.secret_key_encrypted),
        } : null,
      });
    }

    if (path === "/worker/jobs/complete" && req.method === "POST") {
      const body = await req.json().catch(() => ({})) as { job_id?: string; status?: string; result?: JsonMap; error?: string };
      if (!body.job_id || !body.status) return json({ error: "job_id and status are required" }, 400);
      const jobRes = await restAdmin(`/execution_jobs?id=eq.${encodeURIComponent(body.job_id)}&select=*`);
      const jobRows = await jobRes.json() as JsonMap[];
      const job = jobRows[0];
      if (!job) return json({ error: "Job not found" }, 404);
      const expectedToken = String(((job.payload as JsonMap | undefined)?.claim_token ?? ""));
      if (!workerAuthorized(req, expectedToken)) return json({ error: "Unauthorized" }, 401);
      const normalizedStatus = ["succeeded", "failed", "skipped", "cancelled"].includes(body.status) ? body.status : "failed";
      await restAdmin(`/execution_jobs?id=eq.${encodeURIComponent(body.job_id)}`, {
        method: "PATCH",
        headers: { "Prefer": "return=representation" },
        body: JSON.stringify({
          status: normalizedStatus,
          completed_at: new Date().toISOString(),
          result: body.result ?? {},
          error_text: body.error ?? null,
        }),
      });
      return json({ ok: true, job_id: body.job_id, status: normalizedStatus });
    }

    return json({ error: "Not found" }, 404);
  } catch (e) {
    const message = String(e);
    if (message === "Unauthorized" || message.endsWith("Unauthorized")) return json({ error: "Unauthorized" }, 401);
    if (message.includes("Rate limit exceeded")) return json({ error: "Too many attempts. Please wait a minute and try again." }, 429);
    if (message === "Verified broker connection required") return json({ error: message }, 412);
    return json({ error: message }, 500);
  }
});
