-- Pause and the daily-loss breaker stop NEW exposure, not protective sells.
-- Cycles keep being scheduled; /worker/execution/start tells the worker that
-- entries are blocked and /worker/orders/prepare refuses any BUY. Emergency
-- stop still schedules nothing.
create or replace function public.schedule_paper_executions(p_market_open boolean)
returns integer
language plpgsql
security definer
set search_path = public, pg_temp
as $$
declare
  inserted_count integer := 0;
  slot bigint := floor(extract(epoch from now()) / 900);
begin
  if not pg_try_advisory_xact_lock(681752104) then
    return 0;
  end if;
  insert into public.autonomous_runtime(id, last_tick_at, market_open, last_queued_count)
  values ('paper', now(), p_market_open, 0)
  on conflict (id) do update set last_tick_at = excluded.last_tick_at,
    market_open = excluded.market_open, last_queued_count = 0;
  if not p_market_open then return 0; end if;
  if not exists (
    select 1 from public.control_state where id = 'global'
      and state->>'trading_enabled' in ('true', 'false')
      and coalesce(state->>'emergency_stop', 'false') = 'false'
      and coalesce(state->>'mode', 'paper') = 'paper'
  ) then return 0; end if;

  insert into public.execution_requests (
    user_id, broker_connection_id, broker_account_id, strategy_id, trigger_type,
    requested_mode, idempotency_key, priority, actor, payload
  )
  select b.user_id, b.id, coalesce(b.metadata->>'account_number',''), 'default', 'schedule', 'paper',
    'schedule:' || b.id::text || ':' || slot::text, 100,
    'autonomous-paper-scheduler', jsonb_build_object('schedule_slot', slot)
  from public.broker_connections b
  where b.enabled and b.last_verified_status = 'verified'
    and b.trading_mode = 'paper'
    and b.base_url = 'https://paper-api.alpaca.markets'
    and b.api_key_encrypted is not null and b.secret_key_encrypted is not null
    and coalesce(b.metadata->>'auto_execution_enabled', 'true') = 'true'
    and not exists (
      select 1 from public.execution_requests r where r.user_id = b.user_id
        and r.strategy_id = 'default'
        and r.status in ('queued', 'leased', 'running', 'retrying', 'reconcile_pending')
    )
  on conflict do nothing;
  get diagnostics inserted_count = row_count;
  update public.autonomous_runtime set last_queued_count = inserted_count where id = 'paper';
  return inserted_count;
end;
$$;

revoke all on function public.schedule_paper_executions(boolean) from public, anon, authenticated;
grant execute on function public.schedule_paper_executions(boolean) to service_role;

