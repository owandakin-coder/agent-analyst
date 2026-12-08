-- Latest cumulative broker receipts, with the immutable original submission reference.
-- Never join later duplicate attempts or different users/requests to an original order.
select o.user_id,o.broker_connection_id,o.broker_account_id,o.broker_order_id,
       o.side,o.quantity,o.requested_price,o.submitted_at,
       coalesce(o.payload->>'filled_qty',o.payload#>>'{payload,filled_qty}') as filled_qty,
       coalesce(o.payload->>'filled_avg_price',o.payload#>>'{payload,filled_avg_price}') as filled_avg_price,
       coalesce(o.payload->>'filled_at',o.payload#>>'{payload,filled_at}') as filled_at,
       s.payload->'execution_reference' as execution_reference
from public.broker_orders o
left join lateral (
  select e.payload from public.broker_order_events e
  where e.broker_order_id=o.id and e.user_id=o.user_id
    and e.execution_request_id=o.execution_request_id and e.event_type='submit_requested'
  order by e.created_at,e.id limit 1
) s on true
order by o.created_at,o.id;
