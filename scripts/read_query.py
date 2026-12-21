"""Bounded retries for explicitly allowlisted read diagnostics, never mutations."""
import json
import math
import socket
import time
import urllib.error
import urllib.request

READ_ACTIONS = frozenset({"status", "performance", "review-orders", "review-execution-costs",
                          "review-experiments", "audit-research"})
TRANSIENT_HTTP = frozenset({429, 502, 503, 504, 544})


def read_query(request, action, *, opener=urllib.request.urlopen, monotonic=time.monotonic, sleep=time.sleep):
    """55s retry-start budget; socket timeouts are not strict total cancellation."""
    if action not in READ_ACTIONS:
        with opener(request, timeout=45) as response:
            return json.load(response)
    deadline = monotonic() + 55
    for attempt in range(3):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Read diagnostic retry budget exhausted")
        try:
            with opener(request, timeout=min(20, remaining)) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code not in TRANSIENT_HTTP or attempt == 2:
                exc.close()
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                delay = float(retry_after) if retry_after is not None else 2**attempt
                if not math.isfinite(delay) or delay < 0:
                    delay = 2**attempt
            except (ValueError, TypeError):
                delay = 2**attempt
            exc.close()
        except urllib.error.URLError as exc:
            if not isinstance(exc.reason, (TimeoutError, ConnectionError)) or attempt == 2:
                raise
            delay = 2**attempt
        except (TimeoutError, socket.timeout):
            if attempt == 2:
                raise
            delay = 2**attempt
        # Do not start another request when retry/backoff would exhaust the budget.
        if delay > 5 or delay >= deadline - monotonic():
            raise TimeoutError("Read diagnostic retry budget exhausted") from None
        sleep(delay)
    raise AssertionError("Unreachable retry state")
