"""
features
========

Turning raw PostgreSQL statistics into the derived, per-interval metrics the ML
models actually consume.

Most ``pg_stat_*`` columns are CUMULATIVE counters (totals since the last stats
reset). A single reading tells you the all-time total, not "what is happening
right now". So we take two snapshots a short interval apart and divide the
DELTA by the elapsed time to get rates — e.g. transactions-per-second, or the
average I/O read latency over the interval. That derived view is what reveals
problems as they unfold.

The two functions here are deliberately separate from the collector loop so the
derivation logic can be unit-reasoned about (and reused) on its own.
"""

from __future__ import annotations

import psycopg


# The columns the anomaly detector treats as the multivariate "state" of the DB.
# Chosen to span the three failure modes the lab can induce:
#   io_read_latency_ms, blks_read_rate, cache_hit_ratio -> I/O / seq-scan storms
#   dead_tuple_ratio                                     -> vacuum lag / bloat
#   active_connections                                   -> connection pressure
#   tps                                                  -> overall load context
FEATURE_COLUMNS = [
    "io_read_latency_ms",
    "tps",
    "cache_hit_ratio",
    "active_connections",
    "dead_tuple_ratio",
    "blks_read_rate",
]


# One query that gathers every raw counter/gauge we need, in a single
# round-trip, using CTEs for readability:
#   d = database-wide IO + transaction counters (pg_stat_database)
#   a = live client connection counts (pg_stat_activity)
#   t = dead/live tuple gauges of the churn table (pg_stat_user_tables)
# The LEFT JOIN on t handles the case where lab_events has no stats row yet.
_SNAPSHOT_SQL = """
    WITH d AS (
        SELECT blk_read_time, blks_read, blks_hit,
               xact_commit + xact_rollback AS xacts
        FROM pg_stat_database
        WHERE datname = current_database()
    ),
    a AS (
        SELECT count(*) AS total_connections,
               count(*) FILTER (WHERE state = 'active') AS active_connections
        FROM pg_stat_activity
        WHERE backend_type = 'client backend'
    ),
    t AS (
        SELECT n_dead_tup AS dead_tuples, n_live_tup AS live_tuples
        FROM pg_stat_user_tables
        WHERE relname = 'lab_events'
    )
    SELECT d.blk_read_time, d.blks_read, d.blks_hit, d.xacts,
           a.total_connections, a.active_connections,
           COALESCE(t.dead_tuples, 0), COALESCE(t.live_tuples, 0)
    FROM d CROSS JOIN a LEFT JOIN t ON true;
"""


def snapshot(conn: psycopg.Connection) -> dict[str, float]:
    """Read one raw snapshot of the cumulative counters and current gauges."""
    with conn.cursor() as cur:
        cur.execute(_SNAPSHOT_SQL)
        row = cur.fetchone()
    keys = [
        "blk_read_time", "blks_read", "blks_hit", "xacts",
        "total_connections", "active_connections", "dead_tuples", "live_tuples",
    ]
    # Cast everything to float so later arithmetic never trips on Decimal/None.
    return {k: float(v if v is not None else 0.0) for k, v in zip(keys, row)}


def derive(prev: dict[str, float], cur: dict[str, float], dt_seconds: float) -> dict[str, float]:
    """Compute per-interval metrics from two snapshots and the elapsed time.

    Parameters
    ----------
    prev, cur:
        The earlier and later raw snapshots (from :func:`snapshot`).
    dt_seconds:
        Wall-clock seconds between them (must be > 0).

    Returns
    -------
    A dict whose keys match the non-timestamp columns of ``lab_metrics``.
    """
    # Guard the time delta so we never divide by zero.
    dt = dt_seconds if dt_seconds > 0 else 1.0

    # Counter deltas. max(0, ...) protects against a stats reset making a delta
    # negative (which would otherwise produce nonsense rates).
    d_read_time = max(0.0, cur["blk_read_time"] - prev["blk_read_time"])  # ms
    d_blks_read = max(0.0, cur["blks_read"] - prev["blks_read"])
    d_blks_hit = max(0.0, cur["blks_hit"] - prev["blks_hit"])
    d_xacts = max(0.0, cur["xacts"] - prev["xacts"])

    # I/O read latency = time spent reading / blocks read. Undefined when no
    # disk reads happened (everything was cached) -> report 0 (= no pressure).
    if d_blks_read > 0:
        io_read_latency_ms = d_read_time / d_blks_read
    else:
        io_read_latency_ms = 0.0

    # Cache hit ratio over the interval. If nothing touched the buffer cache,
    # call it fully cached (1.0) — the neutral, healthy value.
    blks_touched = d_blks_hit + d_blks_read
    cache_hit_ratio = d_blks_hit / blks_touched if blks_touched > 0 else 1.0

    # Dead-tuple ratio is a point-in-time gauge, not a rate.
    tuples = cur["dead_tuples"] + cur["live_tuples"]
    dead_tuple_ratio = cur["dead_tuples"] / tuples if tuples > 0 else 0.0

    return {
        "io_read_latency_ms": io_read_latency_ms,
        "tps": d_xacts / dt,
        "cache_hit_ratio": cache_hit_ratio,
        "active_connections": int(cur["active_connections"]),
        "total_connections": int(cur["total_connections"]),
        "dead_tuples": int(cur["dead_tuples"]),
        "live_tuples": int(cur["live_tuples"]),
        "dead_tuple_ratio": dead_tuple_ratio,
        "blks_read_rate": d_blks_read / dt,
    }
