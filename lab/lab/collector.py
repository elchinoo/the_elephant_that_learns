"""
collector
=========

The metrics sampler. It runs forever, taking a snapshot of PostgreSQL's
statistics every ``collect_interval_s`` seconds, deriving the per-interval rates
(see ``features.py``), and appending one row to ``lab_metrics``.

That growing ``lab_metrics`` table is the single source of truth the anomaly
detector and the forecaster both read from. Keeping it in PostgreSQL means you
can also just ``SELECT * FROM lab_metrics ORDER BY ts DESC LIMIT 20;`` to see
exactly what the models see — no hidden state.
"""

from __future__ import annotations

import time

from lab import db, features


# The INSERT mirrors the lab_metrics columns derived in features.derive().
_INSERT_SQL = """
    INSERT INTO lab_metrics (
        io_read_latency_ms, tps, cache_hit_ratio,
        active_connections, total_connections,
        dead_tuples, live_tuples, dead_tuple_ratio, blks_read_rate
    ) VALUES (
        %(io_read_latency_ms)s, %(tps)s, %(cache_hit_ratio)s,
        %(active_connections)s, %(total_connections)s,
        %(dead_tuples)s, %(live_tuples)s, %(dead_tuple_ratio)s, %(blks_read_rate)s
    );
"""

# Persist a query-stats snapshot every Nth collector tick (keeps lab_query_stats
# from growing too fast while still giving good per-query history).
QUERY_STATS_EVERY = 5

# Copy the current top queries (by total time) from pg_stat_statements into our
# own history table. We skip the monitoring noise and our own bookkeeping
# queries so the advisor sees the real application workload.
_QUERY_STATS_SNAPSHOT_SQL = """
    INSERT INTO lab_query_stats
        (queryid, query, calls, total_exec_time_ms, mean_exec_time_ms, rows)
    SELECT queryid, query, calls, total_exec_time, mean_exec_time, rows
    FROM pg_stat_statements
    WHERE query NOT ILIKE '%pg_stat_statements%'
      AND query NOT ILIKE '%lab_metrics%'
      AND query NOT ILIKE '%lab_control%'
      AND query NOT ILIKE '%lab_query_stats%'
    ORDER BY total_exec_time DESC
    LIMIT 25;
"""


def _snapshot_query_stats(conn) -> None:
    """Append the current top-25 queries to the lab_query_stats history table."""
    with conn.cursor() as c:
        c.execute(_QUERY_STATS_SNAPSHOT_SQL)


def run() -> None:
    """Sample, derive, store — once per interval, until interrupted."""
    from lab.config import CONFIG  # local import keeps module import side-effect free

    interval = CONFIG.collect_interval_s
    print(f"collector: sampling pg_stat_* every {interval:.1f}s. Ctrl-C to stop.")

    with db.connect() as conn:
        # Prime the loop with a first snapshot; we need TWO to compute a delta.
        prev = features.snapshot(conn)
        prev_t = time.monotonic()
        tick = 0  # counts iterations so we snapshot query stats less often

        try:
            while True:
                time.sleep(interval)
                tick += 1

                # Take the next snapshot and measure the real elapsed time
                # (sleep is approximate; using the true delta keeps rates honest).
                cur = features.snapshot(conn)
                now_t = time.monotonic()
                dt = now_t - prev_t

                metrics = features.derive(prev, cur, dt)

                # Persist the derived row.
                with conn.cursor() as c:
                    c.execute(_INSERT_SQL, metrics)

                # Every few ticks, also persist a snapshot of the top queries
                # into lab_query_stats. This builds the per-query HISTORY the
                # missing-index advisor uses, and lets you "go back in time".
                if tick % QUERY_STATS_EVERY == 0:
                    _snapshot_query_stats(conn)

                # A compact live heartbeat so you can see it working in the
                # terminal even without the dashboard.
                print(
                    f"collector: tps={metrics['tps']:6.1f} "
                    f"io_lat={metrics['io_read_latency_ms']:5.2f}ms "
                    f"conns={metrics['total_connections']:3d} "
                    f"dead%={metrics['dead_tuple_ratio'] * 100:4.1f} "
                    f"blk_read/s={metrics['blks_read_rate']:8.0f}"
                )

                # The current snapshot becomes the baseline for the next delta.
                prev, prev_t = cur, now_t
        except KeyboardInterrupt:
            print("\ncollector: stopped.")
