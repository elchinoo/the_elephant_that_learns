"""
diagnostics
===========

Direct, SQL-based health checks that complement the ML models: TABLE BLOAT and
DEAD-TUPLE accounting. These answer "is there bloat, and how bad?" with real
numbers, not inference — the talk's point that ML output should always be
cross-checkable with plain SQL.

We use the ``pgstattuple`` extension (enabled in db.bootstrap). ``pgstattuple``
physically scans a table/index and reports the exact percentage of space taken
by dead tuples and free space — the ground truth for bloat.
"""

from __future__ import annotations

import pandas as pd
import psycopg


def table_bloat(conn: psycopg.Connection, table: str = "lab_events") -> dict:
    """Measure real bloat for one table via pgstattuple.

    Returns a dict with the table's total size, the live/dead/free percentages,
    and the dead-tuple count. ``dead_tuple_percent`` is the headline bloat
    number — when VACUUM lags, it climbs; after VACUUM it drops back.
    """
    with conn.cursor() as cur:
        # pgstattuple_approx SAMPLES the table instead of scanning every page,
        # so it stays fast even on a multi-GB bloated table (a full pgstattuple
        # would read the whole relation and stall the dashboard). It returns the
        # same dead-tuple/free percentages we need.
        cur.execute("SELECT * FROM pgstattuple_approx(%s);", (table,))
        row = cur.fetchone()
        cols = [d.name for d in cur.description]
    stats = dict(zip(cols, row))

    # pg_size_pretty for a human-friendly total size.
    with conn.cursor() as cur:
        cur.execute("SELECT pg_size_pretty(pg_total_relation_size(%s));", (table,))
        pretty_size = cur.fetchone()[0]

    # pgstattuple_approx names live/free columns with an "approx_" prefix; the
    # exact pgstattuple uses bare names. `.get` with both keys keeps this working
    # whichever function is used.
    return {
        "table": table,
        "total_size": pretty_size,
        "live_tuple_percent": float(
            stats.get("approx_tuple_percent", stats.get("tuple_percent", 0.0))),
        "dead_tuple_percent": float(stats.get("dead_tuple_percent", 0.0)),
        "free_percent": float(
            stats.get("approx_free_percent", stats.get("free_percent", 0.0))),
        "dead_tuple_count": int(stats.get("dead_tuple_count", 0)),
    }


def dead_tuple_summary(conn: psycopg.Connection) -> pd.DataFrame:
    """Per-table dead/live tuple counts and last (auto)vacuum time.

    A quick fleet view: which tables are accumulating dead tuples and when they
    were last cleaned. ``lab_events`` (autovacuum disabled) will stand out once
    the churn knob is on.
    """
    sql = """
        SELECT relname AS table,
               n_live_tup AS live_tuples,
               n_dead_tup AS dead_tuples,
               CASE WHEN n_live_tup + n_dead_tup > 0
                    THEN round(100.0 * n_dead_tup / (n_live_tup + n_dead_tup), 1)
                    ELSE 0 END AS dead_pct,
               last_vacuum,
               last_autovacuum
        FROM pg_stat_user_tables
        ORDER BY n_dead_tup DESC;
    """
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()
        cols = [d.name for d in cur.description]
    return pd.DataFrame(rows, columns=cols)
