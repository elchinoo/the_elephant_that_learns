"""
db
==

Connection helper + one-shot schema bootstrap for the lab.

The lab keeps ALL of its state inside PostgreSQL (the talk's "eat your own dog
food" point): the knobs, the collected metrics, and the workload's working set
all live in tables here. That makes the moving parts observable with plain SQL
and lets the processes (workload / collector / dashboard) stay fully decoupled.

Tables created by :func:`bootstrap`:

    lab_control    one row of "knobs" the workload reads each loop. The
                   dashboard (or you, via SQL) UPDATEs it to change the load.
    lab_metrics    append-only time-series of derived metrics from the collector.
    lab_events     the workload's working set: point-read + insert + UPDATE
                   churn target. Autovacuum is DISABLED on it on purpose, so the
                   churn knob can pile up dead tuples and reproduce "vacuum lag".
    lab_bigtable   a large, mostly-uncached table the seq-scan storm hammers.
"""

from __future__ import annotations

from typing import Any

import psycopg

from lab.config import CONFIG


def connect(autocommit: bool = True) -> psycopg.Connection:
    """Open a psycopg (v3) connection to the lab database.

    Parameters
    ----------
    autocommit:
        Default True. Most lab statements are independent one-shots (sample a
        metric, run one churn UPDATE), so autocommit avoids holding long
        transactions open — which themselves would distort the stats we measure.
    """
    conn = psycopg.connect(CONFIG.dsn)
    conn.autocommit = autocommit
    return conn


# The knob columns and their defaults. Centralised so bootstrap, reset, and the
# dashboard all agree on the schema. Each maps to a behaviour in workload.py.
CONTROL_DEFAULTS: dict[str, Any] = {
    "oltp_workers": 4,        # parallel "normal" OLTP query threads
    "churn_workers": 0,       # parallel UPDATE-churn threads (-> dead tuples)
    "scan_storm": False,      # run big sequential scans (-> I/O saturation)
    "idle_connections": 0,    # extra idle connections to hold open (-> flood)
    "slow_query_workers": 0,  # threads running unindexed filters on lab_orders
    "scenario": "calm",       # free-text label shown on the dashboard
}


def bootstrap() -> None:
    """Create every table the lab needs and seed the big table. Idempotent.

    Safe to run repeatedly: it uses IF NOT EXISTS and only seeds lab_bigtable
    when it is empty.
    """
    with connect() as conn, conn.cursor() as cur:
        # pg_stat_statements is preloaded by docker-compose; CREATE EXTENSION
        # registers it in THIS database. Wrapped in IF NOT EXISTS for re-runs.
        cur.execute("CREATE EXTENSION IF NOT EXISTS pg_stat_statements;")
        # pgstattuple gives us REAL table/index bloat measurements (dead-tuple
        # and free-space percentages) for the Bloat panel.
        cur.execute("CREATE EXTENSION IF NOT EXISTS pgstattuple;")
        # HypoPG: hypothetical indexes for ranking missing-index candidates
        # without building them. Provided by the custom Docker image.
        cur.execute("CREATE EXTENSION IF NOT EXISTS hypopg;")

        # ---- knobs ------------------------------------------------------
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS lab_control (
                id                 int PRIMARY KEY DEFAULT 1,
                oltp_workers       int  NOT NULL DEFAULT 4,
                churn_workers      int  NOT NULL DEFAULT 0,
                scan_storm         bool NOT NULL DEFAULT false,
                idle_connections   int  NOT NULL DEFAULT 0,
                slow_query_workers int  NOT NULL DEFAULT 0,
                scenario           text NOT NULL DEFAULT 'calm',
                updated_at         timestamptz NOT NULL DEFAULT now(),
                CONSTRAINT only_one_row CHECK (id = 1)
            );
            """
        )
        # Upgrade path: add the knob column to a lab_control created by an
        # earlier version (CREATE TABLE IF NOT EXISTS won't add new columns).
        cur.execute(
            "ALTER TABLE lab_control "
            "ADD COLUMN IF NOT EXISTS slow_query_workers int NOT NULL DEFAULT 0;"
        )
        # Ensure the single control row exists (ON CONFLICT = leave it alone).
        cur.execute(
            "INSERT INTO lab_control (id) VALUES (1) ON CONFLICT (id) DO NOTHING;"
        )

        # ---- collected metrics -----------------------------------------
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS lab_metrics (
                id                 bigserial PRIMARY KEY,
                ts                 timestamptz NOT NULL DEFAULT now(),
                io_read_latency_ms double precision,
                tps                double precision,
                cache_hit_ratio    double precision,
                active_connections int,
                total_connections  int,
                dead_tuples        bigint,
                live_tuples        bigint,
                dead_tuple_ratio   double precision,
                blks_read_rate     double precision
            );
            """
        )
        # Index so the dashboard's "most recent N rows" query stays fast.
        cur.execute(
            "CREATE INDEX IF NOT EXISTS lab_metrics_ts_idx ON lab_metrics (ts);"
        )

        # ---- workload working set --------------------------------------
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS lab_events (
                id         bigserial PRIMARY KEY,
                user_id    int NOT NULL,
                payload    text NOT NULL,
                updated_at timestamptz NOT NULL DEFAULT now()
            );
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS lab_events_user_idx ON lab_events (user_id);"
        )
        # --- DECOY "index overkill" indexes --------------------------------
        # The OLTP workload only ever filters by user_id, so the index above is
        # the only USEFUL one. These three are never used by any query, yet they
        # must be maintained on every churn UPDATE (which rewrites payload /
        # updated_at) — pure write tax. They are exactly the "Index Overkill"
        # the index advisor should learn to flag for removal.
        cur.execute(
            "CREATE INDEX IF NOT EXISTS lab_events_payload_idx "
            "ON lab_events (payload);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS lab_events_updated_idx "
            "ON lab_events (updated_at);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS lab_events_user_payload_idx "
            "ON lab_events (user_id, payload);"
        )
        # Disable autovacuum on this table so UPDATE churn accumulates dead
        # tuples instead of being silently cleaned up — that's how we make
        # "vacuum lag" reproducible and visible on demand.
        cur.execute(
            "ALTER TABLE lab_events SET (autovacuum_enabled = false);"
        )
        # Seed a little starting data so point reads/updates have targets.
        cur.execute("SELECT count(*) FROM lab_events;")
        if cur.fetchone()[0] == 0:
            cur.execute(
                """
                INSERT INTO lab_events (user_id, payload)
                SELECT (g % 1000), md5(g::text)
                FROM generate_series(1, 50000) AS g;
                """
            )

        # ---- big table for seq-scan storms -----------------------------
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS lab_bigtable (
                id      bigserial PRIMARY KEY,
                bucket  int NOT NULL,
                blob    text NOT NULL
            );
            """
        )
        # Seed it once, in bulk, if empty. No index on `blob`, so the storm's
        # LIKE filter is forced into a full sequential scan -> lots of block
        # reads -> the I/O-latency and blks_read signals climb.
        cur.execute("SELECT count(*) FROM lab_bigtable;")
        if cur.fetchone()[0] == 0:
            cur.execute(
                # NOTE: this query passes a parameter (%s), so the literal
                # modulo operator must be doubled to %% — otherwise psycopg
                # reads "% 100" as a malformed placeholder.
                """
                INSERT INTO lab_bigtable (bucket, blob)
                SELECT (g %% 100), md5(g::text) || md5((g + 1)::text)
                FROM generate_series(1, %s) AS g;
                """,
                (CONFIG.bigtable_rows,),
            )

        # ---- lab_orders: a deliberately BAD-DESIGN table ----------------
        # Realistic-looking orders table with NO secondary indexes. The slow-
        # query workers filter it by `status` and `customer_id` — columns that
        # are not indexed — forcing full sequential scans that read every page.
        # This is what the "missing index" advisor detects and fixes.
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS lab_orders (
                id          bigserial PRIMARY KEY,
                customer_id int           NOT NULL,
                status      text          NOT NULL,
                amount      numeric(10,2) NOT NULL,
                created_at  timestamptz   NOT NULL
            );
            """
        )
        cur.execute("SELECT count(*) FROM lab_orders;")
        if cur.fetchone()[0] == 0:
            # Skewed status (most orders 'paid') and 50k distinct customers, over
            # the last ~30 days. No index beyond the PK — by design.
            cur.execute(
                """
                INSERT INTO lab_orders (customer_id, status, amount, created_at)
                SELECT
                    (random() * 50000)::int,
                    (ARRAY['paid','paid','paid','pending','shipped','cancelled'])
                        [1 + floor(random() * 6)::int],
                    round((random() * 500)::numeric, 2),
                    now() - (random() * 30) * interval '1 day'
                FROM generate_series(1, %s) AS g;
                """,
                (CONFIG.orders_rows,),
            )

        # ---- lab_sensors: a time-series table that wants a COMPOSITE index --
        # Classic IoT/metrics shape. The hot query asks for ONE device's recent
        # readings, newest first:
        #     WHERE device_id = $1 AND reading_ts >= $2 ORDER BY reading_ts DESC
        # The right fix is a TWO-column index (device_id, reading_ts): it filters
        # the device, range-scans the time window, AND returns rows already
        # sorted — so no separate sort step. A single-column index on either
        # column only does part of the job. No secondary index by design.
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS lab_sensors (
                id         bigserial PRIMARY KEY,
                device_id  int              NOT NULL,
                reading_ts timestamptz      NOT NULL,
                value      double precision NOT NULL
            );
            """
        )
        cur.execute("SELECT count(*) FROM lab_sensors;")
        if cur.fetchone()[0] == 0:
            # ~100 devices over ~30 days, so each device has thousands of
            # readings. With that many rows per device, the composite
            # (device_id, reading_ts) index clearly beats a single-column one:
            # it returns the device's rows already ordered by time, so the
            # planner stops at LIMIT with no sort, instead of reading them all
            # and sorting.
            cur.execute(
                """
                INSERT INTO lab_sensors (device_id, reading_ts, value)
                SELECT
                    (random() * 100)::int,
                    now() - (random() * 30) * interval '1 day',
                    random() * 100
                FROM generate_series(1, %s) AS g;
                """,
                (CONFIG.sensors_rows,),
            )

        # ---- lab_query_stats: PERSISTED history of pg_stat_statements ----
        # The collector appends snapshots of the top queries here over time, so
        # the per-query history survives (for the missing-index advisor, for
        # "go back in time" analysis, and as training data for other models).
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS lab_query_stats (
                id                 bigserial PRIMARY KEY,
                ts                 timestamptz NOT NULL DEFAULT now(),
                queryid            bigint,
                query              text,
                calls              bigint,
                total_exec_time_ms double precision,
                mean_exec_time_ms  double precision,
                rows               bigint
            );
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS lab_query_stats_ts_idx "
            "ON lab_query_stats (ts);"
        )

        # Make sure the planner has fresh statistics on the seeded tables right
        # away. Without this the cost estimates (and HypoPG rankings) would be
        # based on default guesses until autovacuum's analyze eventually runs.
        cur.execute("ANALYZE lab_events, lab_bigtable, lab_orders, lab_sensors;")


def get_control(conn: psycopg.Connection) -> dict[str, Any]:
    """Return the current knob settings as a dict."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT oltp_workers, churn_workers, scan_storm,
                   idle_connections, slow_query_workers, scenario
            FROM lab_control WHERE id = 1;
            """
        )
        row = cur.fetchone()
    # Map the row tuple onto named keys. `if row is None` guards a not-yet-
    # bootstrapped database with the defaults.
    if row is None:
        return dict(CONTROL_DEFAULTS)
    keys = ["oltp_workers", "churn_workers", "scan_storm",
            "idle_connections", "slow_query_workers", "scenario"]
    return dict(zip(keys, row))


def set_control(conn: psycopg.Connection, **knobs: Any) -> None:
    """Update one or more knobs. Unknown keys are rejected with a clear error.

    Example::

        set_control(conn, churn_workers=8, scenario="vacuum lag")
    """
    # Validate first so a typo doesn't silently no-op.
    for key in knobs:
        if key not in CONTROL_DEFAULTS:
            raise KeyError(
                f"Unknown knob '{key}'. Valid knobs: {sorted(CONTROL_DEFAULTS)}"
            )

    # Build a parameterised SET clause from whatever knobs were passed.
    columns = ", ".join(f"{key} = %s" for key in knobs)
    values = list(knobs.values())
    with conn.cursor() as cur:
        cur.execute(
            f"UPDATE lab_control SET {columns}, updated_at = now() WHERE id = 1;",
            values,
        )


def reset_control(conn: psycopg.Connection) -> None:
    """Return every knob to its calm default (the dashboard's 'Reset' button)."""
    set_control(conn, **CONTROL_DEFAULTS)
