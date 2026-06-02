"""
workload
========

The continuous load generator. It runs forever, re-reading the ``lab_control``
knobs once a second and shaping the live workload to match. This is what makes
the lab "real": there is an actual database doing actual work, and the problems
you induce are real PostgreSQL problems, not replayed recordings.

The knobs (columns of ``lab_control``) map to behaviours like this:

    oltp_workers      N threads doing fast indexed point-reads + light inserts.
                      This is the healthy baseline the ML learns as "normal".
    churn_workers     N threads hammering UPDATEs on lab_events. Because
                      autovacuum is disabled on that table, dead tuples pile up
                      -> reproduces VACUUM LAG / bloat (a gradual creep).
    scan_storm        When on, a few threads run full sequential scans over the
                      big table -> a burst of block reads -> I/O saturation
                      (a sharp spike).
    idle_connections  Extra connections held open, pushing total connections
                      toward max_connections -> CONNECTION SATURATION (a ramp
                      the forecaster can extrapolate to predict the breach).

Each worker owns one real connection, so the number of busy workers + idle
connections is also what drives the connection-count metric — the knobs are
honest about their cost.
"""

from __future__ import annotations

import random
import signal
import threading
import time

import psycopg

from lab import db
from lab.config import CONFIG


# How many threads the scan-storm uses when enabled, and a safety margin of
# connections we never consume (so the collector/dashboard can always connect).
SCAN_THREADS = 4
CONNECTION_SAFETY_MARGIN = 12


# ---------------------------------------------------------------------------
# The unit-of-work functions. Each does ONE small piece of work on a connection.
# Kept tiny and independent so a worker just calls them in a loop.
# ---------------------------------------------------------------------------
def _do_oltp(conn: psycopg.Connection) -> None:
    """One healthy OLTP action: an indexed point-read, occasionally an insert."""
    with conn.cursor() as cur:
        user_id = random.randint(0, 999)
        # Indexed lookup (uses lab_events_user_idx) — fast, cache-friendly.
        cur.execute(
            "SELECT id, payload FROM lab_events WHERE user_id = %s LIMIT 5;",
            (user_id,),
        )
        cur.fetchall()
        # 10% of the time, add a row so the table slowly grows like a real app.
        if random.random() < 0.10:
            cur.execute(
                "INSERT INTO lab_events (user_id, payload) "
                "VALUES (%s, md5(random()::text));",
                (user_id,),
            )


def _do_churn(conn: psycopg.Connection) -> None:
    """One churn action: UPDATE several rows -> dead tuples (vacuum lag)."""
    with conn.cursor() as cur:
        user_id = random.randint(0, 999)
        # user_id is non-unique (~5 rows each), so one UPDATE dirties several
        # rows. With autovacuum off on lab_events, the dead tuples accumulate.
        cur.execute(
            "UPDATE lab_events SET payload = md5(random()::text), "
            "updated_at = now() WHERE user_id = %s;",
            (user_id,),
        )


def _do_scan(conn: psycopg.Connection) -> None:
    """One I/O-heavy action: a full sequential scan over the big table."""
    with conn.cursor() as cur:
        # `blob` is unindexed, so this LIKE forces a seq scan of every row ->
        # many block reads -> blk_read_time and blks_read climb.
        needle = "%" + format(random.randint(0, 0xFFFF), "04x") + "%"
        cur.execute("SELECT count(*) FROM lab_bigtable WHERE blob LIKE %s;", (needle,))
        cur.fetchone()


# The "missing index" queries: they filter lab_orders on columns that have no
# index, so the planner must sequentially scan the whole table every time. These
# are the expensive queries the missing-index advisor detects and fixes.
_STATUSES = ["pending", "paid", "shipped", "cancelled"]


def _do_slow_query(conn: psycopg.Connection) -> None:
    """One unindexed access on lab_orders -> a full sequential scan.

    Several flavours, each filtering a column with NO index (status,
    customer_id, created_at) so the planner scans every page. We also do a few
    INSERTs so lab_orders has a real write rate — that gives the net-benefit
    score a genuine write-cost to weigh against the read gain. After the
    advisor's index is created the matching reads become cheap index scans.
    """
    with conn.cursor() as cur:
        roll = random.random()
        if roll < 0.10:
            # ~10% writes: new orders -> the index "write tax" the net-benefit
            # score must account for.
            cur.execute(
                "INSERT INTO lab_orders (customer_id, status, amount, created_at) "
                "VALUES (%s, %s, %s, now());",
                (random.randint(0, 50000), random.choice(_STATUSES),
                 round(random.random() * 500, 2)),
            )
            return
        elif roll < 0.45:
            # Count orders in a status (equality, moderate selectivity).
            cur.execute(
                "SELECT count(*) FROM lab_orders WHERE status = %s;",
                (random.choice(_STATUSES),),
            )
        elif roll < 0.80:
            # A customer's recent orders (very selective equality + a sort).
            cur.execute(
                "SELECT id, amount FROM lab_orders WHERE customer_id = %s "
                "ORDER BY created_at DESC LIMIT 20;",
                (random.randint(0, 50000),),
            )
        elif roll < 0.90:
            # Recent orders: a selective range scan on the unindexed timestamp.
            # We pass the window as a %s::interval parameter (rather than the
            # `interval 'literal'` form) so pg_stat_statements normalises it to
            # `$1::interval` — which EXPLAIN (GENERIC_PLAN) can still plan.
            cur.execute(
                "SELECT count(*) FROM lab_orders "
                "WHERE created_at >= now() - %s::interval;",
                ("1 day",),
            )
            cur.fetchall()
        else:
            # One device's recent readings, newest first — the COMPOSITE-index
            # case: equality on device_id, a range on reading_ts, AND an order
            # by reading_ts. A two-column (device_id, reading_ts) index serves
            # all three at once.
            cur.execute(
                "SELECT value FROM lab_sensors "
                "WHERE device_id = %s AND reading_ts >= now() - %s::interval "
                "ORDER BY reading_ts DESC LIMIT 50;",
                (random.randint(0, 100), "7 days"),
            )
            cur.fetchall()


class _Worker(threading.Thread):
    """A daemon thread that owns one connection and repeats one role's work.

    Roles: ``"oltp"``, ``"churn"``, ``"scan"``. ``pace`` is a small sleep after
    each unit of work to throttle a single worker to a sane rate (so 4 workers
    means ~4x load, predictably).
    """

    def __init__(self, role: str, pace: float) -> None:
        super().__init__(daemon=True)  # daemon so the process can exit cleanly
        self.role = role
        self.pace = pace
        self._stop = threading.Event()
        self._conn: psycopg.Connection | None = None

    def stop(self) -> None:
        """Signal the worker to finish its current loop and exit."""
        self._stop.set()

    def _ensure_conn(self) -> psycopg.Connection:
        """Lazily (re)open this worker's connection."""
        if self._conn is None or self._conn.closed:
            self._conn = db.connect()
        return self._conn

    def _close(self) -> None:
        """Close the worker's connection, ignoring errors."""
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        self._conn = None

    def run(self) -> None:
        """Loop: do one unit of work until told to stop."""
        # Map role -> the function that performs its unit of work.
        actions = {
            "oltp": _do_oltp, "churn": _do_churn,
            "scan": _do_scan, "slowq": _do_slow_query,
        }
        action = actions[self.role]

        while not self._stop.is_set():
            try:
                action(self._ensure_conn())
            except Exception:
                # The connection may have died (e.g. server hit max_connections
                # during a flood). Drop it, pause, and the next loop reconnects.
                self._close()
                time.sleep(0.5)
            # Pace this worker. `if` avoids a needless 0-second sleep call.
            if self.pace:
                time.sleep(self.pace)

        self._close()


class WorkloadManager:
    """Starts/stops workers and idle connections to match the live knobs."""

    def __init__(self) -> None:
        # One list of running workers per role, plus the held-open idle conns.
        self.oltp: list[_Worker] = []
        self.churn: list[_Worker] = []
        self.scan: list[_Worker] = []
        self.slowq: list[_Worker] = []
        self.idle: list[psycopg.Connection] = []

    def _scale(self, pool: list[_Worker], target: int, role: str, pace: float) -> None:
        """Grow or shrink a worker pool to exactly ``target`` threads."""
        target = max(0, target)
        # Start new workers until we reach the target.
        while len(pool) < target:
            worker = _Worker(role, pace)
            worker.start()
            pool.append(worker)
        # Stop surplus workers (pop from the end, signal them to exit).
        while len(pool) > target:
            pool.pop().stop()

    def _scale_idle(self, target: int) -> None:
        """Hold ``target`` extra idle connections open, within a safety cap.

        We never consume so many connections that the collector/dashboard can't
        connect — the forecaster's job is to PREDICT the breach, not to actually
        take the database down.
        """
        busy = len(self.oltp) + len(self.churn) + len(self.scan)
        cap = CONFIG.max_connections - busy - CONNECTION_SAFETY_MARGIN
        target = max(0, min(target, cap))

        while len(self.idle) < target:
            try:
                self.idle.append(db.connect())
            except Exception:
                # Out of connections already — stop trying to open more.
                break
        while len(self.idle) > target:
            conn = self.idle.pop()
            try:
                conn.close()
            except Exception:
                pass

    def run(self) -> None:
        """Main loop: GLIDE the live load toward the knob targets, forever.

        Instead of jumping to the target instantly, we keep a floating
        "effective" value per knob and move it toward the target a little each
        loop — a paced ramp. A full-range swing takes ~ramp_seconds (so a
        smaller target ramps proportionally faster); ramping DOWN is 4x quicker
        so resets between demo acts don't drag. This makes the load rise
        visibly over a couple of minutes — perfect for watching the forecaster
        track it.
        """
        print("workload: starting. Gliding load toward lab_control targets.")
        print(f"workload: ramp ~{CONFIG.ramp_seconds:.0f}s full-range. Ctrl-C to stop.")

        # Treat SIGTERM (what `kill`, `make`, Docker, and most stop signals send)
        # like Ctrl-C, so the `except KeyboardInterrupt` below still runs and we
        # CLOSE every idle connection on the way out. Without this, a SIGTERM'd
        # workload leaks its held connections until the server reaps them — which
        # is how you end up with "too many clients" on the next start.
        def _on_sigterm(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, _on_sigterm)

        # Per-knob full-scale range (matches the dashboard slider maxima). The
        # ramp rate is range / ramp_seconds, so each knob crosses its whole
        # range in ~ramp_seconds regardless of magnitude.
        ranges = {"oltp": 24.0, "churn": 20.0, "idle": 50.0,
                  "scan": float(SCAN_THREADS), "slowq": 8.0}
        rate_up = {k: v / CONFIG.ramp_seconds for k, v in ranges.items()}
        # Ramp down 4x faster than up.
        rate_down = {k: 4.0 * r for k, r in rate_up.items()}

        # The floating "effective" load per knob. Seeded on the first loop to
        # the current target so the baseline isn't ramped in from zero.
        effective = {"oltp": 0.0, "churn": 0.0, "idle": 0.0,
                     "scan": 0.0, "slowq": 0.0}
        first = True
        prev_t = time.monotonic()

        with db.connect() as ctl:
            try:
                while True:
                    now = time.monotonic()
                    dt = now - prev_t
                    prev_t = now

                    knobs = db.get_control(ctl)
                    targets = {
                        "oltp": float(knobs["oltp_workers"]),
                        "churn": float(knobs["churn_workers"]),
                        "idle": float(knobs["idle_connections"]),
                        "scan": float(SCAN_THREADS if knobs["scan_storm"] else 0),
                        "slowq": float(knobs["slow_query_workers"]),
                    }

                    # Move each effective value toward its target by the paced
                    # step (or snap to it on the very first loop).
                    for knob, target in targets.items():
                        effective[knob] = self._glide(
                            effective[knob], target, dt,
                            rate_up[knob], rate_down[knob], snap=first,
                        )
                    first = False

                    # Apply the (rounded) effective load to the worker pools.
                    self._scale(self.oltp, round(effective["oltp"]), "oltp", 0.01)
                    self._scale(self.churn, round(effective["churn"]), "churn", 0.005)
                    self._scale(self.scan, round(effective["scan"]), "scan", 0.0)
                    self._scale(self.slowq, round(effective["slowq"]), "slowq", 0.02)
                    self._scale_idle(round(effective["idle"]))

                    # Terminal heartbeat: show the ramp progressing (effective →
                    # target) so you can see it climbing live.
                    print(
                        f"workload: oltp={effective['oltp']:.1f}/{targets['oltp']:.0f} "
                        f"churn={effective['churn']:.1f}/{targets['churn']:.0f} "
                        f"idle={effective['idle']:.1f}/{targets['idle']:.0f} "
                        f"scan={effective['scan']:.1f}/{targets['scan']:.0f} "
                        f"slowq={effective['slowq']:.1f}/{targets['slowq']:.0f}  "
                        f"[{knobs['scenario']}]"
                    )
                    time.sleep(1.0)
            except KeyboardInterrupt:
                print("\nworkload: stopping, closing workers and connections ...")
                self._shutdown()

    @staticmethod
    def _glide(current: float, target: float, dt: float,
               rate_up: float, rate_down: float, snap: bool) -> float:
        """Move ``current`` toward ``target`` by one paced — but jittery — step.

        On the way UP we multiply the step by a random factor (mean ~1), so the
        load still reaches the peak in ~ramp_seconds but climbs IRREGULARLY: some
        ticks barely move, some jump, occasional brief plateaus. It's always
        non-decreasing (a real "things are getting busier" build-up), just not a
        clean straight line — which makes the forecast comparison more honest.
        Ramp-DOWN (reset) stays smooth and quick.
        """
        if snap:
            return target
        if target > current:
            # Random factor in [0, ~1.9], averaging ~0.95 → roughly the same
            # total ramp time, but a jagged, never-decreasing climb.
            jitter = random.random() * 1.9
            return min(target, current + rate_up * dt * jitter)
        if target < current:
            # Ramp down (faster): step down smoothly, never undershoot.
            return max(target, current - rate_down * dt)
        return current

    def _shutdown(self) -> None:
        """Stop every worker and close every idle connection."""
        for pool in (self.oltp, self.churn, self.scan, self.slowq):
            for worker in pool:
                worker.stop()
        for conn in self.idle:
            try:
                conn.close()
            except Exception:
                pass


def run() -> None:
    """Entry point used by bin/run_workload.py."""
    WorkloadManager().run()
