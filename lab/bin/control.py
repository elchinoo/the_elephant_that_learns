"""
control — drive the lab's knobs from the command line.

This is the CLI twin of the dashboard's buttons (both just UPDATE lab_control).
Handy for scripting the talk, or for driving the lab from a second terminal.

Usage:
    python bin/control.py status                 # show knobs + latest metric
    python bin/control.py calm                   # reset to the healthy baseline
    python bin/control.py load-peak              # ramp OLTP concurrency up
    python bin/control.py vacuum-lag             # churn -> dead tuples pile up
    python bin/control.py scan-storm             # full seq scans -> I/O burst
    python bin/control.py slow-queries           # unindexed filters -> missing-index demo
    python bin/control.py connection-flood [N]   # hold N extra idle connections
    python bin/control.py vacuum                 # the FIX: VACUUM lab_events
    python bin/control.py set churn_workers=12 scenario="my label"
"""

import sys

import _bootstrap_path  # noqa: F401

from lab import db


# Named scenarios -> the knob settings they apply. Mirrors the dashboard buttons.
SCENARIOS = {
    "calm": dict(db.CONTROL_DEFAULTS),
    "load-peak": {"oltp_workers": 16, "churn_workers": 0, "scan_storm": False,
                  "idle_connections": 0, "scenario": "load peak"},
    "vacuum-lag": {"oltp_workers": 4, "churn_workers": 10, "scan_storm": False,
                   "idle_connections": 0, "scenario": "vacuum lag"},
    "scan-storm": {"oltp_workers": 4, "churn_workers": 0, "scan_storm": True,
                   "idle_connections": 0, "scenario": "seq-scan storm"},
    "slow-queries": {"oltp_workers": 4, "slow_query_workers": 6,
                     "scenario": "missing index"},
}


def _print_status(conn) -> None:
    """Show the current knobs and the most recent collected metric row."""
    knobs = db.get_control(conn)
    print("knobs:", knobs)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT ts, round(io_read_latency_ms::numeric, 2), round(tps::numeric, 1), "
            "total_connections, round((dead_tuple_ratio * 100)::numeric, 1) "
            "FROM lab_metrics ORDER BY ts DESC LIMIT 1;"
        )
        row = cur.fetchone()
    if row is None:
        print("latest metric: (none yet — is the collector running?)")
    else:
        print(f"latest @ {row[0]}: io_lat={row[1]}ms tps={row[2]} "
              f"conns={row[3]} dead%={row[4]}")


def _run_vacuum(conn) -> None:
    """The human-in-the-loop FIX: VACUUM the churn table and report the effect."""
    with conn.cursor() as cur:
        cur.execute("SELECT n_dead_tup FROM pg_stat_user_tables WHERE relname='lab_events';")
        before = cur.fetchone()
        before = before[0] if before else 0
        print(f"vacuum: dead tuples before = {before}")
        # VACUUM cannot run inside a transaction block; autocommit (default) is on.
        cur.execute("VACUUM (ANALYZE) lab_events;")
        cur.execute("SELECT n_dead_tup FROM pg_stat_user_tables WHERE relname='lab_events';")
        after = cur.fetchone()
        after = after[0] if after else 0
    print(f"vacuum: dead tuples after  = {after}  (the detector should now adapt back to normal)")


def _parse_set(args: list[str]) -> dict:
    """Parse `key=value` pairs for the `set` subcommand, coercing types."""
    knobs: dict = {}
    for arg in args:
        if "=" not in arg:
            raise SystemExit(f"bad argument '{arg}', expected key=value")
        key, value = arg.split("=", 1)
        # Coerce to bool/int where it makes sense; leave strings as-is.
        if value.lower() in ("true", "false"):
            knobs[key] = value.lower() == "true"
        elif value.isdigit():
            knobs[key] = int(value)
        else:
            knobs[key] = value
    return knobs


def main(argv: list[str]) -> None:
    if not argv:
        print(__doc__)
        return

    command = argv[0]
    with db.connect() as conn:
        if command == "status":
            _print_status(conn)
        elif command == "vacuum":
            _run_vacuum(conn)
        elif command in SCENARIOS:
            db.set_control(conn, **SCENARIOS[command])
            print(f"applied scenario '{command}': {SCENARIOS[command]}")
        elif command == "connection-flood":
            # Optional count argument; default to a dramatic-but-safe value.
            n = int(argv[1]) if len(argv) > 1 else 45
            db.set_control(conn, idle_connections=n, scenario="connection flood")
            print(f"connection-flood: holding {n} extra idle connections")
        elif command == "set":
            knobs = _parse_set(argv[1:])
            db.set_control(conn, **knobs)
            print(f"set: {knobs}")
        else:
            print(f"unknown command '{command}'.\n")
            print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
