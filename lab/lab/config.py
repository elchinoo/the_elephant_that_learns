"""
config
======

Central configuration for the lab. Every value can be overridden with an
environment variable, so the same code runs against the Docker PostgreSQL
(the default) or any other instance without edits.

Import ``CONFIG`` anywhere you need a setting::

    from lab.config import CONFIG
    conn = psycopg.connect(CONFIG.dsn)
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    """Read an environment variable, falling back to a default."""
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to a default."""
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    """Read a float environment variable, falling back to a default."""
    return float(os.environ.get(name, str(default)))


@dataclass(frozen=True)
class Config:
    """Immutable bundle of every lab setting (resolved from env at import)."""

    # --- Connection --------------------------------------------------------
    # Matches docker-compose.yml. Override LAB_DSN to point elsewhere.
    dsn: str = _env(
        "LAB_DSN",
        "host=localhost port=5444 dbname=lab user=lab password=lab",
    )

    # --- Collector ---------------------------------------------------------
    # How often the collector samples pg_stat_* (seconds). Smaller = snappier
    # demo but more noise; 2s is a good live-talk balance.
    collect_interval_s: float = _env_float("LAB_COLLECT_INTERVAL", 2.0)

    # --- Workload ----------------------------------------------------------
    # Connection ceiling (keep in sync with docker-compose max_connections).
    # The forecaster uses this as the saturation threshold for connections.
    max_connections: int = _env_int("LAB_MAX_CONNECTIONS", 80)
    # Rows seeded into the big table the seq-scan storm scans.
    bigtable_rows: int = _env_int("LAB_BIGTABLE_ROWS", 200_000)
    # Rows seeded into the bad-design lab_orders table (filtered on unindexed
    # columns by the slow-query workers -> the missing-index demo).
    orders_rows: int = _env_int("LAB_ORDERS_ROWS", 300_000)
    # Rows seeded into the lab_sensors time-series table (the composite-index
    # demo: WHERE device_id = $1 AND reading_ts >= $2 ORDER BY reading_ts).
    sensors_rows: int = _env_int("LAB_SENSORS_ROWS", 400_000)
    # Seconds for a knob to ramp from zero to its full range. The workload
    # GLIDES the live load toward the knob target over this long instead of
    # jumping — so you watch the metric rise and can compare it to the forecast.
    # (A full swing takes ~this long; smaller targets ramp proportionally
    # faster.) Ramp-DOWN is 4x quicker so resets between demo acts are snappy.
    ramp_seconds: float = _env_float("LAB_RAMP_SECONDS", 120.0)

    # --- Anomaly detection -------------------------------------------------
    # How many of the most recent samples to consider at once.
    anomaly_window: int = _env_int("LAB_ANOMALY_WINDOW", 240)
    # Expected fraction of anomalies (Isolation Forest contamination).
    anomaly_contamination: float = _env_float("LAB_ANOMALY_CONTAM", 0.05)

    # --- Forecasting -------------------------------------------------------
    # How many recent samples to fit the trend on, and how far ahead to project.
    # The window is kept short so the forecast tracks the CURRENT (paced) ramp
    # rather than being diluted by older, flat history — important now that the
    # load rises over ~2 minutes instead of jumping.
    forecast_window: int = _env_int("LAB_FORECAST_WINDOW", 30)
    forecast_horizon: int = _env_int("LAB_FORECAST_HORIZON", 60)


# A single shared instance the rest of the code imports.
CONFIG = Config()
