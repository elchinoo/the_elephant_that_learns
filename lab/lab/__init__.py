"""
elephant-lab
============

A LIVE, hands-on lab for the talk "The Elephant That Learns: How to use Machine
Learning to Optimize PostgreSQL".

Unlike the static demos in ../src and ../src_full, this lab runs against a REAL
PostgreSQL under a REAL, continuous workload. You turn knobs to induce problems
(connection saturation, vacuum lag, seq-scan storms) and watch an ML pipeline
detect and forecast them *as they happen*.

Everything is decoupled through PostgreSQL itself (eat your own dog food):

    ┌─────────────┐     writes      ┌──────────────┐
    │  workload   │ ───────────────▶│  lab_events  │  (the working set)
    │  generator  │                 │  lab_bigtbl  │
    └─────────────┘                 └──────────────┘
          ▲  reads knobs                   │ pg_stat_* views
          │                                ▼
    ┌─────────────┐                 ┌──────────────┐
    │ lab_control │◀── dashboard    │  collector   │
    │  (knobs)    │    UPDATEs       │  (sampler)   │
    └─────────────┘                 └──────┬───────┘
                                           │ appends derived metrics
                                           ▼
                                    ┌──────────────┐    reads
                                    │ lab_metrics  │◀──────────── dashboard
                                    │ (time series)│              (ML + plots)
                                    └──────────────┘

The two ML techniques in scope (per your request — unsupervised + time-series):

    anomaly.py   Isolation Forest (unsupervised). Learns the shape of "normal"
                 from a rolling window and flags states that don't fit. Re-fits
                 as the baseline shifts, so it *adapts*.

    forecast.py  Holt's linear trend (classic time-series). Projects a metric
                 forward with a confidence band and estimates the time until it
                 breaches a saturation threshold — i.e. predicts the incident
                 BEFORE it happens.
"""

__version__ = "1.0.0"
