# 🐘 The Elephant That Learns — Live Observability Lab

A hands-on lab for the talk **"The Elephant That Learns: How to use Machine
Learning to Optimize PostgreSQL."**

This lab runs against a **real PostgreSQL under a synthetic but real, continuous workload**.

You turn knobs to induce real problems — connection saturation, vacuum lag,
sequential-scan storms — and watch an ML pipeline **detect and forecast them as
they happen**, live, in a browser dashboard.

What's inside (each is a hands-on exercise in [RUNBOOK.md](RUNBOOK.md)):

- **Anomaly detection — Isolation Forest (unsupervised).** Learns the shape of
  "normal" from a rolling window of *all metrics at once* and flags states that
  don't fit. It **attributes** each alert — telling you *which dimensions* drove
  it, in standard deviations from normal — and **re-fits every refresh**, so it
  **adapts** after you fix the problem. You can **❄️ Freeze** the learned
  baseline (stop re-learning) and **🔄 Resume** it, to contrast a pinned
  "known-good normal" against the adaptive default.
- **Forecasting — Holt's linear trend (time-series).** Projects a metric forward
  with a confidence band and predicts **when** it will breach a saturation line
  — warning you *before* the incident.
- **Bloat — `pgstattuple`.** Real, physical dead-tuple / free-space measurement
  (not inference). Climbs under churn, drops after VACUUM.
- **Index Overkill — Utility-vs-Cost.** Flags indexes that are scanned rarely
  but written constantly (pure write tax) and proposes `DROP` SQL for review.
- **Missing indexes — HypoPG + three ML rankings.** Finds the sequential-scan
  queries that need an index, *verifies* each candidate with **hypothetical
  indexes** (no build, no lock), then ranks them three ways — **net-benefit**,
  **workload-cluster benefit** (KMeans), and **forecast priority** — and shows
  the **measured before/after** once you create one.

It's a small **pipeline**, not one model: a load generator, a metrics collector,
a feature deriver, the models, and the SQL diagnostics — all decoupled through
PostgreSQL itself. Everything it collects is **persisted back into Postgres**,
so you can analyse the past and reuse it as training data (see below).

### Understanding the dashboard (multidimensional, by design)
The state of a database is multidimensional, so a single line chart can't tell
you *what's wrong*. The dashboard is organised into five tabs:

| Tab | What it shows |
|-----|---------------|
| **Overview** | status banner naming the culprit dimensions + live gauges + a **"why flagged?"** bar chart (each dimension's σ-deviation from normal) |
| **Anomaly (multi-dimensional)** | an **anomaly fingerprint heatmap** (dimensions × time, red=above/blue=below normal) and **small multiples** (every dimension side by side) so you can *correlate* which metrics move together |
| **Statistics** | per-metric **control chart** (values as points against mean ± 1/2/3σ), **distribution** histogram (mean/median/±σ + latest value), **Mahalanobis distance** (one multivariate "how abnormal" number), and a **summary table** with uncommon-but-useful stats (MAD, CV, skew, p95/p99, latest z) |
| **Forecast** | the Holt's-linear saturation forecast (+95% band, predicted breach time in the title) overlaid with a naive **linear trend over the last 5 min**, so you can compare the adaptive method against a plain straight-line fit |
| **Indexes & Bloat** | **missing-index** advisor (HypoPG-ranked, cost saving + Create button), **Index-Overkill** scatter + `DROP` suggestions, and real table **bloat** |

### On normalization — comparing across dimensions
The metrics live on wildly different scales (ms, counts, ratios, thousands of
blocks). We only ever *fuse* them in the **anomaly detector**, and there every
feature is standardised to a **z-score** (`StandardScaler`, fit on learned
normal; clipped ±10σ) — so all dimensions become one common unit, *σ from
normal*. That's what the attribution bars and heatmap show. **Mahalanobis
distance** normalizes by the full covariance (scale- *and* correlation-aware).
Everywhere else we avoid raw cross-dimension comparison: forecasts and control
charts are one metric in native units; the summary table compares only via
**scale-free** quantities (CV = σ/mean, z); index overkill is a log-log scatter;
and the **HypoPG ranking** normalizes every candidate to the no-index baseline
(= 100%). No panel compares a millisecond directly against a count.

### Everything is persisted in PostgreSQL (history + time-travel + training data)
All collected data is written back to tables, so you can query the past, "go
back in time", and reuse it to train other models — nothing lives only in memory:

| Table | What it holds | Use |
|-------|---------------|-----|
| `lab_metrics` | append-only time-series of every derived metric (the collector writes one row per interval) | the model's feature history; SLO trend analysis; **training data** |
| `lab_query_stats` | periodic snapshots of the top `pg_stat_statements` queries | per-query history for the missing-index advisor; "which query got slow, when" |
| `lab_control` | current knobs | reproduce a scenario |

Examples — query the history with plain SQL:
```sql
-- how did I/O latency and connections look over the last 30 minutes?
SELECT ts, io_read_latency_ms, total_connections, dead_tuple_ratio
FROM lab_metrics WHERE ts > now() - interval '30 min' ORDER BY ts;

-- which query's mean time grew the most across the run?
SELECT query, min(mean_exec_time_ms), max(mean_exec_time_ms)
FROM lab_query_stats GROUP BY query ORDER BY 3 DESC LIMIT 10;

-- export features for training another model
\copy (SELECT * FROM lab_metrics ORDER BY ts) TO 'metrics.csv' CSV HEADER
```
(The ML models here are unsupervised, so they retrain on this raw data every
refresh — but the same tables are exactly what you'd feed a supervised model.)

### Missing-index detection (Indexes & Bloat tab)
The advisor takes the costliest queries from `pg_stat_statements`, plans each
with **`EXPLAIN (GENERIC_PLAN)`** (PG16 — plans a parameterized query *without
running it*) to find full **sequential scans** on unindexed filter columns.

Each candidate is then tested with **HypoPG** — *hypothetical* indexes the
planner reasons about with **no build, no lock, no disk** — so we keep only
indexes the planner would actually use, **single OR composite (two-column)**.
The advisor proposes whichever HypoPG says is best: for `lab_sensors`'
`WHERE device_id = $1 AND reading_ts >= $2 ORDER BY reading_ts DESC` query it
suggests the **composite `(device_id, reading_ts)`** — it filters, range-scans
and returns rows pre-sorted, so the planner stops at the `LIMIT` with **no sort**
(a single-column index still has to sort). The HypoPG chart shows each design as
**"× faster"** plus the scan method it produces and whether a Sort survives — so
you see *why* the composite wins (e.g. ≈1000× and "Index, no Sort" vs the single
column's "Bitmap Heap, needs Sort").

**Three ML-flavoured ways to prioritise** the surviving suggestions (the per-index
*cost* is the planner's; the *ranking* is the ML layer):

- **#2 Net-benefit** — read time saved (HypoPG drop × frequency) **minus the
  index's write tax** (parent-table write rate). Stops you adding an index that
  helps reads but hammers a write-hot table; unifies the missing/​overkill ideas.
- **#1 Workload clustering** — KMeans over query features groups access patterns;
  rank by **cluster-wide** benefit ("index once, help many").
- **#3 Forecast priority** — fit a trend to each query's `total_exec_time` history
  in `lab_query_stats` and rank by **projected** future cost — fix what's *about
  to* hurt, not just what hurts now.

A **"Compare the three ranking methods"** view shows them side by side; they
often **disagree** (e.g. net-benefit says fix the `status` scan first for the
biggest immediate win, while forecast says `created_at` because it's growing
fastest) — which is the point of having all three.

**Showing the improvement:** clicking **Create index** measures the query with
`EXPLAIN ANALYZE` *just before and after* creating it, and keeps a persistent
**before/after** chart (e.g. `7.5 ms → 0.07 ms`, **108× faster**, `Seq Scan →
Index Only Scan`) — so the win stays visible even after the suggestion leaves the
list. Creation is human-in-the-loop. (LIKE `'%x%'` scans are deliberately *not*
suggested — a B-tree can't serve a leading wildcard.) If HypoPG is unavailable
the advisor falls back to building the index in a transaction and rolling back.

### How the anomaly score is computed
1. **Standardise** each metric against learned-normal → a **z-score** (σ from
   normal), clipped to ±10σ.
2. **Isolation Forest** builds 200 random-split trees. Anomalies are *few and
   different*, so a few random cuts isolate them (short tree path); normal points
   need many cuts. The score reflects the **average path length** to isolate a
   point — short path ⇒ high score.
3. scikit-learn's `score_samples` is *higher = more normal*; we **negate** it so
   **higher = more anomalous**, and flag points past the `contamination`-derived
   threshold.

Why it beats a fixed σ rule: a "mean ± 3σ" alert watches one metric and assumes a
bell curve; the forest learns the *joint* shape across all metrics, catching weird
*combinations* even when no single metric is past 3σ. The dashboard's **Statistics
→ Simple σ over the window** panel shows that naive σ view side by side with the ML
score, and the Anomaly tab has an "How is the anomaly score computed?" expander
with this same explanation.

### The rolling (learning) window
Each dashboard refresh re-pulls the most recent samples and re-fits the model, so
"normal" slides forward with time (this is what **❄️ Freeze** pins in place):

| | Samples | At the 2 s interval |
|---|---|---|
| **Rolling window** (`anomaly_window`) | **240** | ~**8 minutes** of recent history that `load_recent()` pulls |
| **Learned-from slice** (`train_fraction = 0.6`) | first **144** (`max(15, int(0.6 × 240))`) | ~**4.8 minutes** the scaler + Isolation Forest are fit on |
| **Judged tail** (the rest) | last **~96** | ~**3.2 minutes** scored against that learned normal (so we never train on the rows we're scoring) |

Tune it without code changes:

- `LAB_ANOMALY_WINDOW` (default `240`) — window length in samples.
- `LAB_COLLECT_INTERVAL` (default `2.0` s) — sets how much wall-clock those
  samples span.

(`train_fraction` is currently a function default in
[lab/anomaly.py](lab/anomaly.py), not an env var.)

### The load is *paced and jittery*, not instant
Knobs **ramp** the live load toward their target over ~2 minutes (configurable
via `LAB_RAMP_SECONDS`) instead of jumping. The climb is **irregular** — each
tick moves by a random amount but is always non-decreasing — so you get a
realistic, jagged build-up rather than a clean straight line (which would make
forecasting look too easy). Ramp-*down* on reset is smooth and 4× faster so acts
don't drag. This is what makes the "does it match the forecast?" moment real:
you watch the metric climb unevenly and the forecast's projected breach line
move with it.

---

## Architecture

Everything talks through Postgres (eat your own dog food):

```
 ┌────────────┐   reads knobs    ┌─────────────┐   writes    ┌──────────────┐
 │  workload  │◀─────────────────│ lab_control │   load on   │  lab_events  │
 │ generator  │                  │   (knobs)   │────────────▶│  lab_bigtable│
 └────────────┘                  └─────────────┘             └──────┬───────┘
        ▲ UPDATE knobs                 ▲ UPDATE                     │ pg_stat_*
        │                              │ (buttons)                  ▼
 ┌────────────┐                 ┌─────────────┐  appends   ┌──────────────┐
 │ Streamlit  │────────────────▶│  collector  │───────────▶│ lab_metrics  │
 │ dashboard  │◀────────────────│  (sampler)  │            │ (time series)│
 │ (ML + UI)  │   reads metrics └─────────────┘            └──────────────┘
 └────────────┘
```

Three long-running processes — **workload**, **collector**, **dashboard** — plus
PostgreSQL in Docker. You run each in its own terminal.

---

## Prerequisites

- **Docker** (Desktop or Engine) running. The first `make up` **builds** a small
  custom image (`postgres:16` + HypoPG) — about a minute, once.
- **Python 3.10–3.13** (PyTorch isn't used here; any modern 3.x works). The
  Makefile uses `python3.13`.

---

## Quick start

```bash
cd lab

# 1) Python environment
make venv                 # creates .venv and installs deps

# 2) PostgreSQL (Docker) + schema
make up                   # starts PG on localhost:5444, waits until healthy
make init                 # creates tables + seeds the big table (one time)

# 3) Start the three processes — EACH IN ITS OWN TERMINAL
make collector            # terminal A: samples pg_stat_* every 2s
make workload             # terminal B: the continuous, knob-driven load
make dashboard            # terminal C: opens the Streamlit dashboard

# when you're done:
make down                 # stops PG and deletes its data volume
```

Open the dashboard URL Streamlit prints (default http://localhost:8501).

> No browser / headless? `make snapshot` renders the current ML view to
> `output/*.png` using the exact same pipeline.

---

## The hands-on walkthrough

**[RUNBOOK.md](RUNBOOK.md)** is the step-by-step guide — each exercise written as
**DO** (the action) · **WAIT** (how long) · **WATCH** (what appears) · **NOTES**
(what's happening and why). Work through it after the warm-up below.

The exercises at a glance (drive them from the sidebar buttons, or a second
terminal with `bin/control.py`):

| Exercise | Trigger | What you observe |
|---|---|---|
| **1 — Vacuum lag** (anomaly) | `🧟 Vacuum lag` | banner flips to 🚨 and *names the dimensions* (dead-tuple ratio ↑, cache-hit ↓); heatmap + small-multiples show them move together |
| **2 — Index overkill + fix** | (churn on) → `🧹 Run VACUUM` | three never-used `lab_events` indexes sit in the red "overkill corner" with `DROP` suggestions; after VACUUM the detector **adapts** back to ✅ |
| **3 — Missing index** | `💸 Expensive queries` → `🔍 Analyze` | unindexed scans on `lab_orders`/`lab_sensors` detected; advisor suggests single **and composite (2-column)** indexes; HypoPG ranks designs ("× faster" + scan/sort); three methods compared; **Create** shows the measured before/after |
| **4 — Connection flood** (forecast) | `🔌 Connection flood` | `total_connections` ramps *gradually*; the forecast predicts **"breaches 60 in ~N s"** (60 = 75% of `max_connections`), then recedes as it plateaus |
| **5 — Seq-scan storm** (anomaly) | `🌊 Seq-scan storm` | a *sharp* `blks_read_rate` / `io_read_latency` spike — a different fingerprint from the vacuum-lag creep, same model |

Everything is plain SQL underneath — peek anytime:

```bash
make psql
# then, e.g.:
SELECT * FROM lab_control;
SELECT ts, io_read_latency_ms, total_connections, dead_tuple_ratio
FROM lab_metrics ORDER BY ts DESC LIMIT 10;
```

---

## How the pipeline works (where to read the code)

| Stage | File | What it does |
|---|---|---|
| Container | [Dockerfile](Dockerfile) | `postgres:16` + `pg_stat_statements`, `pgstattuple`, **HypoPG** |
| Knobs + schema | [lab/db.py](lab/db.py) | `lab_control`, `lab_metrics`, `lab_query_stats`, demo tables (the bad-design `lab_orders` + the composite-index `lab_sensors`) |
| Load | [lab/workload.py](lab/workload.py) | paced worker threads sized by the knobs (incl. the missing-index queries) |
| Sampling | [lab/collector.py](lab/collector.py) | snapshots `pg_stat_*` every 2s + query stats into `lab_query_stats` |
| Features | [lab/features.py](lab/features.py) | cumulative counters → per-interval **rates** |
| Anomaly | [lab/anomaly.py](lab/anomaly.py) | Isolation Forest, rolling re-fit, per-dimension **attribution** (+ score explainer) |
| Forecast | [lab/forecast.py](lab/forecast.py) | Holt's linear + time-to-breach |
| Statistics | [lab/stats.py](lab/stats.py) | summary stats (MAD, CV, skew, p95/p99, z) + Mahalanobis distance |
| Bloat | [lab/diagnostics.py](lab/diagnostics.py) | real bloat via `pgstattuple_approx` |
| Indexes | [lab/index_advisor.py](lab/index_advisor.py) | overkill (Utility-vs-Cost) **+** missing-index detection (EXPLAIN GENERIC_PLAN + HypoPG), 3-way ranking, and measured before/after |
| Visuals | [lab/plots.py](lab/plots.py) | attribution bars, fingerprint heatmap, small multiples, control chart, forecast, index scatter, HypoPG speedup, method comparison, before/after |
| Dashboard | [dashboard/app.py](dashboard/app.py) | Streamlit tabs + knob buttons |

**Why these models?** They're fast, explainable, and unsupervised /
near-unsupervised — exactly what you deploy *first* (read-only, zero-action). The
ML in the index advisor *prioritises* suggestions; the per-index cost itself is
the planner's (via HypoPG), not a guess.

---

## Production notes (honest caveats)

- **Derived rates, not raw counters.** Most `pg_stat_*` columns are cumulative;
  the collector takes deltas between snapshots. Get this wrong and every model
  downstream is wrong.
- **The forecaster is intentionally simple.** Holt's linear nails a ramp toward
  a ceiling and is trivial to explain. For strong multi-seasonality reach for
  **SARIMA/Prophet**; for non-linear dynamics, an **LSTM** (see `../src_full`).
- **False positives are real.** The detector fires on *any* novelty, including
  benign ones (a planned migration). In production, gate on persistence
  ("anomalous for N consecutive samples") and keep a human in the loop — which
  is exactly what the `Run VACUUM` button models.
- **This lab predicts; it does not auto-remediate.** That's deliberate: Phase 1
  of the roadmap is observe-only.

---

## Configuration

Everything is overridable via environment variables (see
[lab/config.py](lab/config.py)) — e.g. point at a non-Docker database:

```bash
export LAB_DSN="host=myhost port=5432 dbname=app user=monitor password=..."
```

(That database needs `track_io_timing = on` and the `pg_stat_statements`
extension — both preconfigured in the Docker option.)

## Teardown

```bash
make down        # stop PostgreSQL and delete its data volume
```
