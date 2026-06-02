# 🧪 Hands-On Lab Walkthrough — The Elephant That Learns

A guided, self-paced walkthrough of the lab. Work through it top to bottom: you
drive a real PostgreSQL into trouble and watch a small ML pipeline detect,
explain, forecast, and help you fix each problem.

Each step is written as:

- **DO** — the action you take.
- **WAIT** — roughly how long before the effect shows.
- **WATCH** — what you should see on the dashboard.
- **NOTES** — what is actually happening under the hood, and why it matters.

> Each exercise is independent and repeatable. If anything looks stuck, see
> **Troubleshooting** at the bottom — the safe reset is always
> **😌 Calm baseline**.

---

## ⏱️ Setup (one-time, ≈ 3 min)

The anomaly detector needs ~1 minute of calm data to learn what "normal" looks
like, so bring the lab up and let it settle *before* you start stressing it.

```bash
cd lab
make venv          # one-time: create the Python env and install deps
make up            # start PostgreSQL (Docker) — waits until healthy
make init          # create the schema + seed data (first time / after `make down`)
```

Open **three terminals** (or tmux panes) and start the long-running processes —
leave each running for the whole session:

```bash
make collector     # terminal A — samples pg_stat_* every 2s into lab_metrics
make workload      # terminal B — the knob-driven, paced load generator
make dashboard     # terminal C — opens http://localhost:8501
```

Then warm up:

1. In the dashboard sidebar, click **😌 Calm baseline (reset)**.
2. **Let it idle for 60–90 seconds.** The **Overview** tab should settle to ✅
   and the gauges stop drifting — the detector has now learned "normal".
3. Sanity check: the **Anomaly** tab's fingerprint heatmap should be mostly pale
   (every dimension near 0σ).

> 🔁 **Coming back later?** If you ran the lab earlier, the churn table may
> still be bloated. For a pristine start: `make down && make up && make init`,
> then warm up again. (`make down` wipes the data volume.)

Leave the dashboard on the **Overview** tab. You're ready.

---

## 🎬 Exercise 1 — Anomaly detection: catching vacuum lag (≈ 2.5 min)

**Goal:** see an unsupervised model flag a slow *creep* and tell you *which
dimension* is wrong — with no thresholds configured.

**DO** — Sidebar → **🧟 Vacuum lag (churn)**.

**NOTES** — this starts a workload that updates rows faster than autovacuum can
clean them (autovacuum is disabled on that table on purpose). Dead tuples pile
up — a classic maintenance problem. Nobody set a threshold for it.

**WAIT** — ~20–40 s.

**WATCH (Overview)** — the banner flips to **🚨 ANOMALY** and *names the
culprit*, e.g. *"driven by: dead_tuple_ratio (+2.9σ), cache_hit_ratio (−4.3σ)"*.
The **why-flagged?** bar chart fills in.

**NOTES** — the model doesn't just say "something's wrong", it says *what*: dead
tuples far above normal, cache-hit ratio collapsing. That pairing is the
fingerprint of vacuum lag. The numbers are in **σ (standard deviations from
learned normal)** — every metric is standardised to that common unit, which is
how the model compares millisecond-scale and count-scale signals on equal terms.

**DO** — switch to the **Anomaly (multi-dimensional)** tab.

**WATCH** — on the **fingerprint heatmap**, the `dead-tuple ratio` row glows red
while `cache hit ratio` / `transactions / sec` go blue, with ▼ marks on the
flagged moments; the **small multiples** show those panels bending together at
the same instant.

**NOTES** — a database's state is many signals at once, so one line chart can't
tell you what's wrong. The heatmap and small multiples let you *correlate* —
which dimensions moved, and that they moved *together*. That correlation is the
diagnosis.

**(optional, ~30 s) DO** — open the **Statistics** tab to see *how* the model
decides. The **control chart** plots each reading as a point against the
mean ± σ bands; the **distribution** shows where the latest value falls; the
**Mahalanobis distance** collapses all dimensions into one "how abnormal right
now" number.

**NOTES** — under the hood it's just *distance from normal*. The Isolation
Forest flags points that sit far out across all dimensions jointly — which
catches weird *combinations* a per-metric "alert at 3σ" rule would miss. There's
an **"How is the anomaly score computed?"** expander on the Anomaly tab with the
full explanation.

---

## 🧹 Exercise 2 — Index Overkill + the human-in-the-loop fix (≈ 1.5 min)

**Goal:** find indexes that cost more than they're worth, and watch the detector
*adapt* after you remediate.

**DO** — switch to the **Indexes & Bloat** tab (the churn from Exercise 1 is
still running).

**WATCH** — under **Table bloat**, *Dead-tuple space %* is climbing (a real
`pgstattuple_approx` measurement). In the **Index Overkill** chart, three index
rows are **red** — `payload_idx`, `updated_idx`, `user_payload_idx`, each
annotated "used 0× · DROP — write tax" — with commented-out `DROP INDEX
CONCURRENTLY …` suggestions below.

**NOTES** — those three indexes are never used by any query, yet every update
must maintain them — pure *write tax*. The advisor scores each index on
usefulness (how often it's scanned) vs upkeep (writes on its table); barely-used
+ heavily-written = the red "drop" verdict. The `DROP` SQL is **commented out**
on purpose: the model advises, you decide.

**DO** — Sidebar → **🧹 Run VACUUM (fix vacuum lag)**.

**WAIT** — ~15–30 s (a few dashboard refreshes).

**WATCH (Overview)** — dead-tuple % drops and the banner returns to **✅**.

**NOTES** — the detector *adapts*: it re-fits "normal" on a rolling window every
refresh, so once the problem is fixed it stops alerting. That's the difference
between a model that learns and a static threshold that keeps firing. (If you
leave a fault running a long time, the detector eventually treats it as the new
normal — that's the same adaptation, seen from the other side.)

**(adapt vs frozen) DO** — to see that contrast directly: with the system calm,
click **❄️ Freeze normal (stop learning)** in the sidebar, then induce a fault
(e.g. **🧟 Vacuum lag**). **WATCH** the Anomaly tab show a 🚨 that **stays** —
the pinned baseline never re-learns, so the drift keeps reading as anomalous.
Now click **🔄 Resume learning**: within a few refreshes the rolling window
re-learns and the alert clears. **NOTES** — freezing is how you'd hold a trusted
baseline ("this is known-good normal") instead of letting it drift; resuming is
the adaptive default. Same data, two philosophies — that's the lesson.

**DO** — Sidebar → **🔄 Resume learning** (if frozen) then **😌 Calm baseline**.

---

## ➕ Exercise 3 — Missing index: detect, rank three ways, fix, measure (≈ 3 min)

**Goal:** go from "this query is slow" to a planner-verified index
recommendation, compare three ways of prioritising it, and *measure* the
improvement after applying it.

**DO** — Sidebar → **💸 Expensive queries (missing index)**. This ramps up
unindexed queries on two tables: `lab_orders` (`WHERE status = …`,
`WHERE customer_id = … ORDER BY created_at`, `WHERE created_at >= …`) and the
time-series `lab_sensors` (`WHERE device_id = $1 AND reading_ts >= $2 ORDER BY
reading_ts DESC LIMIT 50`). Neither table has the needed index, so every call
sequentially scans the whole table.

**WAIT** — ~30–45 s so the queries accumulate in `pg_stat_statements`.

**NOTES** — these are realistic "we forgot an index" queries. As the load ramps
you'll see block-reads climb on the Overview/Statistics tabs — the database is
reading every page, repeatedly.

**DO** — open the **Indexes & Bloat** tab → click **🔍 Analyze missing indexes**.

**WATCH** — a table of candidates with **net-benefit (ms)**, **% saving**,
**cluster**, and **forecast**. Note one suggestion is a **two-column composite**:
`lab_sensors (device_id, reading_ts)`. Below it, the **HypoPG "× faster"** chart
for the best query shows each design with its scan method and whether a Sort
survives — the composite (≈**1000×**, "Index, no Sort") beats the single column
("Bitmap Heap, needs Sort") and the **1×** no-index baseline ("Seq, needs Sort").

**NOTES** — the advisor takes the costliest queries from `pg_stat_statements`,
plans each with `EXPLAIN (GENERIC_PLAN)` to find the sequential scans, then uses
**HypoPG** (hypothetical indexes — *no build, no lock, no disk*) to confirm which
indexes the planner would actually use and how fast they'd be. It tests **single
and composite** designs and suggests whichever wins: for the sensor query a
two-column `(device_id, reading_ts)` index filters, range-scans *and* returns
rows already ordered — so the planner stops at the `LIMIT` with no sort, which a
single-column index can't do. These are the planner's own numbers, not guesses —
and it won't suggest an index a `LIKE '%x%'` scan can't use.

**DO** — open the **🔬 Compare the three ranking methods** expander.

**WATCH** — three bars per candidate; they **disagree**. Net-benefit and cluster
tend to put `status` first (biggest immediate win), while **forecast** puts
`created_at` first.

**NOTES** — same suggestions, three ML-flavoured priorities:
- **Net-benefit (#2)** — read time saved *minus the index's write tax*, so it
  won't recommend an index that quietly slows a write-hot table.
- **Workload clustering (#1)** — KMeans groups queries by access pattern and
  scores the index by its *whole cluster's* benefit ("index once, help many").
- **Forecast (#3)** — fits a trend to each query's history and ranks by
  *projected* future cost — fix what's *about to* hurt, not just today's worst.

They disagree because they optimise for different things, and seeing the
disagreement is the point: you choose the lens that fits your situation.

**DO** — pick a ranking (e.g. net-benefit), then click
**✅ Create index on lab_orders.customer_id**.

**WATCH** — an **Applied indexes — measured before/after** panel appears at the
top of the tab: a red 'before' bar next to a tiny green 'after' bar, labelled
e.g. **108× faster (7.5 → 0.07 ms), Seq Scan → Index Only Scan**. The suggestion
leaves the list, but the measured result stays on screen.

**NOTES** — creating the index is human-in-the-loop (your click). The lab times
the real query with `EXPLAIN ANALYZE` *just before and just after* building the
index, so what you see is the **measured** improvement, not an estimate — and it
persists so the win is still visible after the suggestion is gone.

**DO** — Sidebar → **😌 Calm baseline**. To run this exercise again, drop the
index first:
`docker exec elephant_lab_pg psql -U lab -d lab -c "DROP INDEX idx_lab_orders_customer_id;"`

---

## 🔮 Exercise 4 — Forecasting: predict saturation *before* it happens (≈ 2.5 min)

**Goal:** watch a metric climb gradually and see the forecaster predict *when* it
will cross a danger line — the lead time you'd act on.

**DO** — Sidebar → set **Forecast metric** = `total_connections`, then click
**🔌 Connection flood (+45)**.

**DO** — switch to the **Forecast** tab and leave it up.

**WAIT** — ~30–50 s while the ramp gets going.

**WATCH** — the observed connections rise — *irregularly* (the ramp is jittery,
not a clean line), always upward. Two forecast lines project forward: the red
**Holt's-linear forecast** (with its 95% band) and a purple **linear trend (last
5 min)**. The title reads **"breaches 60 in ~N s"** (60 = the 75%-of-max
"connection pressure" line).

**NOTES** — this isn't "is this abnormal?", it's "*when do we hit the wall?*".
The two lines let you compare methods: the **5-min linear trend** fits a plain
straight line to the last five minutes (every point weighted equally), while
**Holt's method** weights recent points more, so it reacts faster to a change in
slope. While the load climbs they roughly agree; the difference shows up next…

**WATCH (the honest part)** — as the ramp **plateaus** below the line, the two
forecasts **diverge**: Holt's line flattens to the new level (no breach), while
the naive 5-min linear keeps sloping up and still projects a breach — it's being
misled by the now-stale rising data in its window.

**NOTES** — that divergence is the teaching moment: the recent-weighted method
adapts to the plateau, the equal-weight straight line lags. The forecast tracks
reality: the ramp levelled off, so Holt's predicted breach slid away — exactly
what you'd want after scaling in time. And it's
honest about its limits: you can't forecast a collapse you've never seen. This
works because the degradation is *gradual and recurring*. A one-off cliff is
unpredictable for any model — which is why anomaly detection and forecasting are
partners, not substitutes.

> Why connections and not dead tuples here? `dead_tuple_ratio` also forecasts a
> breach, but dead tuples swamp live rows within seconds of churn, so it shoots
> past its threshold almost immediately ("breaches in ~0 s" = already over). The
> gradual connection ramp is the clearer *forecast-tracking* example; dead-tuple
> growth is the better *anomaly* example (Exercise 1).

**DO** — **🧹 Run VACUUM**, then **😌 Calm baseline** to reset.

---

## 🌊 Exercise 5 (optional) — A different anomaly *shape* (≈ 1 min)

**Goal:** confirm the detector isn't a one-trick rule — a totally different fault
produces a totally different fingerprint, with no new code.

**DO** — Sidebar → **🌊 Seq-scan storm**. Watch the Overview banner (or the
Anomaly tab).

**WATCH** — the banner flips to 🚨 driven by `blks_read_rate` /
`io_read_latency` — a **sharp spike**, not a slow creep.

**NOTES** — completely different fingerprint: a sudden I/O storm from full table
scans, versus Exercise 1's gradual vacuum-lag creep. Same unsupervised model, no
new rules — it learned the *region* of normal, so anything outside it stands
out, fast or slow.

**DO** — **😌 Calm baseline (reset)**.

---

## 💾 Where the data lives (for later analysis)

Everything the lab collects is written back into PostgreSQL, so you can query the
past and even use it to train other models:

| Table | What it holds |
|-------|---------------|
| `lab_metrics` | the per-interval time-series of every derived metric |
| `lab_query_stats` | periodic snapshots of the top `pg_stat_statements` queries |
| `lab_control` | the current knob settings |

```bash
make psql          # open psql inside the container, then e.g.:
#   SELECT ts, io_read_latency_ms, total_connections, dead_tuple_ratio
#   FROM lab_metrics WHERE ts > now() - interval '15 min' ORDER BY ts;
```

---

## 🧯 Troubleshooting

| Symptom | Fix |
|---|---|
| Dashboard shows *"Collecting baseline…"* | The collector isn't running, or there are <5 samples yet. Check terminal A; wait 10–20 s. |
| `FATAL: too many clients` / connection errors | A flood knob is too high or stale connections linger. Sidebar → **Calm baseline**; if it persists, `docker compose restart` then re-warm ~60 s. |
| Banner won't flip to 🚨 after inducing a fault | The detector may have *adapted* to a long-running fault. Click **Calm baseline**, wait ~30 s, then induce the fault fresh. |
| Charts look frozen | The panels refresh every 3 s; give it a beat. If truly stuck, rerun `make dashboard`. |
| "Analyze missing indexes" shows nothing | Run the **💸 Expensive queries** scenario first and wait ~30 s so the queries register; also make sure no leftover `idx_lab_orders_*` index already exists from a previous run. |
| `VACUUM` errors with *"could not resize shared memory segment … No space left on device"* | Docker `/dev/shm` too small for parallel vacuum. `docker-compose.yml` sets `shm_size: 1gb`; if you built the lab before that, run `docker compose up -d` to recreate the container. |
| `lab_events` is huge (GBs) after lots of churn | Plain VACUUM frees space for reuse but doesn't shrink the file. For a small, pristine table: `make down && make up && make init`. |
| Total reset to pristine | `make down && make up && make init`, then re-warm 60–90 s. |

**Golden rule:** when in doubt, click **😌 Calm baseline**, wait, and carry on.
Every exercise is independent and repeatable.

---

## 🧹 When you're done

```bash
# Ctrl-C the three terminals (collector / workload / dashboard), then:
make down        # stop PostgreSQL and delete its data volume
```

---

## One-glance cheat sheet

| Exercise | Sidebar action | Tab | What you observe |
|-----|----------------|-----|----------|
| Warm-up | Calm baseline | Overview | learn "normal" (60–90 s) |
| 1 Anomaly | 🧟 Vacuum lag | Overview → Anomaly → Statistics | names the culprit dimension; "distance from normal in σ" |
| 2 Overkill + fix | (churn on) → 🧹 VACUUM | Indexes & Bloat | overkill flagged; detector adapts after the fix |
| 3 Missing index | 💸 Expensive queries → 🔍 Analyze → 🔬 Compare → ✅ Create | Indexes & Bloat | 3-way ranking; measured before/after (≈100× faster) |
| 4 Forecast | metric=`total_connections`, 🔌 Connection flood | Forecast | gradual ramp; "breaches 60 in ~N s" = lead time |
| 5 (opt) | 🌊 Seq-scan storm | Anomaly | a different fingerprint, same model |

> The load **ramps over ~2 minutes**, so give Exercises 3 and 4 a little more
> wall-clock — the slow climb toward the line *is* the lesson.

You can also drive every action from a second terminal instead of the sidebar:
`python bin/control.py vacuum-lag | scan-storm | slow-queries | connection-flood | vacuum | calm`.
