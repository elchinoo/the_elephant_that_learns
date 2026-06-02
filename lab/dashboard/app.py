"""
The Elephant That Learns — LIVE dashboard.

Run it (after `make up`, `make init`, and starting the workload + collector):

    streamlit run dashboard/app.py

Layout (tabs):
  Overview          status banner + live gauges + "why flagged" attribution
  Anomaly (multi-D) the multidimensional views: fingerprint heatmap + all
                    dimensions as small multiples — so you SEE which dimensions
                    moved and how they correlate, not just a single line.
  Forecast          Holt's-linear saturation forecast + time-to-breach.
  Bloat & Indexes   real table bloat (pgstattuple) + Index-Overkill detection.

Sidebar: the LOAD KNOBS (scenario buttons + sliders + a VACUUM "fix").
"""

import os
import sys

# --- make `import lab` work regardless of launch directory -----------------
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from lab import anomaly, db, diagnostics, index_advisor, plots, stats  # noqa: E402
from lab.config import CONFIG  # noqa: E402
from lab.forecast import forecast_series  # noqa: E402


# Metrics you can point the forecaster at, with a sensible saturation threshold.
# For connections we alarm at 75% of max_connections — the realistic
# "connection pressure" line a DBA acts on, well before the hard ceiling. The
# paced flood's steep phase projects across it (lead time); as it plateaus below
# it, the predicted breach recedes — "we caught it in time".
_CONN_ALERT = round(0.75 * CONFIG.max_connections)
FORECAST_TARGETS = {
    "total_connections": float(_CONN_ALERT),
    "active_connections": float(_CONN_ALERT),
    "dead_tuple_ratio": 0.30,
    "io_read_latency_ms": 5.0,
    "blks_read_rate": 50000.0,
}

# Metrics you can inspect on the Statistics tab (the model's feature set + the
# total-connection gauge).
STAT_METRICS = [
    "io_read_latency_ms", "tps", "cache_hit_ratio", "active_connections",
    "dead_tuple_ratio", "blks_read_rate", "total_connections",
]


st.set_page_config(page_title="The Elephant That Learns — Live Lab", layout="wide")


# ---------------------------------------------------------------------------
# Sidebar: the load knobs (each control writes to lab_control via SQL).
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    st.sidebar.title("🐘 Load knobs")
    st.sidebar.caption("Each control writes lab_control; the workload reacts in ~1s.")

    with db.connect() as conn:
        knobs = db.get_control(conn)
    st.sidebar.write(f"**Current scenario:** `{knobs['scenario']}`")

    st.sidebar.subheader("Scenarios")
    if st.sidebar.button("😌 Calm baseline (reset)", use_container_width=True):
        with db.connect() as conn:
            db.reset_control(conn)
        st.rerun()
    if st.sidebar.button("📈 Load peak (OLTP x16)", use_container_width=True):
        with db.connect() as conn:
            db.set_control(conn, oltp_workers=16, scenario="load peak")
        st.rerun()
    if st.sidebar.button("🧟 Vacuum lag (churn)", use_container_width=True):
        with db.connect() as conn:
            db.set_control(conn, churn_workers=10, scenario="vacuum lag")
        st.rerun()
    if st.sidebar.button("🌊 Seq-scan storm", use_container_width=True):
        with db.connect() as conn:
            db.set_control(conn, scan_storm=True, scenario="seq-scan storm")
        st.rerun()
    if st.sidebar.button("🔌 Connection flood (+45)", use_container_width=True):
        with db.connect() as conn:
            db.set_control(conn, idle_connections=45, scenario="connection flood")
        st.rerun()
    if st.sidebar.button("💸 Expensive queries (missing index)", use_container_width=True):
        with db.connect() as conn:
            db.set_control(conn, slow_query_workers=6, scenario="missing index")
        st.rerun()

    st.sidebar.subheader("Remediation")
    if st.sidebar.button("🧹 Run VACUUM (fix vacuum lag)", use_container_width=True):
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute("VACUUM (ANALYZE) lab_events;")
        st.sidebar.success("VACUUM done — watch the detector adapt back to normal.")

    # --- learning mode: adapt (rolling) vs frozen (pinned baseline) ----
    st.sidebar.subheader("Learning")
    frozen = st.session_state.get("frozen_detector") is not None
    if st.sidebar.button("❄️ Freeze normal (stop learning)",
                         use_container_width=True, disabled=frozen):
        with db.connect() as conn:
            dfw = anomaly.load_recent(conn)
        bundle = anomaly.fit_detector(dfw)
        if bundle is None:
            st.sidebar.warning("Not enough data yet — let it run ~30s, then freeze.")
        else:
            st.session_state["frozen_detector"] = bundle
            st.session_state["frozen_at"] = str(dfw["ts"].iloc[-1])[:19]
            st.rerun()
    if st.sidebar.button("🔄 Resume learning (rolling window)",
                         use_container_width=True, disabled=not frozen):
        st.session_state.pop("frozen_detector", None)
        st.session_state.pop("frozen_at", None)
        st.rerun()
    if frozen:
        st.sidebar.info(f"❄️ Baseline FROZEN at {st.session_state.get('frozen_at')}")
    else:
        st.sidebar.caption("🔄 Learning live (re-fits the rolling window each refresh)")

    st.sidebar.subheader("Fine control")
    oltp = st.sidebar.slider("oltp_workers", 0, 24, int(knobs["oltp_workers"]))
    churn = st.sidebar.slider("churn_workers", 0, 20, int(knobs["churn_workers"]))
    idle = st.sidebar.slider("idle_connections", 0, 50, int(knobs["idle_connections"]))
    slowq = st.sidebar.slider("slow_query_workers", 0, 8,
                              int(knobs["slow_query_workers"]))
    scan = st.sidebar.checkbox("scan_storm", value=bool(knobs["scan_storm"]))
    if st.sidebar.button("Apply fine control", use_container_width=True):
        with db.connect() as conn:
            db.set_control(conn, oltp_workers=oltp, churn_workers=churn,
                           idle_connections=idle, slow_query_workers=slowq,
                           scan_storm=scan, scenario="custom")
        st.rerun()

    st.sidebar.subheader("Forecast / Stats")
    st.sidebar.selectbox("Forecast metric", list(FORECAST_TARGETS), key="forecast_metric")
    st.sidebar.selectbox("Statistics metric", STAT_METRICS, key="stats_metric")
    st.sidebar.caption("Panels auto-refresh every 3s.")


# ---------------------------------------------------------------------------
# The auto-refreshing main panel (a fragment so the sidebar stays put).
# ---------------------------------------------------------------------------
@st.fragment(run_every=3)
def live_view() -> None:
    forecast_metric = st.session_state.get("forecast_metric", "total_connections")

    with db.connect() as conn:
        df = anomaly.load_recent(conn)

    if len(df) < 5:
        st.info("Collecting baseline… start the workload + collector and wait ~30s.")
        return

    # Run both models once; reuse across tabs. If the baseline is FROZEN, score
    # against the pinned bundle (no re-learning); otherwise re-fit the rolling
    # window (adaptive).
    frozen = st.session_state.get("frozen_detector")
    if frozen is not None:
        result = anomaly.score(df, frozen)
    else:
        result = anomaly.detect(df)
    verdict = anomaly.latest_verdict(result)
    fc = forecast_series(df, column=forecast_metric,
                         threshold=FORECAST_TARGETS[forecast_metric])

    tab_overview, tab_anom, tab_stats, tab_fc, tab_idx = st.tabs(
        ["Overview", "Anomaly (multi-dimensional)", "Statistics",
         "Forecast", "Indexes & Bloat"]
    )

    # ---- Overview -----------------------------------------------------
    with tab_overview:
        c1, c2 = st.columns(2)
        with c1:
            if verdict["anomalous"]:
                # Name the culprit dimensions, not just "anomaly".
                drivers = ", ".join(
                    f"{k} ({v:+.1f}σ)" for k, v in verdict["drivers"]
                )
                st.error(f"🚨 ANOMALY — driven by: {drivers}")
            else:
                st.success("✅ Behaviour within learned normal")
        with c2:
            if fc.breach_eta_s is not None:
                st.warning(
                    f"⏳ PREDICTED: **{fc.column}** crosses {fc.threshold:g} in "
                    f"~**{fc.breach_eta_s:.0f}s** (earliest ~{fc.earliest_eta_s:.0f}s)"
                )
            else:
                st.info(f"🔮 No saturation of **{fc.column}** predicted in horizon")

        latest = df.iloc[-1]
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Total connections",
                  f"{int(latest['total_connections'])} / {CONFIG.max_connections}")
        g2.metric("I/O read latency", f"{latest['io_read_latency_ms']:.2f} ms")
        g3.metric("Dead-tuple ratio", f"{latest['dead_tuple_ratio'] * 100:.1f} %")
        g4.metric("TPS", f"{latest['tps']:.0f}")

        st.markdown("#### Why is the current state (ab)normal?")
        st.caption("Each dimension's deviation from learned-normal, in σ. "
                   "This is the 'why' behind the alert.")
        st.pyplot(plots.plot_attribution(result))

    # ---- Anomaly (multidimensional) -----------------------------------
    with tab_anom:
        # Make the learning mode explicit — it changes how to read the chart.
        if frozen is not None:
            st.warning(f"❄️ **Baseline FROZEN** (pinned at "
                       f"{st.session_state.get('frozen_at')}). The model is NOT "
                       "re-learning — drift keeps showing as anomalies until you "
                       "Resume learning.")
        else:
            st.success("🔄 **Learning live** — the baseline re-fits the rolling "
                       "window every refresh, so it adapts as 'normal' shifts.")
        st.markdown("#### Anomaly fingerprint — all dimensions over time")
        mode = ("scored against a frozen baseline"
                if frozen is not None
                else f"learned from the first {result.n_train} of {len(df)} samples")
        st.caption(
            f"Window {mode}. Red = above normal, blue = below; black ▼ marks "
            "flagged moments. Look for which rows light up together."
        )
        st.pyplot(plots.plot_feature_heatmap(result))

        st.markdown("#### Every dimension, side by side")
        st.caption("When the anomaly fires, which panels jump together?")
        st.pyplot(plots.plot_small_multiples(result))

        st.markdown("#### Anomaly score")
        st.pyplot(plots.plot_anomaly_score(result))
        with st.expander("ℹ️ How is the anomaly score computed?"):
            st.markdown(anomaly.SCORE_EXPLANATION)

    # ---- Statistics ---------------------------------------------------
    with tab_stats:
        metric = st.session_state.get("stats_metric", "io_read_latency_ms")
        st.markdown(f"#### Simple σ over the window — `{metric}`")
        st.caption(
            "The plain statistical view: mean and standard deviation computed "
            "over the whole current window (the σ value is printed on the chart). "
            "Each reading is a point coloured by how many σ it sits from the mean "
            "— blue ≤2σ, orange 2–3σ, red >3σ. This is exactly what a naive "
            "'alert at mean ± 3σ' monitor would see; compare it to the ML score, "
            "which learns normal and looks at all dimensions together."
        )
        st.pyplot(plots.plot_control_chart(result.df, metric, baseline="window"))

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Distribution")
            st.caption("Shape of the metric; mean vs median gap hints at skew. "
                       "Red line = latest value's place in the distribution.")
            st.pyplot(plots.plot_distribution(result.df, metric))
        with c2:
            st.markdown("#### Multivariate abnormality")
            st.caption("Mahalanobis distance folds ALL dimensions (and their "
                       "correlations) into one number, vs a chi-square cutoff.")
            st.pyplot(plots.plot_mahalanobis(result.df, n_train=result.n_train))

        st.markdown("#### Summary statistics (all dimensions)")
        st.caption(
            "Beyond mean/σ: **MAD** = robust spread (σ ≫ MAD ⇒ outlier-heavy); "
            "**CV** = spread relative to level (comparable across metrics); "
            "**skew** > 0 ⇒ right-tailed (why we sometimes log-transform); "
            "**p95/p99** = the tail your SLO lives in; **latest z** = exactly "
            "what the detector sees for that dimension right now."
        )
        st.dataframe(stats.summary_table(result.df), use_container_width=True,
                     hide_index=True)

    # ---- Forecast -----------------------------------------------------
    with tab_fc:
        st.caption("Holt's-linear trend projected forward with a 95% band; the ✕ "
                   "marks the predicted saturation breach.")
        st.pyplot(plots.plot_forecast(fc))

    # ---- Bloat & Indexes ----------------------------------------------
    with tab_idx:
        _render_indexes_and_bloat()


def _apply_index_and_measure(row) -> None:
    """Measure the query BEFORE, create the index, measure AFTER, record it.

    Captures real EXPLAIN ANALYZE timings on either side of the CREATE INDEX so
    the improvement is shown (and persisted) even after the suggestion leaves
    the list. Then refreshes the suggestions.
    """
    table, column = row["table"], row["column"]
    # Measure on the LEADING column (a composite index is still used by an
    # equality on its first column), so the representative query is valid.
    measure_col = row.get("leading_col", column)
    with db.connect() as conn:
        before = index_advisor.measure_query_ms(conn, table, measure_col)
    index_advisor.apply_index(row["create_sql"])
    with db.connect() as conn:
        after = index_advisor.measure_query_ms(conn, table, measure_col)

    applied = st.session_state.get("applied_indexes", [])
    applied.append({
        "table": table, "column": column,
        "before_ms": before["exec_ms"], "after_ms": after["exec_ms"],
        "before_scan": before["scan_type"], "after_scan": after["scan_type"],
        "speedup": (round(before["exec_ms"] / after["exec_ms"], 1)
                    if after["exec_ms"] > 0 else None),
    })
    st.session_state["applied_indexes"] = applied

    # Refresh the suggestions (the fixed query should drop off the list).
    with db.connect() as conn:
        s = index_advisor.suggest_missing_indexes(conn)
        st.session_state["missing_idx"] = index_advisor.score_suggestions(conn, s)


def _render_indexes_and_bloat() -> None:
    """MISSING indexes (ML-ranked + measured), index OVERKILL, and table BLOAT."""
    # ===== 0. APPLIED — persistent measured before/after =====================
    # Shown FIRST and always, so creating an index proves its worth even though
    # the suggestion then leaves the list.
    applied = st.session_state.get("applied_indexes", [])
    if applied:
        st.markdown("### ✅ Applied indexes — measured before/after")
        st.caption("Real EXPLAIN ANALYZE timings captured just before and after "
                   "each index was created (seq scan → index scan).")
        st.pyplot(plots.plot_before_after(applied))
        st.dataframe(
            pd.DataFrame(applied)[["table", "column", "before_ms", "after_ms",
                                   "speedup", "before_scan", "after_scan"]],
            use_container_width=True, hide_index=True,
        )

    # ===== 1. MISSING INDEXES (button-driven: planning + estimate is heavy) ===
    st.markdown("### ➕ Missing indexes — expensive queries that need one")
    st.caption(
        "Finds full sequential scans on unindexed filter columns (EXPLAIN "
        "GENERIC_PLAN), verifies each with HypoPG, then ranks them three ways — "
        "net-benefit (#2), workload-cluster benefit (#1) and forecast priority "
        "(#3). The per-index cost is the planner's; the ranking is the ML layer."
    )
    if st.button("🔍 Analyze missing indexes"):
        with st.spinner("Planning, estimating with HypoPG, and scoring…"):
            with db.connect() as conn:
                sug = index_advisor.suggest_missing_indexes(conn)
                sug = index_advisor.score_suggestions(conn, sug)
            st.session_state["missing_idx"] = sug
            top = index_advisor.pick_query_for_ranking(sug)
            if top is not None:
                st.session_state["idx_ranking"] = index_advisor.rank_query_indexes(
                    top["full_query"], top["table"], top["filter_cols"],
                    top["order_cols"])
                st.session_state["idx_ranking_for"] = \
                    f"{top['table']} query filtering on {top['column']}"
            else:
                st.session_state["idx_ranking"] = None

    sug = st.session_state.get("missing_idx")
    if sug is None:
        st.info("Click **Analyze missing indexes** (run the 💸 scenario first to "
                "generate expensive queries).")
    elif sug.empty:
        st.success("No missing-index candidates — nothing the planner would benefit "
                   "from right now (or you've already created them).")
    else:
        # --- pick which ML method orders the list -------------------------
        method = st.radio(
            "Prioritise by", ["net-benefit (#2)", "cluster (#1)", "forecast (#3)"],
            horizontal=True, key="idx_method")
        sort_col = {"net-benefit (#2)": "net_benefit_ms",
                    "cluster (#1)": "cluster_benefit_ms",
                    "forecast (#3)": "forecast_total_ms"}[method]
        ranked = sug.sort_values(sort_col, ascending=False).reset_index(drop=True)

        st.dataframe(
            ranked[["table", "column", "calls", "savings_pct",
                    "read_gain_ms", "write_cost_ms", "net_benefit_ms",
                    "cluster", "cluster_benefit_ms", "forecast_total_ms"]],
            use_container_width=True, hide_index=True,
        )

        # --- compare the three methods (visual) ---------------------------
        with st.expander("🔬 Compare the three ranking methods"):
            st.caption("Each candidate scored by all three methods (as % of that "
                       "method's top pick). Where the tallest bar sits differs by "
                       "method — that's why you have all three.")
            st.pyplot(plots.plot_method_comparison(sug))
            st.dataframe(
                sug[["table", "column", "rank_net", "rank_cluster", "rank_fcst"]],
                use_container_width=True, hide_index=True,
            )

        # --- per-suggestion create button (measures before/after) ---------
        for _, row in ranked.iterrows():
            c1, c2, c3 = st.columns([3, 1, 1])
            c1.code(row["create_sql"], language="sql")
            c2.metric("net benefit", f"{row['net_benefit_ms']:.0f} ms")
            c3.metric("saving", f"{row['savings_pct']:.0f}%")
            if st.button(f"✅ Create index on {row['table']}.{row['column']}",
                         key=f"mk_{row['table']}_{row['column']}"):
                _apply_index_and_measure(row)
                st.rerun()

        # --- HypoPG candidate-design ranking (speedup) --------------------
        ranking = st.session_state.get("idx_ranking")
        if ranking is not None and not ranking.empty:
            st.markdown("#### 🏁 HypoPG — which index *design* is fastest?")
            st.caption(
                f"For the {st.session_state.get('idx_ranking_for', 'top query')}: "
                "single vs composite vs the current no-index baseline, each tested "
                "as a hypothetical index. Bars show **× faster** than today."
            )
            st.pyplot(plots.plot_hypopg_ranking(ranking))

    # ===== 2. INDEX OVERKILL (cheap; live) ====================================
    st.markdown("### ➖ Index Overkill — Utility vs Cost (drop the useless)")
    st.caption("Bottom-right = scanned rarely but written constantly = write tax.")
    with db.connect() as conn:
        idx = index_advisor.analyze(conn)
        drops = index_advisor.drop_suggestions(idx)
    st.pyplot(plots.plot_index_overkill(idx))
    if drops:
        st.code("\n\n".join(drops), language="sql")

    # ===== 3. TABLE BLOAT (fast approx; live) =================================
    st.markdown("### 🧟 Table bloat — `lab_events`")
    with db.connect() as conn:
        bloat = diagnostics.table_bloat(conn, "lab_events")
        dead = diagnostics.dead_tuple_summary(conn)
    b1, b2, b3 = st.columns(3)
    b1.metric("Total size", bloat["total_size"])
    b2.metric("Dead-tuple space", f"{bloat['dead_tuple_percent']:.1f} %")
    b3.metric("Free space", f"{bloat['free_percent']:.1f} %")
    st.caption("Approximate (pgstattuple_approx) so it stays fast. Climbs under "
               "churn; VACUUM clears it.")
    st.dataframe(dead, use_container_width=True, hide_index=True)


def main() -> None:
    st.title("🐘 The Elephant That Learns — Live Observability Lab")
    st.caption(
        "Real PostgreSQL · real load · unsupervised anomaly detection + "
        "time-series forecasting + bloat/index advice, reacting in real time."
    )
    render_sidebar()
    live_view()


main()
