"""
snapshot — render the current ML view to PNGs (headless, no browser needed).

    python bin/snapshot.py [metric_for_forecast]

Runs the SAME pipeline the dashboard uses (load recent metrics -> Isolation
Forest -> Holt forecast) and writes PNGs to output/. Use it to grab slide
images, or to verify the pipeline end-to-end without Streamlit.
"""

import os
import sys

import _bootstrap_path  # noqa: F401

from lab import anomaly, db, diagnostics, index_advisor, plots, stats
from lab.config import CONFIG
from lab.forecast import forecast_series


# Default metric to forecast, and the saturation threshold to predict crossing.
# Connections alarm at 75% of max_connections (the realistic pressure line).
_CONN_ALERT = round(0.75 * CONFIG.max_connections)
_FORECAST_TARGETS = {
    "total_connections": float(_CONN_ALERT),
    "dead_tuple_ratio": 0.30,
    "io_read_latency_ms": 5.0,
    "active_connections": float(_CONN_ALERT),
}


def main(argv: list[str]) -> None:
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
    os.makedirs(out_dir, exist_ok=True)

    # Which metric to forecast (default: connections toward the ceiling).
    metric = argv[0] if argv else "total_connections"
    threshold = _FORECAST_TARGETS.get(metric, float(CONFIG.max_connections))

    with db.connect() as conn:
        df = anomaly.load_recent(conn)

    if len(df) < 5:
        print(f"snapshot: only {len(df)} samples so far — run the collector longer.")
        return

    # --- Unsupervised: anomaly detection + attribution -------------------
    result = anomaly.detect(df)
    verdict = anomaly.latest_verdict(result)
    drivers = ", ".join(f"{k} ({v:+.1f}σ)" for k, v in verdict["drivers"])
    print(f"snapshot: {len(df)} samples; latest anomalous = {verdict['anomalous']} "
          f"(score {verdict['score']:.3f}); top drivers: {drivers or '—'}")

    # Multidimensional views — the heart of this update.
    plots.plot_attribution(result).savefig(
        os.path.join(out_dir, "anomaly_attribution.png"), dpi=120)
    plots.plot_feature_heatmap(result).savefig(
        os.path.join(out_dir, "anomaly_heatmap.png"), dpi=120)
    plots.plot_small_multiples(result).savefig(
        os.path.join(out_dir, "anomaly_small_multiples.png"), dpi=120)
    plots.plot_anomaly_score(result).savefig(
        os.path.join(out_dir, "anomaly_score.png"), dpi=120)

    # Statistics views — distribution, control chart (points vs mean±σ),
    # and the multivariate Mahalanobis distance.
    stat_metric = "io_read_latency_ms"
    plots.plot_control_chart(result.df, stat_metric, baseline="window").savefig(
        os.path.join(out_dir, "stats_control_chart.png"), dpi=120)
    plots.plot_distribution(result.df, stat_metric).savefig(
        os.path.join(out_dir, "stats_distribution.png"), dpi=120)
    plots.plot_mahalanobis(result.df, n_train=result.n_train).savefig(
        os.path.join(out_dir, "stats_mahalanobis.png"), dpi=120)
    print("snapshot: summary statistics ->")
    print(stats.summary_table(result.df).to_string(index=False))

    # --- Time-series: saturation forecast --------------------------------
    fc = forecast_series(df, column=metric, threshold=threshold)
    if fc.breach_eta_s is not None:
        print(f"snapshot: FORECAST {metric} breaches {threshold:g} in "
              f"~{fc.breach_eta_s:.0f}s (earliest ~{fc.earliest_eta_s:.0f}s)")
    else:
        print(f"snapshot: FORECAST {metric} not predicted to breach {threshold:g} "
              f"within the {fc.horizon}-step horizon.")
    plots.plot_forecast(fc).savefig(os.path.join(out_dir, "forecast.png"), dpi=120)

    # --- Bloat + Index Overkill ------------------------------------------
    with db.connect() as conn:
        bloat = diagnostics.table_bloat(conn, "lab_events")
        idx = index_advisor.analyze(conn)
    print(f"snapshot: lab_events bloat = {bloat['dead_tuple_percent']:.1f}% dead, "
          f"{bloat['free_percent']:.1f}% free ({bloat['total_size']})")
    n_overkill = int(idx["is_overkill"].sum()) if not idx.empty else 0
    print(f"snapshot: index overkill candidates = {n_overkill}")
    plots.plot_index_overkill(idx).savefig(
        os.path.join(out_dir, "index_overkill.png"), dpi=120)

    # Missing-index suggestions (planner-verified) — the new advisor.
    with db.connect() as conn:
        missing = index_advisor.suggest_missing_indexes(conn)
    if missing.empty:
        print("snapshot: missing-index suggestions = none")
    else:
        # Score with the three ML methods and show how they rank the same set.
        with db.connect() as conn:
            scored = index_advisor.score_suggestions(conn, missing)
        print("snapshot: missing-index suggestions (3-method scores) ->")
        print(scored[["table", "column", "savings_pct", "net_benefit_ms",
                      "cluster", "cluster_benefit_ms", "forecast_total_ms",
                      "rank_net", "rank_cluster", "rank_fcst"]].to_string(index=False))
        plots.plot_method_comparison(scored).savefig(
            os.path.join(out_dir, "index_method_comparison.png"), dpi=120)
        # HypoPG ranking of candidate designs for a high-impact query
        # (preferring one with an ORDER BY so the composite shows up).
        top = index_advisor.pick_query_for_ranking(missing)
        ranking = index_advisor.rank_query_indexes(
            top["full_query"], top["table"], top["filter_cols"], top["order_cols"])
        print("\nsnapshot: HypoPG candidate ranking (top query) ->")
        print(ranking[["rank", "candidate", "est_cost",
                       "pct_of_baseline", "improvement_pct", "used"]].to_string(index=False))
        plots.plot_hypopg_ranking(ranking).savefig(
            os.path.join(out_dir, "hypopg_ranking.png"), dpi=120)

    print(f"snapshot: wrote anomaly_attribution/heatmap/small_multiples/score, "
          f"forecast, index_overkill PNGs to {out_dir}/")


if __name__ == "__main__":
    main(sys.argv[1:])
