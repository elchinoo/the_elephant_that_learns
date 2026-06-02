"""
plots
=====

Matplotlib panel builders shared by the Streamlit dashboard and the headless
``bin/snapshot.py`` exporter. Each function returns a Figure so the caller
decides what to do with it (Streamlit renders it; snapshot saves a PNG).

We force the non-interactive Agg backend so these work on a headless box too.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # must precede pyplot import; safe for Streamlit too

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab.anomaly import AnomalyResult, attribute  # noqa: E402
from lab.forecast import ForecastResult  # noqa: E402
from lab.stats import mahalanobis_over_time  # noqa: E402


# Friendly axis labels for the metrics the dashboard can display.
METRIC_LABELS = {
    "io_read_latency_ms": "I/O read latency (ms/block)",
    "tps": "transactions / sec",
    "cache_hit_ratio": "cache hit ratio",
    "active_connections": "active connections",
    "total_connections": "total connections",
    "dead_tuple_ratio": "dead-tuple ratio",
    "blks_read_rate": "blocks read / sec",
}


def plot_metric_with_anomalies(result: AnomalyResult, column: str) -> plt.Figure:
    """Plot one metric over time, with model-flagged anomalies as red dots.

    Also shades the region the detector trained on, so the audience can see the
    "this is what I learned as normal / this is what I'm judging" split.
    """
    fig, ax = plt.subplots(figsize=(9, 3.2))
    df = result.df
    ts = pd.to_datetime(df["ts"])

    ax.plot(ts, df[column], color="#1f77b4", lw=1.3, label=METRIC_LABELS.get(column, column))

    # Shade the training window (the learned "normal").
    if result.n_train > 0 and result.n_train < len(df):
        ax.axvspan(
            ts.iloc[0], ts.iloc[result.n_train - 1],
            color="#2ca02c", alpha=0.08, label="learned 'normal'",
        )

    # Overlay flagged anomalies.
    mask = result.is_anomaly
    if mask.any():
        ax.scatter(ts[mask], df[column][mask], color="#d62728", s=36, zorder=5, label="anomaly")

    ax.set_ylabel(METRIC_LABELS.get(column, column))
    ax.set_xlabel("time")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_anomaly_score(result: AnomalyResult) -> plt.Figure:
    """Plot the continuous anomaly score over time with the decision threshold."""
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ts = pd.to_datetime(result.df["ts"])

    ax.plot(ts, result.scores, color="#ff7f0e", lw=1.2, label="anomaly score")
    # The model's decision line; anything above it is flagged.
    if result.threshold != float("inf"):
        ax.axhline(result.threshold, color="gray", ls="--", lw=1.1, label="threshold")

    mask = result.is_anomaly
    if mask.any():
        ax.scatter(ts[mask], result.scores[mask], color="#d62728", s=28, zorder=5)

    ax.set_ylabel("score")
    ax.set_xlabel("time")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_forecast(fc: ForecastResult) -> plt.Figure:
    """Plot history + Holt's-linear forecast + confidence band + breach point."""
    fig, ax = plt.subplots(figsize=(9, 3.6))

    hist_ts = pd.to_datetime(fc.history_ts).reset_index(drop=True)
    ax.plot(hist_ts, fc.history_y, color="#1f77b4", lw=1.4, label="observed")

    # Build future timestamps by stepping dt_seconds past the last observation.
    last_ts = hist_ts.iloc[-1]
    future_ts = [last_ts + pd.Timedelta(seconds=fc.dt_seconds * (h + 1)) for h in range(fc.horizon)]

    ax.plot(future_ts, fc.forecast, color="#d62728", lw=1.8, ls="--",
            label="Holt's-linear forecast")
    # The uncertainty band.
    ax.fill_between(future_ts, fc.lower, fc.upper, color="#d62728", alpha=0.15,
                    label="95% band")

    # Naive straight-line trend over the last few minutes, for comparison.
    if fc.linear_forecast is not None:
        ax.plot(future_ts, fc.linear_forecast, color="#6a3d9a", lw=1.6, ls="-.",
                label=f"linear trend (last {fc.linear_window_min:g} min)")

    # The saturation threshold and the predicted breach point.
    ax.axhline(fc.threshold, color="black", ls=":", lw=1.3, label="saturation threshold")
    if fc.breach_step is not None:
        ax.scatter(
            [future_ts[fc.breach_step]], [fc.forecast[fc.breach_step]],
            color="black", s=70, marker="X", zorder=6, label="predicted breach",
        )

    # Vertical line marking "now".
    ax.axvline(last_ts, color="gray", ls=":", lw=1.0)

    ax.set_ylabel(METRIC_LABELS.get(fc.column, fc.column))
    ax.set_xlabel("time")

    # Put the prediction in the TITLE so the chart is self-explanatory.
    if fc.breach_step is not None:
        title = (f"Forecast: {METRIC_LABELS.get(fc.column, fc.column)} — "
                 f"breaches {fc.threshold:g} in ~{fc.breach_eta_s:.0f}s")
    else:
        title = (f"Forecast: {METRIC_LABELS.get(fc.column, fc.column)} — "
                 f"no breach of {fc.threshold:g} in horizon")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ===========================================================================
# MULTIDIMENSIONAL VIEWS — see ALL dimensions at once and explain the anomaly.
# ===========================================================================
def plot_attribution(result: AnomalyResult, sample_index: int = -1) -> plt.Figure:
    """Horizontal bar chart: WHICH dimensions drove the latest anomaly.

    Each bar is a feature's deviation from learned-normal, in standard
    deviations (σ). Red bars push the score up the most. This is the "why"
    behind a 🚨 — the single most important addition for understanding.
    """
    pairs = attribute(result, sample_index)
    fig, ax = plt.subplots(figsize=(7, 3.2))

    if not pairs:
        ax.text(0.5, 0.5, "not enough data yet", ha="center", va="center")
        ax.axis("off")
        return fig

    # Keep insertion order (already sorted by |z| desc); reverse for barh so the
    # biggest driver sits at the TOP of the chart.
    names = [METRIC_LABELS.get(k, k) for k, _ in pairs][::-1]
    values = [v for _, v in pairs][::-1]
    # Colour by how extreme: |z|>=3 red (strong), >=2 orange, else grey.
    colors = [
        "#d62728" if abs(v) >= 3 else "#ff7f0e" if abs(v) >= 2 else "#9e9e9e"
        for v in values
    ]

    ax.barh(names, values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    # Reference lines at ±2σ / ±3σ so "how abnormal" is readable.
    for x in (-3, -2, 2, 3):
        ax.axvline(x, color="gray", ls=":", lw=0.7)
    ax.set_xlabel("deviation from learned normal (σ)")
    ax.set_title("Why flagged? — dimension contribution")
    fig.tight_layout()
    return fig


def plot_feature_heatmap(result: AnomalyResult) -> plt.Figure:
    """Heatmap of every feature's deviation (σ) over time — the 'fingerprint'.

    Rows = dimensions, columns = time. Colour = standardised deviation (blue
    below normal, red above). You can SEE which dimensions go hot, when, and
    whether they move together — the multidimensional correlation view that a
    single line chart can't give you.
    """
    fig, ax = plt.subplots(figsize=(9, 3.4))
    z = result.feature_z
    if z is None or len(z) == 0:
        ax.text(0.5, 0.5, "not enough data yet", ha="center", va="center")
        ax.axis("off")
        return fig

    # Transpose so features are rows and time is the x-axis.
    data = z.T
    # Symmetric colour scale centred at 0; clip to ±4σ so a single huge spike
    # doesn't wash out the rest.
    im = ax.imshow(
        data, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4, origin="lower"
    )
    ax.set_yticks(range(len(result.features)))
    ax.set_yticklabels([METRIC_LABELS.get(f, f) for f in result.features], fontsize=8)
    ax.set_xlabel("time  (oldest → newest)")
    ax.set_title("Anomaly fingerprint — deviation (σ) of every dimension over time")

    # Mark anomalous time columns with a tick along the top.
    anom_cols = np.where(result.is_anomaly)[0]
    if len(anom_cols):
        ax.scatter(anom_cols, [len(result.features) - 0.5] * len(anom_cols),
                   marker="v", color="black", s=18, clip_on=False)

    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("σ from normal")
    fig.tight_layout()
    return fig


def plot_small_multiples(result: AnomalyResult) -> plt.Figure:
    """A grid of mini time-series — every dimension at once, anomalies marked.

    Side-by-side small multiples let the eye correlate dimensions: when the
    anomaly fires, which panels jump together? Shared anomaly shading ties them.
    """
    features = result.features or []
    n = len(features)
    if n == 0 or len(result.df) == 0:
        fig, ax = plt.subplots(figsize=(9, 2))
        ax.text(0.5, 0.5, "not enough data yet", ha="center", va="center")
        ax.axis("off")
        return fig

    # Lay out roughly square: 2 columns is readable for ~6 metrics.
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 1.7 * nrows), squeeze=False)

    ts = pd.to_datetime(result.df["ts"])
    mask = result.is_anomaly

    # Plot each feature in its own little panel.
    for idx, feat in enumerate(features):
        ax = axes[idx // ncols][idx % ncols]
        ax.plot(ts, result.df[feat], color="#1f77b4", lw=1.1)
        # Mark anomalous timestamps with light red bands so they line up across
        # panels — making cross-dimension correlation obvious.
        if mask.any():
            ax.scatter(ts[mask], result.df[feat][mask], color="#d62728", s=14, zorder=5)
        ax.set_title(METRIC_LABELS.get(feat, feat), fontsize=9)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)

    # Hide any unused trailing subplot (odd feature count).
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle("All dimensions over time (anomalies in red)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_index_overkill(df: pd.DataFrame) -> plt.Figure:
    """Beginner-friendly index report: one labelled row per index.

    Instead of a log-log scatter (which assumes you read scatter plots), each
    index gets a horizontal bar whose **length = how many writes it must keep up
    with** (its maintenance cost), **coloured by the verdict** — 🔴 drop,
    🟢 keep, ⚪ review — and annotated in plain words with how often it's actually
    used. The story reads top-to-bottom: the red bars are written a lot but
    barely used, so they're pure overhead.
    """
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(df) + 1.8))
    if df is None or df.empty:
        ax.text(0.5, 0.5, "no index stats yet", ha="center", va="center")
        ax.axis("off")
        return fig

    # Worst offenders first: overkill on top, then by maintenance cost.
    work = df.sort_values(["is_overkill", "table_writes"],
                          ascending=[True, True]).reset_index(drop=True)

    def _color(row):
        if row["is_overkill"]:
            return "#d62728"                          # red — drop
        if str(row["index"]).endswith("_pkey"):
            return "#9e9e9e"                          # grey — primary key
        if str(row["verdict"]).startswith("keep"):
            return "#2ca02c"                          # green — keep (used)
        return "#9e9e9e"                              # grey — review

    labels = (work["table"] + "." + work["index"]).tolist()
    writes = work["table_writes"].tolist()
    colors = [_color(r) for _, r in work.iterrows()]
    max_w = max(writes) if writes else 1

    bars = ax.barh(labels, writes, color=colors)
    # Plain-language annotation: how often each index is actually used + verdict.
    for bar, (_, row) in zip(bars, work.iterrows()):
        used = int(row["idx_scan"])
        if row["is_overkill"]:
            tag = "DROP — write tax"
        elif str(row["index"]).endswith("_pkey"):
            tag = "keep (primary key)"
        elif str(row["verdict"]).startswith("keep"):
            tag = "keep"
        else:
            tag = "review"
        ax.text(bar.get_width() + max_w * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"used {used:,}× · {tag}", va="center", fontsize=8)

    # Colour legend (proxy handles).
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#d62728", label="drop (overkill)"),
        Patch(color="#2ca02c", label="keep (useful)"),
        Patch(color="#9e9e9e", label="primary key / review"),
    ], loc="lower right", fontsize=8)

    # Headroom on the right so the annotations don't run off the figure.
    ax.set_xlim(0, max_w * 1.75)
    ax.set_xlabel("writes the index must be kept in sync with  (its upkeep cost →)")
    ax.set_title("Are these indexes earning their keep?")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def plot_hypopg_ranking(df: pd.DataFrame) -> plt.Figure:
    """Rich index-design comparison: speedup + what each plan actually does.

    For one query, each candidate design is a bar showing **how many × faster**
    it is than the current no-index query (log scale, so a 1000× and a 200× win
    are both readable). The 🏆 winner is highlighted, and every bar is annotated
    with the **scan method** it produces and whether the plan **still needs a
    Sort** — which is what makes a composite (filter + ORDER BY) index beat a
    single-column one (it removes the sort entirely).
    """
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(df) + 1.8))
    if df is None or df.empty:
        ax.text(0.5, 0.5, "no ranking", ha="center", va="center")
        ax.axis("off")
        return fig

    work = df.copy()
    work["speedup"] = (100.0 / work["pct_of_baseline"]).round(1)
    # Worst (baseline, 1×) on top → best at the bottom.
    work = work.sort_values("speedup").reset_index(drop=True)
    best_speedup = work["speedup"].max()

    labels = work["candidate"].tolist()
    for i, (_, row) in enumerate(work.iterrows()):
        is_baseline = row["candidate"].startswith("(no index")
        is_winner = (not is_baseline) and (row["speedup"] == best_speedup)
        color = "#d62728" if is_baseline else ("#f1c40f" if is_winner else "#2ca02c")
        ax.barh(i, row["speedup"], color=color,
                edgecolor="black" if is_winner else "none",
                lw=1.6 if is_winner else 0)

        # Annotation: scan method + whether a Sort survives.
        scan = str(row.get("scan_type", "?")).replace(" Scan", "")
        sort = "needs Sort" if row.get("has_sort") else "no Sort"
        if is_baseline:
            note = f"  current (1×) — {scan}, {sort}"
        else:
            crown = "★ " if is_winner else ""  # ★ is in matplotlib's default font
            note = f"  {crown}{row['speedup']:.0f}× faster — {scan}, {sort}"
        ax.text(row["speedup"] * 1.05, i, note, va="center", fontsize=8.5,
                fontweight="bold" if is_winner else "normal")

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xscale("log")
    ax.set_xlim(0.8, best_speedup * 4)
    ax.set_xlabel("speedup vs the current no-index query (× faster, log scale)")
    ax.set_title("Which index design wins? — speedup, scan method, and sort")
    ax.grid(alpha=0.3, axis="x", which="both")
    fig.tight_layout()
    return fig


def plot_method_comparison(scored: pd.DataFrame) -> plt.Figure:
    """Grouped bars: how the THREE prioritisation methods score each candidate.

    Each candidate index gets three bars — net-benefit (#2), cluster-benefit
    (#1) and forecast-priority (#3) — each normalised to 0–100% of that method's
    own top score so they're comparable on one axis. Where the tallest bar sits
    differs by method: that's the point — the methods prioritise differently,
    and you can see *which* index each one would fix first.
    """
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(scored) + 2))
    if scored is None or scored.empty:
        ax.text(0.5, 0.5, "run Analyze first", ha="center", va="center")
        ax.axis("off")
        return fig

    labels = (scored["table"] + "." + scored["column"]).tolist()
    methods = [
        ("net-benefit (#2)", "net_benefit_ms", "#1f77b4"),
        ("cluster-benefit (#1)", "cluster_benefit_ms", "#2ca02c"),
        ("forecast (#3)", "forecast_total_ms", "#ff7f0e"),
    ]
    y = np.arange(len(labels))
    height = 0.26

    for i, (name, col, color) in enumerate(methods):
        vals = scored[col].to_numpy(dtype=float)
        top = vals.max() if vals.max() > 0 else 1.0
        norm = 100.0 * vals / top  # % of this method's best
        ax.barh(y + (i - 1) * height, norm, height=height, color=color, label=name)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("score as % of each method's top candidate (higher = fix first)")
    ax.set_title("Three ways to prioritise the same indexes — do they agree?")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def plot_before_after(applied: list[dict]) -> plt.Figure:
    """Measured before/after execution time for each index the user created.

    Persists the win even after the suggestion leaves the table: two bars per
    index (before = red seq scan, after = green index scan) with the real
    measured speedup annotated. This is the "show me the improvement" view.
    """
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(applied) + 1.8))
    if not applied:
        ax.text(0.5, 0.5, "no indexes applied yet", ha="center", va="center")
        ax.axis("off")
        return fig

    labels = [f"{a['table']}.{a['column']}" for a in applied]
    y = np.arange(len(labels))
    height = 0.36
    before = [a["before_ms"] for a in applied]
    after = [a["after_ms"] for a in applied]

    ax.barh(y + height / 2, before, height=height, color="#d62728", label="before (no index)")
    ax.barh(y - height / 2, after, height=height, color="#2ca02c", label="after (index)")

    # Annotate the measured speedup on each pair.
    for i, a in enumerate(applied):
        spd = a["before_ms"] / a["after_ms"] if a["after_ms"] > 0 else float("inf")
        ax.text(max(a["before_ms"], a["after_ms"]) * 1.02, y[i],
                f"  {spd:.0f}× faster  ({a['before_ms']:.1f} → {a['after_ms']:.1f} ms)",
                va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("measured query execution time (ms) — EXPLAIN ANALYZE")
    ax.set_title("Measured improvement after creating the index")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, max(before) * 1.5 if before else 1)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


# ===========================================================================
# STATISTICS VIEWS — show where each value sits relative to its distribution.
# ===========================================================================
def plot_control_chart(
    df: pd.DataFrame, column: str, n_train: int = 0, baseline: str = "window"
) -> plt.Figure:
    """Values as POINTS over time against mean ±1σ/±2σ/±3σ bands (an SPC chart).

    The most direct way to see "how does each reading compare to the spread?".

    ``baseline`` controls what the mean/σ are computed from:

      * ``"window"`` (default) — the SIMPLE standard deviation over the whole
        current window. This is the plain, no-ML statistical view: compute mean
        and σ of everything on screen and see which points stick out. It's also
        what a naive "alert at mean ± 3σ" monitor would do.
      * ``"train"`` — the learned-normal slice (first ``n_train`` samples) the
        anomaly detector trained on, so the bands represent NORMAL specifically.

    Points are coloured by how many σ they sit from the mean (≤2σ blue,
    2–3σ orange, >3σ red), and the computed mean/σ are printed on the chart so
    the number is explicit.
    """
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = df[column].to_numpy(dtype=float)
    ts = pd.to_datetime(df["ts"])

    # Choose the baseline slice and compute the SIMPLE mean and standard
    # deviation over it. (np.std is the plain population σ — exactly the
    # "standard deviation calculated on the window".)
    if baseline == "train" and 0 < n_train <= len(x):
        base = x[:n_train]
        base_label = f"learned-normal mean (first {n_train} samples)"
    else:
        base = x
        base_label = "window mean"
    mean = float(base.mean())
    std = float(base.std()) or 1e-9

    # Mean line + shaded σ bands (±1/±2/±3), lightest at the edges.
    ax.axhline(mean, color="#2ca02c", lw=1.3, label=base_label)
    for k, alpha in ((1, 0.18), (2, 0.10), (3, 0.05)):
        ax.axhspan(mean - k * std, mean + k * std, color="#2ca02c", alpha=alpha)
    ax.axhline(mean + 2 * std, color="#ff7f0e", ls=":", lw=0.9, label="±2σ")
    ax.axhline(mean - 2 * std, color="#ff7f0e", ls=":", lw=0.9)
    ax.axhline(mean + 3 * std, color="gray", ls="--", lw=0.9, label="±3σ")
    ax.axhline(mean - 3 * std, color="gray", ls="--", lw=0.9)

    # The readings as points; colour by how many σ out they are.
    z = (x - mean) / std
    band1 = np.abs(z) <= 2                       # within ±2σ
    band2 = (np.abs(z) > 2) & (np.abs(z) <= 3)   # 2–3σ
    band3 = np.abs(z) > 3                        # beyond ±3σ
    ax.plot(ts, x, color="#1f77b4", lw=0.6, alpha=0.35, zorder=1)
    ax.scatter(ts[band1], x[band1], s=14, color="#1f77b4", zorder=3, label="within ±2σ")
    if band2.any():
        ax.scatter(ts[band2], x[band2], s=30, color="#ff7f0e", zorder=4, label="2–3σ")
    if band3.any():
        ax.scatter(ts[band3], x[band3], s=44, color="#d62728",
                   edgecolor="black", lw=0.5, zorder=5, label="beyond ±3σ")

    # Print the actual numbers so the σ is explicit, not just implied by bands.
    ax.text(
        0.99, 0.97, f"mean = {mean:.3g}\nσ (window) = {std:.3g}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8),
    )

    title_kind = "learned normal" if baseline == "train" else "simple window σ"
    ax.set_ylabel(METRIC_LABELS.get(column, column))
    ax.set_xlabel("time")
    ax.set_title(f"{METRIC_LABELS.get(column, column)} — {title_kind}, points vs ±σ")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_distribution(df: pd.DataFrame, column: str) -> plt.Figure:
    """Histogram of a metric with mean, median, ±σ, and the LATEST value marked.

    Lets you see the distribution's shape (symmetric? skewed? bimodal?) and
    exactly where the current reading falls within it. The mean-vs-median gap is
    a quick read on skew; the latest-value marker connects it to 'right now'.
    """
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = df[column].to_numpy(dtype=float)
    mean = float(np.mean(x))
    median = float(np.median(x))
    std = float(np.std(x))
    latest = float(x[-1])

    ax.hist(x, bins=min(40, max(8, len(x) // 5)), color="#9ecae1",
            edgecolor="white", alpha=0.9)

    # Reference lines: mean (solid green), median (dashed), ±1σ, and latest.
    ax.axvline(mean, color="#2ca02c", lw=1.6, label=f"mean {mean:.2f}")
    ax.axvline(median, color="#2ca02c", ls="--", lw=1.3, label=f"median {median:.2f}")
    for k in (1, 2):
        ax.axvline(mean + k * std, color="gray", ls=":", lw=0.8)
        ax.axvline(mean - k * std, color="gray", ls=":", lw=0.8)
    ax.axvline(latest, color="#d62728", lw=2.0, label=f"latest {latest:.2f}")

    ax.set_xlabel(METRIC_LABELS.get(column, column))
    ax.set_ylabel("count")
    ax.set_title(f"Distribution — {METRIC_LABELS.get(column, column)}")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_mahalanobis(df: pd.DataFrame, n_train: int) -> plt.Figure:
    """Multivariate distance-from-normal over time, with a chi-square threshold.

    Mahalanobis distance collapses ALL dimensions (accounting for their
    correlations) into one 'how abnormal is the whole system?' number. The
    dashed line is the principled chi-square cutoff; points above it are
    multivariate outliers. This is the single best one-line explanation of why
    multivariate detection beats watching each metric on its own.
    """
    fig, ax = plt.subplots(figsize=(9, 3.0))
    ts = pd.to_datetime(df["ts"])
    distances, threshold = mahalanobis_over_time(df, n_train=n_train)

    ax.plot(ts, distances, color="#6a3d9a", lw=1.2, label="Mahalanobis distance")
    ax.axhline(threshold, color="gray", ls="--", lw=1.1,
               label=f"99% threshold ({threshold:.1f})")
    over = distances > threshold
    if over.any():
        ax.scatter(ts[over], distances[over], color="#d62728", s=22, zorder=5)

    ax.set_ylabel("distance from normal")
    ax.set_xlabel("time")
    ax.set_title("Multivariate abnormality — Mahalanobis distance (all dimensions)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
