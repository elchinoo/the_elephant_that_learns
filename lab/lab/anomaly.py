"""
anomaly
=======

Unsupervised anomaly detection over the live metrics, with an Isolation Forest.

The idea: instead of hand-setting thresholds for every
metric, we let the model LEARN the shape of "normal" from recent history and
flag states that don't fit. Isolation Forest does this by building random split
trees: a point that takes only a few random cuts to isolate is rare and
different -> anomalous; a point buried in the dense normal region needs many
cuts -> normal.

How it "learns" and "adapts" in the lab
---------------------------------------
Each time the dashboard refreshes it calls :func:`detect` on the most recent
window of samples. We fit the forest on the EARLIER part of that window (the
recently-observed "normal") and score the whole window. Because the window
slides forward with time, the notion of "normal" is continuously re-learned —
so after you fix a problem (e.g. run VACUUM) and the metrics settle into a new
steady state, the detector adapts and stops firing. That live re-fitting is the
"adapts" from our story.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import psycopg
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from lab.config import CONFIG
from lab.features import FEATURE_COLUMNS


# A plain-language explanation of how the anomaly score is computed, shown in
# the dashboard (and reused in docs) so the number is never a black box.
SCORE_EXPLANATION = """\
**How the anomaly score is computed**

1. **Gather the dimensions.** Each sample is a vector of the metrics
   (`io_read_latency_ms`, `tps`, `cache_hit_ratio`, `active_connections`,
   `dead_tuple_ratio`, `blks_read_rate`).

2. **Standardise against learned-normal.** We take the mean and standard
   deviation of the *training slice* (the earlier part of the window) and
   convert every value to a **z-score** — how many σ it sits from normal. So all
   metrics become comparable, and we clip to ±10σ so one near-constant metric
   can't blow up. (This z is exactly what the "why flagged?" bars show.)

3. **Isolate with random trees (Isolation Forest).** The model builds 200 trees,
   each splitting the data on random features at random values. *Anomalies are
   few and different*, so a random cut isolates them in **few splits** (a short
   path from the root); normal points sit in the dense crowd and need **many
   splits**. The score is based on the *average path length* needed to isolate
   the point across all trees — short path ⇒ high anomaly score.

4. **Normalise & flag.** scikit-learn maps that to `score_samples` where *higher
   = more normal*; we **negate** it so **higher = more anomalous**. A point is
   flagged when its score passes the model's threshold, derived from the
   `contamination` setting (the expected anomaly fraction).

**Why this beats a fixed σ threshold:** a plain "alert at mean ± 3σ" looks at one
metric at a time and assumes a bell curve. The forest learns the *joint* shape of
normal across all dimensions at once — so it catches a combination that's weird
(e.g. high latency while load is low) even when no single metric is past 3σ.\
"""


@dataclass
class AnomalyResult:
    """Per-row anomaly scores/flags aligned to the input DataFrame's rows."""

    df: pd.DataFrame         # the input window (with ts + features), reset index
    scores: np.ndarray       # higher = more anomalous (negated sklearn score)
    is_anomaly: np.ndarray   # boolean flag per row
    threshold: float         # score above which a row is flagged
    n_train: int             # how many rows were used to learn "normal"
    # feature_z[i, j] = how many standard deviations feature j of sample i sits
    # from the LEARNED-NORMAL mean. This is what lets us say *which* dimension
    # drove an anomaly, and powers the heatmap. Shape: (n_rows, n_features).
    feature_z: np.ndarray = None  # type: ignore[assignment]
    features: list[str] = None    # type: ignore[assignment]


def load_recent(conn: psycopg.Connection, limit: int | None = None) -> pd.DataFrame:
    """Fetch the most recent ``limit`` metric rows as a time-ordered DataFrame."""
    limit = limit or CONFIG.anomaly_window
    # Pull newest-first with LIMIT, then flip to chronological order for plotting.
    sql = (
        "SELECT ts, " + ", ".join(FEATURE_COLUMNS) + ", total_connections "
        "FROM lab_metrics ORDER BY ts DESC LIMIT %s"
    )
    with conn.cursor() as cur:
        cur.execute(sql, (limit,))
        rows = cur.fetchall()
        cols = [d.name for d in cur.description]
    df = pd.DataFrame(rows, columns=cols).iloc[::-1].reset_index(drop=True)
    # Everything arrives as float/Decimal; coerce features to float for sklearn.
    for col in FEATURE_COLUMNS:
        df[col] = df[col].astype(float)
    return df


def fit_detector(
    df: pd.DataFrame,
    train_fraction: float = 0.6,
    contamination: float | None = None,
) -> dict | None:
    """Learn a "normal" baseline from a window and return a reusable bundle.

    The bundle (scaler + Isolation Forest + threshold) is small and picklable,
    so it can be **pinned** by the dashboard ("freeze normal") and reused to
    score later windows without re-learning — letting students compare a model
    that keeps adapting against one whose baseline is held fixed.

    Returns ``None`` if there isn't enough history yet to learn from.
    """
    contamination = (contamination if contamination is not None
                     else CONFIG.anomaly_contamination)
    n = len(df)
    if n < 20:
        return None

    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    # Standardise so a metric in the thousands (blks_read_rate) doesn't drown a
    # metric in single digits. Fit the scaler on the training slice only.
    n_train = max(15, int(train_fraction * n))
    scaler = StandardScaler().fit(X[:n_train])
    # CLIP to ±10σ: a feature that's near-constant in training has a tiny std,
    # so a later change would divide by ~0 and yield absurd z-scores. Past 10σ
    # is already "maximally abnormal".
    X_train = np.clip(scaler.transform(X[:n_train]), -10.0, 10.0)

    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=42)
    model.fit(X_train)
    return {
        "scaler": scaler,
        "model": model,
        "threshold": float(-model.offset_),
        "features": list(FEATURE_COLUMNS),
        "n_train": n_train,
    }


def score(df: pd.DataFrame, bundle: dict, mark_train: bool = False) -> AnomalyResult:
    """Score a window against an already-learned ``bundle`` (no re-learning).

    ``mark_train`` shades the bundle's training region on the chart — set when
    the bundle was just fit on THIS window (rolling mode), left off when scoring
    a later window against a frozen baseline.
    """
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    # Transform with the bundle's scaler -> z-scores vs the LEARNED normal.
    X_scaled = np.clip(bundle["scaler"].transform(X), -10.0, 10.0)
    scores = -bundle["model"].score_samples(X_scaled)
    threshold = bundle["threshold"]
    return AnomalyResult(
        df=df.reset_index(drop=True),
        scores=scores,
        is_anomaly=scores > threshold,
        threshold=threshold,
        n_train=bundle["n_train"] if mark_train else 0,
        feature_z=X_scaled,
        features=list(FEATURE_COLUMNS),
    )


def detect(
    df: pd.DataFrame,
    train_fraction: float = 0.6,
    contamination: float | None = None,
) -> AnomalyResult:
    """Rolling mode: learn from the early part of the window, score it all.

    Re-fits every call, so the notion of "normal" tracks the recent past — the
    model *adapts*. (To hold the baseline fixed instead, fit once with
    :func:`fit_detector` and reuse it via :func:`score`.)
    """
    bundle = fit_detector(df, train_fraction, contamination)
    if bundle is None:
        n = len(df)
        return AnomalyResult(
            df=df.reset_index(drop=True),
            scores=np.zeros(n),
            is_anomaly=np.zeros(n, dtype=bool),
            threshold=float("inf"),
            n_train=0,
            feature_z=np.zeros((n, len(FEATURE_COLUMNS))),
            features=list(FEATURE_COLUMNS),
        )
    return score(df, bundle, mark_train=True)


def attribute(result: AnomalyResult, sample_index: int = -1) -> list[tuple[str, float]]:
    """Explain WHICH dimensions drove the anomaly for one sample.

    Isolation Forest gives a single score, not a per-feature breakdown. But the
    standardised features ARE interpretable: a value of +4 means "4 standard
    deviations above what the model learned as normal". So we rank the sample's
    features by how far they deviate. This is the "why" behind the alert — the
    thing the old dashboard was missing.

    Returns a list of ``(feature_name, signed_z_score)`` sorted by absolute
    deviation, most-responsible dimension first.
    """
    if result.feature_z is None or len(result.df) == 0:
        return []
    # Resolve a negative index (e.g. -1 = latest) to a real row position.
    i = sample_index if sample_index >= 0 else len(result.df) + sample_index
    z_row = result.feature_z[i]
    pairs = list(zip(result.features, (float(v) for v in z_row)))
    # Sort by magnitude of deviation, largest first.
    pairs.sort(key=lambda kv: abs(kv[1]), reverse=True)
    return pairs


def latest_verdict(result: AnomalyResult) -> dict:
    """Summarise the most recent sample: is the database anomalous right now?

    Returns a small dict the dashboard renders as a status banner.
    """
    if len(result.df) == 0:
        return {"anomalous": False, "score": 0.0, "ts": None, "drivers": []}
    i = len(result.df) - 1  # last (most recent) row
    # The top deviating dimensions — so the banner can name the culprit, not
    # just say "something is wrong".
    drivers = attribute(result, i)[:3]
    return {
        "anomalous": bool(result.is_anomaly[i]),
        "score": float(result.scores[i]),
        "threshold": result.threshold,
        "ts": result.df["ts"].iloc[i],
        "drivers": drivers,
    }
