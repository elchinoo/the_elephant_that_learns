"""
stats
=====

Statistical descriptions of the live metrics — the "what does the data actually
look like?" layer beneath the ML. These power the Statistics tab and, more
importantly, EXPLAIN how the anomaly detector reasons: it standardises each
metric (subtract mean, divide by σ) and treats points far from the centre as
suspicious. To trust that, you need to see the distribution and the spread.

We deliberately include several *uncommon-but-useful* statistics that make the
patterns legible to a technical audience:

  * **MAD** (Median Absolute Deviation) — a ROBUST measure of spread. Unlike σ,
    one wild outlier barely moves it, so comparing σ vs MAD reveals how much the
    tail is inflating the "normal" band. Big gap ⇒ heavy tails / outliers.
  * **CV** (Coefficient of Variation = σ/mean) — spread RELATIVE to level, so
    you can compare the variability of metrics on totally different scales
    (latency in ms vs connections as counts).
  * **skewness** — distribution asymmetry. Most DB metrics are right-skewed
    (latency, block reads); this is WHY a raw σ-band over/under-shoots and why
    log transforms help. Seeing skew explains the modelling choices.
  * **p95 / p99** — tail percentiles. The DBA's real SLO lives in the tail, not
    the mean. "Mean latency fine, p99 awful" is the classic story.
  * **z-score of the latest value** — exactly the number the detector sees per
    dimension after standardising. Ties the stats straight back to the model.

And the multivariate one:

  * **Mahalanobis distance** — the multivariate generalisation of the z-score.
    It measures how far a *whole multidimensional sample* sits from normal while
    ACCOUNTING FOR CORRELATIONS between metrics. Two metrics that always move
    together aren't surprising when they both rise; Mahalanobis knows that,
    whereas summing per-metric z-scores would double-count. It's the cleanest
    one-number "how abnormal is the system right now?" and a great way to show
    why multivariate detection beats per-metric thresholds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from lab.features import FEATURE_COLUMNS


def _mad(values: np.ndarray) -> float:
    """Median Absolute Deviation, scaled to be comparable to σ for normal data.

    MAD = median(|x - median(x)|). The ×1.4826 factor makes it equal to the
    standard deviation when the data really is Gaussian, so σ-vs-MAD is a fair
    comparison.
    """
    med = np.median(values)
    return float(1.4826 * np.median(np.abs(values - med)))


def summary_table(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """One row per metric with central tendency, spread, shape, tails, and z.

    The latest sample's z-score column connects each metric directly to what the
    detector is reacting to right now.
    """
    features = features or FEATURE_COLUMNS
    rows = []
    for col in features:
        x = df[col].to_numpy(dtype=float)
        mean = float(np.mean(x))
        std = float(np.std(x))
        median = float(np.median(x))
        mad = _mad(x)
        latest = float(x[-1])
        # z-score of the latest value (guard a zero-variance constant metric).
        z = (latest - mean) / std if std > 0 else 0.0
        rows.append({
            "metric": col,
            "mean": round(mean, 3),
            "median": round(median, 3),
            "std (σ)": round(std, 3),
            "MAD (robust σ)": round(mad, 3),
            "CV (σ/mean)": round(std / mean, 3) if mean else float("nan"),
            "skew": round(_skew(x), 2),
            "p95": round(float(np.percentile(x, 95)), 3),
            "p99": round(float(np.percentile(x, 99)), 3),
            "latest": round(latest, 3),
            "latest z": round(z, 2),
        })
    return pd.DataFrame(rows)


def _skew(x: np.ndarray) -> float:
    """Sample skewness (third standardised moment). 0 = symmetric, >0 = right tail."""
    n = len(x)
    if n < 3:
        return 0.0
    m = np.mean(x)
    s = np.std(x)
    if s == 0:
        return 0.0
    return float(np.mean(((x - m) / s) ** 3))


def mahalanobis_over_time(
    df: pd.DataFrame,
    n_train: int,
    features: list[str] | None = None,
    confidence: float = 0.99,
) -> tuple[np.ndarray, float]:
    """Mahalanobis distance of every sample from the learned-normal centre.

    We estimate the mean and covariance from the first ``n_train`` samples (the
    same "learned normal" the detector uses), then measure each sample's
    distance accounting for how the metrics co-vary.

    Returns
    -------
    distances : np.ndarray
        One Mahalanobis distance per row of ``df``.
    threshold : float
        The distance beyond which a point is anomalous at ``confidence``. Under
        a multivariate-normal "normal", squared Mahalanobis distance follows a
        chi-square with (n_features) degrees of freedom — so the threshold is
        sqrt(chi2.ppf(confidence, dof)). A principled cutoff, not a guess.
    """
    features = features or FEATURE_COLUMNS
    X = df[features].to_numpy(dtype=float)
    k = X.shape[1]

    # Guard: need enough training rows to estimate a covariance.
    n_train = max(k + 2, min(n_train, len(X)))
    train = X[:n_train]

    mean = train.mean(axis=0)
    # rowvar=False: each column is a variable. Add a tiny ridge to the diagonal
    # so the covariance is invertible even if two metrics are near-collinear.
    cov = np.cov(train, rowvar=False) + np.eye(k) * 1e-6
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        # Fall back to the pseudo-inverse if the matrix is still singular.
        inv_cov = np.linalg.pinv(cov)

    # Vectorised Mahalanobis: for each row d^2 = (x-μ) Σ⁻¹ (x-μ)ᵀ.
    delta = X - mean
    d2 = np.einsum("ij,jk,ik->i", delta, inv_cov, delta)
    distances = np.sqrt(np.clip(d2, 0, None))

    threshold = float(np.sqrt(chi2.ppf(confidence, df=k)))
    return distances, threshold
