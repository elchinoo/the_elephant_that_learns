"""
forecast
========

Time-series forecasting to PREDICT saturation before it happens (talk Sec. IV).

We use **Holt's linear method** (double exponential smoothing): a classic,
transparent time-series technique that tracks two things as new samples arrive —
a smoothed *level* (where the metric is now) and a smoothed *trend* (how fast
it's moving). The forecast is simply "current level + h steps of the current
trend". It is cheap, needs no training pipeline, updates instantly, and is easy
to explain on stage — exactly the properties a DBA wants from a 3 AM alert.

Why this and not Prophet/LSTM here? For a live ramp toward a ceiling (e.g.
connections climbing toward max_connections), the dominant signal is the trend,
and Holt's method captures it with two interpretable parameters. Prophet/SARIMA
add value when strong multi-seasonality matters; an LSTM when dynamics are
non-linear. Those are the production upgrade path — noted in the README.

The headline output is **time-to-breach**: given a saturation threshold (the
connection ceiling, a dead-tuple budget, a latency SLO), when will the metric
cross it? That is the number that buys the DBA lead time to act.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lab.config import CONFIG

# Minutes of recent history the naive linear-trend comparison line is fit on.
_LINEAR_WINDOW_MIN = 5.0


@dataclass
class ForecastResult:
    """A forecast plus the saturation prediction derived from it."""

    history_ts: pd.Series     # timestamps of the observed history
    history_y: np.ndarray     # observed values
    horizon: int              # number of steps forecast
    forecast: np.ndarray      # central forecast, one value per future step
    lower: np.ndarray         # lower edge of the confidence band
    upper: np.ndarray         # upper edge of the confidence band
    column: str               # which metric was forecast
    threshold: float          # the saturation threshold
    dt_seconds: float         # seconds per step (for ETA conversion)
    breach_step: int | None   # central forecast step that crosses threshold
    breach_eta_s: float | None    # central time-to-breach in seconds
    earliest_eta_s: float | None  # earliest plausible breach (upper band)
    # A SIMPLE plain-linear-regression trend over the last few minutes, shown
    # alongside the Holt's forecast so you can compare a naive straight-line fit
    # against the adaptive method. One value per future step (or None).
    linear_forecast: np.ndarray | None = None
    linear_window_min: float = 5.0  # how many minutes the linear fit used


def _holt_linear(y: np.ndarray, alpha: float, beta: float) -> tuple[float, float, np.ndarray]:
    """Run Holt's linear smoothing over ``y``.

    Returns the final level, the final trend, and the array of one-step-ahead
    fitted values (used to estimate residual noise for the confidence band).
    """
    # Initialise: level = first observation, trend = first observed step.
    level = float(y[0])
    trend = float(y[1] - y[0]) if len(y) > 1 else 0.0

    fitted = np.empty(len(y))
    fitted[0] = level

    # Walk the series, updating level and trend with each new observation.
    for t in range(1, len(y)):
        # One-step-ahead forecast made BEFORE seeing y[t] (for honest residuals).
        fitted[t] = level + trend
        prev_level = level
        # Level: blend the new observation with the previous level+trend.
        level = alpha * y[t] + (1 - alpha) * (prev_level + trend)
        # Trend: blend the change in level with the previous trend.
        trend = beta * (level - prev_level) + (1 - beta) * trend

    return level, trend, fitted


def _fit_params(y: np.ndarray) -> tuple[float, float]:
    """Pick (alpha, beta) by minimising one-step-ahead error over a small grid.

    A tiny grid search keeps the method honest (it adapts to how noisy/trendy
    the series is) without the weight of a full optimiser.
    """
    best = (0.3, 0.1)
    best_sse = np.inf
    # Coarse grid is plenty for a 2-parameter smoother.
    for alpha in (0.1, 0.3, 0.5, 0.7, 0.9):
        for beta in (0.05, 0.1, 0.2, 0.4):
            _, _, fitted = _holt_linear(y, alpha, beta)
            # Skip the first point (it's just the seed, not a real forecast).
            sse = float(np.sum((y[1:] - fitted[1:]) ** 2))
            if sse < best_sse:
                best_sse = sse
                best = (alpha, beta)
    return best


def forecast_series(
    df: pd.DataFrame,
    column: str,
    threshold: float,
    horizon: int | None = None,
    window: int | None = None,
) -> ForecastResult:
    """Forecast ``column`` forward and estimate when it breaches ``threshold``.

    Parameters
    ----------
    df:
        Metrics DataFrame with a ``ts`` column and the metric ``column``.
    column:
        Which metric to forecast (e.g. ``"total_connections"``).
    threshold:
        The saturation level we want to predict the crossing of.
    horizon / window:
        Steps to project ahead / recent steps to fit on (default from config).
    """
    horizon = horizon or CONFIG.forecast_horizon
    window = window or CONFIG.forecast_window

    # Holt fits on the most recent `window` samples — recent trend is what
    # matters and keeps it responsive.
    recent = df.tail(window).reset_index(drop=True)
    y = recent[column].to_numpy(dtype=float)
    ts = recent["ts"]

    # For the CHART, show a longer slice of observed history (about the same
    # span as the linear-trend window) so the earlier ramp that the naive
    # linear line is extrapolating is actually visible next to the flatter,
    # recent-weighted Holt line.

    # Infer seconds-per-step from the timestamps (fall back to the configured
    # interval if we can't), so ETAs are in real wall-clock time.
    if len(ts) >= 2:
        deltas = pd.to_datetime(ts).diff().dropna().dt.total_seconds()
        dt_seconds = float(deltas.median()) if len(deltas) else CONFIG.collect_interval_s
    else:
        dt_seconds = CONFIG.collect_interval_s

    # Longer slice for the chart's "observed" line (~the linear-trend span).
    plot_n = max(window, int(_LINEAR_WINDOW_MIN * 60 / max(dt_seconds, 0.1)))
    plot = df.tail(plot_n).reset_index(drop=True)
    plot_ts, plot_y = plot["ts"], plot[column].to_numpy(dtype=float)

    # With too little history, return a flat "no trend" forecast.
    if len(y) < 5:
        flat = np.full(horizon, y[-1] if len(y) else 0.0)
        return ForecastResult(
            history_ts=plot_ts, history_y=plot_y, horizon=horizon,
            forecast=flat, lower=flat, upper=flat,
            column=column, threshold=threshold, dt_seconds=dt_seconds,
            breach_step=None, breach_eta_s=None, earliest_eta_s=None,
        )

    # Fit Holt's method and read off the final level + trend.
    alpha, beta = _fit_params(y)
    level, trend, fitted = _holt_linear(y, alpha, beta)

    # Central forecast: level + h*trend for h = 1..horizon.
    steps = np.arange(1, horizon + 1)
    forecast = level + steps * trend

    # Confidence band from one-step residual noise, widening with the square
    # root of the horizon (uncertainty compounds the further out you look).
    resid_std = float(np.std(y[1:] - fitted[1:])) if len(y) > 2 else 0.0
    band = 1.96 * resid_std * np.sqrt(steps)
    lower = forecast - band
    upper = forecast + band

    # Time-to-breach: first future step where the forecast crosses the
    # threshold (rising). We also report the EARLIEST plausible breach using the
    # upper band — the cautious number a DBA would plan around.
    breach_step, breach_eta_s, earliest_eta_s = _time_to_breach(
        forecast, upper, threshold, level, dt_seconds
    )

    # A naive straight-line trend over the last few minutes, for comparison.
    linear = _linear_window_forecast(df, column, dt_seconds, horizon,
                                     _LINEAR_WINDOW_MIN)

    return ForecastResult(
        history_ts=plot_ts, history_y=plot_y, horizon=horizon,
        forecast=forecast, lower=lower, upper=upper,
        column=column, threshold=threshold, dt_seconds=dt_seconds,
        breach_step=breach_step, breach_eta_s=breach_eta_s,
        earliest_eta_s=earliest_eta_s,
        linear_forecast=linear, linear_window_min=_LINEAR_WINDOW_MIN,
    )


def _linear_window_forecast(df: pd.DataFrame, column: str, dt_seconds: float,
                            horizon: int, window_min: float) -> np.ndarray | None:
    """Naive least-squares straight line over the last ``window_min`` minutes.

    Projects that line forward over the same horizon as the Holt forecast. This
    is the simple "fit a line to the recent past and extend it" baseline — handy
    to contrast with Holt's method, which weights recent points more heavily and
    so reacts faster to a changing trend.
    """
    ts = pd.to_datetime(df["ts"])
    cutoff = ts.iloc[-1] - pd.Timedelta(minutes=window_min)
    mask = (ts >= cutoff).to_numpy()
    y = df[column].to_numpy(dtype=float)[mask]
    if len(y) < 3:
        return None
    # Seconds since the start of the window — keeps the fit well-conditioned.
    t = (ts[mask] - ts[mask].iloc[0]).dt.total_seconds().to_numpy()
    slope, intercept = np.polyfit(t, y, 1)
    steps = np.arange(1, horizon + 1)
    return intercept + slope * (t[-1] + steps * dt_seconds)


def _time_to_breach(
    forecast: np.ndarray,
    upper: np.ndarray,
    threshold: float,
    current_level: float,
    dt_seconds: float,
) -> tuple[int | None, float | None, float | None]:
    """Find the first step the (central / upper) forecast crosses threshold.

    Only meaningful for a metric RISING toward a ceiling, which is the case for
    every saturation scenario in this lab (connections, dead tuples, latency).
    """
    # If we're already at/over the threshold, the breach is "now".
    if current_level >= threshold:
        return 0, 0.0, 0.0

    # np.argmax on a boolean array returns the index of the first True (or 0 if
    # none are True) — so we must also check that a crossing actually exists.
    central_hits = forecast >= threshold
    upper_hits = upper >= threshold

    breach_step = int(np.argmax(central_hits)) if central_hits.any() else None
    earliest_step = int(np.argmax(upper_hits)) if upper_hits.any() else None

    # Convert step indices (0-based into the horizon) to seconds. +1 because
    # step 0 of the array is one interval into the future.
    breach_eta_s = (breach_step + 1) * dt_seconds if breach_step is not None else None
    earliest_eta_s = (earliest_step + 1) * dt_seconds if earliest_step is not None else None

    return breach_step, breach_eta_s, earliest_eta_s
