"""Canonical baseline methods; retained by the historical research API."""

import numpy as np

BASELINES = ("zero", "last_value", "seasonal_naive_7", "mean_7")


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def baseline_forecast(history, model, *, horizon=7) -> np.ndarray:
    """Forecast from a nonempty, finite, nonnegative one-dimensional history.

    ``seasonal_naive_7`` repeats the last observed week, including when the
    requested horizon exceeds seven days. ``mean_7`` repeats that week's mean.
    Those two models require at least seven observations; no method fills missing
    observations or updates itself with future actuals inside the horizon.
    """
    if model not in BASELINES:
        raise ValueError(f"model must be one of {BASELINES}")
    horizon = _positive_integer(horizon, "horizon")
    try:
        values = np.asarray(history, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("history must be a one-dimensional sequence of finite nonnegative numbers") from exc
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("history must be a nonempty one-dimensional sequence of finite nonnegative numbers")
    if model in ("seasonal_naive_7", "mean_7") and len(values) < 7:
        raise ValueError(f"{model} requires at least 7 history observations")
    if model == "zero":
        return np.zeros(horizon, dtype=float)
    if model == "last_value":
        return np.full(horizon, values[-1], dtype=float)
    if model == "seasonal_naive_7":
        return np.resize(values[-7:], horizon).astype(float)
    return np.full(horizon, values[-7:].mean(), dtype=float)


