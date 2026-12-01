"""Fixed weekly Prophet specification shared by the service and research benchmark."""

from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .data import HORIZON
from .errors import ModelFitError

PROPHET = "prophet"
SEED = 42
PROPHET_PARAMETERS = {
    "growth": "linear", "seasonality_mode": "additive", "weekly_seasonality": 3,
    "yearly_seasonality": False, "daily_seasonality": False,
    "changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0,
    "n_changepoints": 25, "changepoint_range": 0.8, "scaling": "absmax",
    "mcmc_samples": 0, "uncertainty_samples": 0,
}
SETUP = "Install the forecasting service's pinned requirements-inference.txt for this platform."


def _new_prophet():
    try:
        from prophet import Prophet
        return Prophet(stan_backend="CMDSTANPY", **PROPHET_PARAMETERS)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"Prophet or its Stan backend is unavailable. {SETUP}") from exc


def check_prophet_backend():
    """Run the bundled CmdStan executable's info command before accepting requests."""
    model = _new_prophet()
    if not model.stan_backend.model.exe_info():
        raise RuntimeError(f"Prophet's Stan executable could not run. {SETUP}")


def prophet_forecast(dates, history):
    """Fit at the last supplied calendar date and predict the following seven days."""
    if dates is None:
        raise ValueError("Prophet requires the observation dates")
    values = np.asarray(history, dtype=float)
    stamps = pd.DatetimeIndex(dates)
    if (values.ndim != 1 or len(values) < 2 or len(stamps) != len(values)
            or not np.isfinite(values).all() or (values < 0).any()
            or stamps.hasnans or stamps.tz is not None
            or not stamps.equals(stamps.normalize())
            or not stamps.equals(pd.date_range(stamps[0], periods=len(stamps), freq="D"))):
        raise ValueError("Prophet requires aligned, contiguous daily dates and finite nonnegative history")
    future = pd.date_range(stamps[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    model = _new_prophet()
    try:
        # CmdStan otherwise keeps output for every fit until the service process exits.
        with TemporaryDirectory(prefix="healthph-prophet-") as directory:
            model.fit(pd.DataFrame({"ds": stamps, "y": values}), seed=SEED, output_dir=directory)
            forecast = model.predict(pd.DataFrame({"ds": future}))
        predicted = forecast["yhat"].to_numpy(dtype=float)
        if not pd.DatetimeIndex(forecast["ds"]).equals(future):
            raise ModelFitError("misaligned_prediction_dates")
        if predicted.shape != (HORIZON,) or not np.isfinite(predicted).all():
            raise ModelFitError("nonfinite_or_invalid_predictions")
        return np.maximum(predicted, 0.0)
    except ModelFitError:
        raise
    except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        # CmdStan exception text can contain command arguments and local file paths.
        raise ModelFitError(type(exc).__name__) from exc
