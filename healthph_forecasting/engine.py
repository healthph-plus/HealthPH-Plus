"""Chronological selection, request-local fitting, and post-signal surge flags."""

from datetime import timedelta
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from threading import RLock
import warnings

import numpy as np

from .baselines import BASELINES, baseline_forecast
from .data import HORIZON, TIMEZONE, prepare_observations
from .errors import ModelFitError, RequestedModelFitError
from .prophet_model import PROPHET, check_prophet_backend, prophet_forecast

ETS = "ets_add_damped_weekly"
CANDIDATES = (*BASELINES, ETS, PROPHET)
FIT_DIAGNOSTICS = {ETS: "ETS", PROPHET: "PROPHET"}
RULE = "weekly_mean_plus_2_sample_sd_v1"
RUNTIME_FILES = ("__init__.py", "baselines.py", "data.py", "engine.py", "errors.py",
                 "prophet_model.py", "evaluation.py", "api.py", "schemas.py")
MODEL_PACKAGES = ("numpy", "pandas", "scipy", "statsmodels", "prophet", "cmdstanpy", "holidays", "stanio")
# statsmodels' warning filters are process-wide; serialize fitting across instances.
FIT_LOCK = RLock()


def forecasting_version():
    digest = hashlib.sha256()
    for name in RUNTIME_FILES:
        digest.update(name.encode() + b"\0" + (Path(__file__).parent / name).read_bytes())
    dependencies = {name: version(name) for name in (*MODEL_PACKAGES, "pydantic")}
    digest.update(json.dumps(dependencies, sort_keys=True).encode())
    return "sha256:" + digest.hexdigest()


def _ets_forecast(history):
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    if np.ptp(history) == 0:
        raise ModelFitError("constant_history")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            fitted = ETSModel(
                history, error="add", trend="add", damped_trend=True,
                seasonal="add", seasonal_periods=7, initialization_method="estimated",
            ).fit(maxiter=1000, disp=False)
        if not fitted.mle_retvals.get("converged", False):
            raise ModelFitError("nonconvergence")
        return fitted.forecast(HORIZON)
    except ModelFitError:
        raise
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, ConvergenceWarning, RuntimeWarning) as exc:
        raise ModelFitError(type(exc).__name__) from exc


def forecast_model(history, model, *, dates=None):
    if model == PROPHET:
        predicted = prophet_forecast(dates, history)
    elif model == ETS:
        predicted = _ets_forecast(history)
    else:
        predicted = baseline_forecast(history, model)
    predicted = np.asarray(predicted, dtype=float)
    if predicted.shape != (HORIZON,) or not np.isfinite(predicted).all():
        raise ModelFitError("nonfinite_or_invalid_predictions")
    return np.maximum(predicted, 0.0)


def select_model(values, dates, *, candidates=CANDIDATES, require_prophet_for=None):
    """Only the latest 21 observed days are targets; each origin uses its past."""
    scores, diagnostics = [], []
    for model in candidates:
        errors = []
        try:
            for origin in range(len(values) - 21, len(values), HORIZON):
                predicted = forecast_model(values[:origin], model, dates=dates[:origin])
                errors.extend(predicted - values[origin:origin + HORIZON])
        except ModelFitError as exc:
            if model == PROPHET and require_prophet_for is not None:
                raise RequestedModelFitError(require_prophet_for, "validation") from exc
            if model not in FIT_DIAGNOSTICS:
                raise
            diagnostics.append({"code": f"{FIT_DIAGNOSTICS[model]}_EXCLUDED",
                                "stage": "validation", "reason": str(exc)})
            continue
        errors = np.asarray(errors)
        scores.append({"model": model, "mae": float(np.abs(errors).mean()),
                       "rmse": float(np.sqrt(np.square(errors).mean())), "n": len(errors)})
    scores.sort(key=lambda row: (row["mae"], row["rmse"], CANDIDATES.index(row["model"])))
    return scores, diagnostics


def refit_model(values, dates, selected, scores, *, stage, require_prophet_for=None):
    """Refit a scored candidate and return the score of the model actually used."""
    model = selected["model"]
    try:
        return selected, forecast_model(values, model, dates=dates), []
    except ModelFitError as exc:
        if model == PROPHET and require_prophet_for is not None:
            raise RequestedModelFitError(require_prophet_for, stage) from exc
        if model not in FIT_DIAGNOSTICS:
            raise
        baseline = next(score for score in scores if score["model"] in BASELINES)
        return baseline, forecast_model(values, baseline["model"], dates=dates), [
            {"code": f"{FIT_DIAGNOSTICS[model]}_REFIT_FALLBACK", "stage": stage, "reason": str(exc)}
        ]


def surge_details(history, predicted):
    totals = np.asarray(history[-56:], dtype=float).reshape(8, 7).sum(axis=1)
    mean, std = float(totals.mean()), float(totals.std(ddof=1))
    threshold, future = mean + 2 * std, float(np.sum(predicted))
    return {"flag": future > threshold, "rule": RULE,
            "interpretation": "Sampled post-signal heuristic for analyst review",
            "historical_week_totals": totals.tolist(), "historical_week_mean": mean,
            "historical_week_std": std, "threshold": threshold, "predicted_week_total": future}


class OutbreakForecaster:
    """Fit and select anew on every call; retain no request history or fitted models."""

    def __init__(self):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel  # noqa: F401
        check_prophet_backend()
        self.forecast_version = forecasting_version()

    def forecast(self, observations, *, model="auto"):
        """Compare all candidates per disease. Use Prophet for every result when requested."""
        if not isinstance(model, str) or model not in ("auto", PROPHET):
            raise ValueError("model must be 'auto' or 'prophet'")
        return self._forecast(observations, model=model, candidates=CANDIDATES)

    def _forecast(self, observations, *, model, candidates):
        prepared = prepare_observations(observations)
        results = []
        with FIT_LOCK:
            for label, values in prepared.histories.items():
                require_prophet_for = label if model == PROPHET else None
                scores, diagnostics = select_model(
                    values, prepared.dates, candidates=candidates, require_prophet_for=require_prophet_for,
                )
                selected = (scores[0] if model == "auto"
                            else next(score for score in scores if score["model"] == model))
                selected, predicted, fallback = refit_model(
                    values, prepared.dates, selected, scores, stage="refit",
                    require_prophet_for=require_prophet_for,
                )
                results.append({
                    "disease_label": label, "model": selected["model"],
                    "validation_mae": selected["mae"], "validation_rmse": selected["rmse"],
                    "candidate_metrics": scores,
                    "forecast": [{"date": (prepared.dates[-1] + timedelta(days=i)).isoformat(),
                                  "predicted_post_count": float(value)}
                                 for i, value in enumerate(predicted, 1)],
                    "surge": surge_details(values, predicted), "diagnostics": diagnostics + fallback,
                })
        return {"origin_date": prepared.dates[-1].isoformat(), "timezone": TIMEZONE,
                "horizon_days": HORIZON, "history_days": len(prepared.dates),
                "forecast_version": self.forecast_version, "input_fingerprint": prepared.fingerprint,
                "results": results}
