from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import threading
import time

import numpy as np
import pandas as pd
import pytest

from healthph_forecasting import OutbreakForecaster
from healthph_forecasting import engine
from healthph_forecasting.data import prepare_observations
from healthph_forecasting.engine import ETS, ModelFitError, forecast_model, surge_details
from healthph_forecasting.schemas import ForecastResponse


def test_real_weekly_forecast_dates_metrics_and_fingerprint(observations):
    rows = observations()
    forecaster = OutbreakForecaster()
    result = forecaster.forecast(rows)
    ForecastResponse.model_validate(result)
    disease = result["results"][0]
    assert disease["model"] == "seasonal_naive_7"
    assert disease["validation_mae"] == 0
    assert [day["predicted_post_count"] for day in disease["forecast"]] == list(range(1, 8))
    assert disease["forecast"][0]["date"] == "2025-11-17"
    assert disease["forecast"][-1]["date"] == "2025-11-23"
    assert disease["surge"]["flag"] is False
    reversed_result = forecaster.forecast(list(reversed(rows)))
    assert result == reversed_result
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame.date)
    assert forecaster.forecast(frame) == result
    rows[0]["post_count"] += 1
    assert forecaster.forecast(rows)["input_fingerprint"] != result["input_fingerprint"]


@pytest.mark.parametrize("value,model", [(0, "zero"), (3, "last_value")])
def test_constant_history_fixed_tie_order_and_ets_exclusion(observations, value, model):
    result = OutbreakForecaster().forecast(observations([value] * 77))["results"][0]
    assert result["model"] == model
    assert len(result["candidate_metrics"]) == 4
    assert result["diagnostics"] == [{"code": "ETS_EXCLUDED", "stage": "validation", "reason": "constant_history"}]
    assert result["surge"]["flag"] is False


def test_trend_ets_beats_baselines_on_validation(observations):
    values = np.arange(77) * 2 + 5 + np.tile([0, 1, 3, 2, 5, 4, 2], 11)
    result = OutbreakForecaster().forecast(observations(values))["results"][0]
    assert result["model"] == ETS
    assert result["validation_mae"] < min(score["mae"] for score in result["candidate_metrics"] if score["model"] != ETS)
    assert result["forecast"][-1]["predicted_post_count"] > values[-1]


def test_sparse_counts_remain_finite_and_nonnegative(observations):
    values = (np.arange(77) % 13 == 0).astype(int)
    result = OutbreakForecaster().forecast(observations(values))
    ForecastResponse.model_validate(result)
    assert all(day["predicted_post_count"] >= 0 for day in result["results"][0]["forecast"])


def test_four_multilabel_histories_may_sum_above_eligible(observations):
    rows = sum((observations([8] * 77, label=label, eligible=10) for label in ("COVID", "TB", "PN", "AURI")), [])
    result = OutbreakForecaster().forecast(rows)
    assert [row["disease_label"] for row in result["results"]] == ["AURI", "PN", "TB", "COVID"]


def test_clipping_happens_before_scoring_and_output(monkeypatch, observations):
    monkeypatch.setattr(engine, "_ets_forecast", lambda history: np.full(7, -3.5))
    assert forecast_model(np.arange(56), ETS).tolist() == [0] * 7
    values = [1] * 56 + [0] * 21
    result = OutbreakForecaster().forecast(observations(values))["results"][0]
    ets = next(score for score in result["candidate_metrics"] if score["model"] == ETS)
    assert ets["mae"] == ets["rmse"] == 0


@pytest.mark.parametrize("bad", [np.full(7, np.nan), np.full(7, np.inf), np.ones(6)])
def test_invalid_ets_predictions_excluded(monkeypatch, observations, bad):
    monkeypatch.setattr(engine, "_ets_forecast", lambda history: bad)
    result = OutbreakForecaster().forecast(observations())["results"][0]
    assert result["model"] == "seasonal_naive_7"
    assert result["diagnostics"][0]["reason"] == "nonfinite_or_invalid_predictions"


@pytest.mark.parametrize("failure", ["exception", "nonconvergence", "warning"])
def test_ets_fit_failures_are_expected_fallbacks(monkeypatch, observations, failure):
    from statsmodels.tsa.exponential_smoothing import ets
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    class FakeModel:
        def __init__(self, *args, **kwargs):
            assert kwargs["error"] == kwargs["trend"] == kwargs["seasonal"] == "add"
            assert kwargs["damped_trend"] and kwargs["seasonal_periods"] == 7

        def fit(self, **kwargs):
            if failure == "exception":
                raise ValueError("numerical failure")
            if failure == "warning":
                import warnings
                warnings.warn("convergence failed", ConvergenceWarning)
            self.mle_retvals = {"converged": False}
            return self

    monkeypatch.setattr(ets, "ETSModel", FakeModel)
    result = OutbreakForecaster().forecast(observations())["results"][0]
    assert result["diagnostics"][0]["code"] == "ETS_EXCLUDED"


def test_final_ets_refit_falls_back_to_validated_baseline(monkeypatch, observations):
    original = engine.forecast_model

    def predict(history, model):
        if model == ETS:
            if len(history) == 77:
                raise ModelFitError("forced_refit_failure")
            return np.arange(len(history), len(history) + 7, dtype=float)
        return original(history, model)

    monkeypatch.setattr(engine, "forecast_model", predict)
    result = OutbreakForecaster().forecast(observations(np.arange(77)))["results"][0]
    assert result["candidate_metrics"][0]["model"] == ETS
    assert result["model"] == "last_value"
    assert result["validation_mae"] == 4
    assert result["diagnostics"] == [{"code": "ETS_REFIT_FALLBACK", "stage": "refit", "reason": "forced_refit_failure"}]
    ForecastResponse.model_validate(OutbreakForecaster().forecast(observations(np.arange(77))))


def test_chronological_selection_only_sees_past(monkeypatch, observations):
    calls = []
    original = engine.forecast_model

    def predict(history, model):
        calls.append((model, history.copy()))
        if model == ETS:
            raise ModelFitError("skip")
        return original(history, model)

    monkeypatch.setattr(engine, "forecast_model", predict)
    OutbreakForecaster().forecast(observations(np.arange(77)))
    for model in engine.BASELINES:
        histories = [history for name, history in calls if name == model][:3]
        assert [len(history) for history in histories] == [56, 63, 70]
        for history in histories:
            np.testing.assert_array_equal(history, np.arange(len(history)))


def test_surge_threshold_hand_calculated_and_strict_comparison():
    weeks = np.repeat(np.arange(1, 9), 7)
    result = surge_details(weeks, np.full(7, 20))
    assert result["historical_week_totals"] == [7, 14, 21, 28, 35, 42, 49, 56]
    assert result["historical_week_mean"] == 31.5
    assert result["historical_week_std"] == pytest.approx(np.sqrt(294))
    assert result["threshold"] == pytest.approx(31.5 + 2 * np.sqrt(294))
    assert result["flag"] is True
    assert surge_details(np.ones(56), np.ones(7))["flag"] is False
    assert surge_details(np.zeros(56), np.zeros(7))["flag"] is False
    assert surge_details(np.zeros(56), np.ones(7))["flag"] is True


@pytest.mark.parametrize("field,value", [("post_count", -1), ("post_count", True), ("post_count", 1.0),
    ("post_count", "1"), ("post_count", None), ("post_count", np.nan), ("post_count", 2**53),
    ("eligible_post_count", 0), ("eligible_post_count", False), ("post_count", 10001),
    ("date", "2025-02-30"), ("date", "2025-9-01"), ("date", "2025-09-01T00:00:00Z"),
    ("disease_label", "Pneumonia"), ("disease_label", []), ("extra", "x")])
def test_invalid_observation_fields(observations, field, value):
    rows = observations()
    rows[0][field] = value
    with pytest.raises(ValueError):
        prepare_observations(rows)


def test_missing_duplicate_misaligned_and_inconsistent_rows(observations):
    rows = observations()
    for invalid in (rows[:-1], rows + [rows[0]], [{k: v for k, v in row.items() if k != "date"} for row in rows]):
        with pytest.raises(ValueError):
            prepare_observations(invalid)
    gap = observations(np.ones(78), days=78)
    gap.pop(12)
    with pytest.raises(ValueError, match="contiguous"):
        prepare_observations(gap)
    different = observations(label="TB", start=date(2025, 9, 2))
    with pytest.raises(ValueError, match="same calendar"):
        prepare_observations(rows + different)
    different = observations(label="TB", eligible=10001)
    with pytest.raises(ValueError, match="identical"):
        prepare_observations(rows + different)


def test_completed_manila_days_and_history_bounds(observations):
    rows = observations()
    end = date.fromisoformat(rows[-1]["date"])
    with pytest.raises(ValueError, match="completed"):
        prepare_observations(rows, today=end)
    assert len(prepare_observations(rows, today=end + timedelta(days=1)).dates) == 77
    assert len(prepare_observations(observations(np.ones(366), days=366)).dates) == 366
    with pytest.raises(ValueError, match="77–366"):
        prepare_observations(observations(np.ones(367), days=367))


def test_fitting_serialized_across_instances(monkeypatch, observations):
    active, maximum = 0, 0
    lock = threading.Lock()
    original = engine.select_model

    def select(values):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.01)
        result = original(values)
        with lock:
            active -= 1
        return result

    monkeypatch.setattr(engine, "select_model", select)
    forecasters = [OutbreakForecaster(), OutbreakForecaster()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda model: model.forecast(observations([0] * 77)), forecasters))
    assert maximum == 1
