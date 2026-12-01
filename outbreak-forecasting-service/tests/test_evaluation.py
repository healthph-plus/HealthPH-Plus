import json

import numpy as np
import pytest

from healthph_forecasting import engine
from healthph_forecasting.evaluation import benchmark, export_benchmark


def test_test_actuals_cannot_change_selection_or_first_test_forecast(monkeypatch, observations, tmp_path):
    monkeypatch.setattr(engine, "_ets_forecast", lambda history: (_ for _ in ()).throw(engine.ModelFitError("skip")))
    first = benchmark(observations(np.tile(np.arange(1, 8), 13), days=91))
    values = np.tile(np.arange(1, 8), 13)
    values[77:] = 100
    second = benchmark(observations(values, days=91))
    assert first["selected_models"] == second["selected_models"]
    for model in (*engine.BASELINES, "prophet"):
        old = [row["prediction"] for row in first["predictions"] if row["model"] == model and row["fold"] == 1]
        new = [row["prediction"] for row in second["predictions"] if row["model"] == model and row["fold"] == 1]
        assert old == new
    assert first["config"]["selection_cutoff"] == "2025-11-16"
    assert all(row["n"] == (21 if row["split"] == "validation" else 14) for row in first["metrics"])
    assert len(first["surges"]) == 2
    export_benchmark(first, tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["horizon_days"] == 7
    assert (tmp_path / "predictions.csv").is_file()
    with pytest.raises(ValueError, match="exactly 91"):
        benchmark(observations())


@pytest.mark.parametrize("failing", [engine.ETS, "prophet"])
def test_test_refit_failure_records_frozen_candidate_and_actual_fallback(monkeypatch, observations, failing):
    original = engine.forecast_model

    def forecast(history, model, *, dates):
        assert len(history) == len(dates)
        if model == failing:
            if len(history) >= 77:
                raise engine.ModelFitError("test_fit_failure")
            return np.arange(len(history), len(history) + 7, dtype=float)
        return original(history, model, dates=dates)

    monkeypatch.setattr(engine, "forecast_model", forecast)
    result = benchmark(observations(np.arange(91), days=91))
    assert result["selected_models"][0]["model"] == failing
    selected = [row for row in result["metrics"] if row["is_selected"] and row["split"] == "test"][0]
    assert selected["fallback_days"] == 14
    assert all(row["used_model"] == "last_value" for row in result["predictions"] if row["is_selected"])
    assert {row["stage"] for row in result["diagnostics"] if row["code"].endswith("REFIT_FALLBACK")} == {
        "test_fold_1", "test_fold_2"}


def test_baseline_only_comparison_skips_all_prophet_folds_and_demo(monkeypatch, observations):
    def unexpected_fit(*args):
        pytest.fail("the five-candidate benchmark attempted a Prophet fit")
    monkeypatch.setattr(engine, "prophet_forecast", unexpected_fit)
    result = benchmark(observations(np.arange(91), days=91), include_prophet=False)
    assert result["config"]["candidate_order"] == [*engine.BASELINES, engine.ETS]
    assert all(row["model"] != "prophet" for row in result["metrics"] + result["predictions"])
    assert all(row["model"] != "prophet" for row in result["forecast"]["results"][0]["candidate_metrics"])
