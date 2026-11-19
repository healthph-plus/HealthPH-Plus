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
    for model in engine.BASELINES:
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


def test_test_refit_failure_records_frozen_candidate_and_actual_fallback(monkeypatch, observations):
    original = engine.forecast_model

    def forecast(history, model):
        if model == engine.ETS:
            if len(history) >= 77:
                raise engine.ModelFitError("test_fit_failure")
            return np.arange(len(history), len(history) + 7, dtype=float)
        return original(history, model)

    monkeypatch.setattr(engine, "forecast_model", forecast)
    # evaluation imports this function too; patch its bound reference explicitly.
    import healthph_forecasting.evaluation as evaluation
    monkeypatch.setattr(evaluation, "forecast_model", forecast)
    result = benchmark(observations(np.arange(91), days=91))
    assert result["selected_models"][0]["model"] == engine.ETS
    selected = [row for row in result["metrics"] if row["is_selected"] and row["split"] == "test"][0]
    assert selected["fallback_days"] == 14
    assert all(row["used_model"] == "last_value" for row in result["predictions"] if row["is_selected"])
