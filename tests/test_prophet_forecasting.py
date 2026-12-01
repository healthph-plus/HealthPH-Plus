"""Chronology, selection, honest failure reporting, and real Prophet fit checks."""

import builtins
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from healthph_forecasting import engine
import healthph_forecasting.evaluation as service_evaluation
from healthph_plus import prophet_forecasting as research


def observations(values=None, *, days=91):
    values = np.arange(days) if values is None else values
    return [{"date": (date(2025, 9, 1) + timedelta(days=i)).isoformat(),
             "disease_label": "AURI", "post_count": int(value), "eligible_post_count": 10000}
            for i, value in enumerate(values)]


def trend_forecast(dates, history):
    assert len(dates) == len(history)
    return history[-1] + np.arange(1, 8, dtype=float)


@pytest.fixture
def light_models(monkeypatch):
    """Use deterministic predictions for the research orchestration checks."""
    def exclude_ets(history):
        raise engine.ModelFitError("excluded_in_fast_tests")
    monkeypatch.setattr(engine, "_ets_forecast", exclude_ets)
    monkeypatch.setattr(engine, "check_prophet_backend", lambda: None)
    monkeypatch.setattr(research, "prophet_forecast", trend_forecast)
    monkeypatch.setattr(research, "version", lambda name: "test-version")


def metric(result, split, model="prophet"):
    return next(row for row in result["metrics"] if row["model"] == model and row["split"] == split)


def test_combined_selection_preserves_baseline_scores_and_freezes_demo(light_models):
    rows = observations()
    original = research.baseline_benchmark(rows, include_prophet=False)
    result = research.benchmark(rows)
    assert len([r for r in result["metrics"] if r["model"] == "prophet"]) == 2
    assert result["config"]["candidate_order"] == list(engine.CANDIDATES)
    for old in original["metrics"]:
        new = metric(result, old["split"], old["model"])
        assert {key: new[key] for key in old if key != "is_selected"} == {
            key: value for key, value in old.items() if key != "is_selected"}
    old_predictions = [{k: v for k, v in r.items() if k != "is_selected"} for r in original["predictions"]]
    new_predictions = [{k: v for k, v in r.items() if k not in ("is_selected", "status")}
                       for r in result["predictions"] if r["model"] != "prophet"]
    assert new_predictions == old_predictions
    assert result["config"]["status"] == "complete"
    assert result["selected_models"][0]["model"] == "prophet"
    assert all(row["is_selected"] == (row["model"] == "prophet") for row in result["metrics"] + result["predictions"])
    assert metric(result, "validation")["mae"] == metric(result, "test")["mae"] == 0
    assert [row["train_days"] for row in result["folds"]] == [56, 63, 70, 77, 84, 91]
    assert [row["prediction"] for row in result["forecast"]] == list(range(91, 98))
    assert all(row["actual"] is None for row in result["forecast"])
    assert result["forecast"][0]["target_date"] == "2025-12-01"
    assert result["forecast"][-1]["target_date"] == "2025-12-07"


def test_test_targets_cannot_change_validation_selection_or_earlier_predictions(light_models):
    before = research.benchmark(observations())
    changed = np.arange(91)
    changed[77:] = 999
    after = research.benchmark(observations(changed))
    assert before["selected_models"] == after["selected_models"]
    assert before["prophet_validation_predictions"] == after["prophet_validation_predictions"]
    first = lambda result: [{k: v for k, v in row.items() if k != "actual"}
                            for row in result["predictions"] if row["fold"] == 1]
    assert first(before) == first(after)
    later = lambda result: [r["prediction"] for r in result["predictions"]
                            if r["model"] == "prophet" and r["fold"] == 2]
    assert later(before) != later(after)
    changed[84:] = 555
    last_week_changed = research.benchmark(observations(changed))
    assert later(after) == later(last_week_changed)


def test_equal_prophet_score_keeps_existing_tie_order(light_models, monkeypatch):
    monkeypatch.setattr(research, "prophet_forecast", lambda dates, history: history[-7:].copy())
    result = research.benchmark(observations(np.tile(np.arange(1, 8), 13)))
    assert metric(result, "validation")["mae"] == 0
    assert result["selected_models"][0]["model"] == "seasonal_naive_7"


def test_failed_test_fold_has_null_scores_and_no_prophet_substitution(light_models, monkeypatch):
    def forecast(dates, history):
        if len(history) == 84:
            raise engine.ModelFitError("injected_test_fit_failure")
        return trend_forecast(dates, history)
    monkeypatch.setattr(research, "prophet_forecast", forecast)
    result = research.benchmark(observations())
    score = metric(result, "test")
    assert (score["n"], score["expected_n"], score["status"]) == (7, 14, "incomplete")
    assert score["mae"] is score["rmse"] is None
    assert result["selected_models"][0]["model"] == "prophet"
    assert result["selected_models"][0]["test_status"] == "incomplete"
    failed = [r for r in result["predictions"] if r["model"] == "prophet" and r["fold"] == 2]
    assert len(failed) == 7
    assert all(r["prediction"] is r["used_model"] is None and r["status"] == "failed" for r in failed)
    assert result["config"]["status"] == "incomplete"
    assert any(r["stage"] == "test_fold_2" and r["code"] == "PROPHET_FIT_FAILED" for r in result["diagnostics"])


def test_failed_validation_excludes_prophet_and_does_not_fit_test(light_models, monkeypatch):
    calls = []
    def forecast(dates, history):
        calls.append(len(history))
        if len(history) == 63:
            raise engine.ModelFitError("injected_validation_failure")
        return trend_forecast(dates, history)
    monkeypatch.setattr(research, "prophet_forecast", forecast)
    result = research.benchmark(observations())
    assert calls == [56, 63, 70]
    assert metric(result, "validation")["n"] == 14
    assert metric(result, "validation")["mae"] is None
    assert metric(result, "test")["status"] == "excluded"
    assert metric(result, "test")["n"] == 0
    assert result["selected_models"][0]["model"] == "last_value"


def test_failed_prophet_demo_keeps_winner_and_unknown_predictions(light_models, monkeypatch):
    def forecast(dates, history):
        if len(history) == 91:
            raise engine.ModelFitError("injected_demonstration_failure")
        return trend_forecast(dates, history)
    monkeypatch.setattr(research, "prophet_forecast", forecast)
    result = research.benchmark(observations())
    assert result["selected_models"][0]["model"] == "prophet"
    assert result["selected_models"][0]["demonstration_status"] == "failed"
    assert all(r["prediction"] is r["used_model"] is None for r in result["forecast"])
    assert result["config"]["status"] == "incomplete"


def test_existing_ets_fallback_is_preserved_and_identified(light_models, monkeypatch):
    def ets(history):
        if len(history) >= 77:
            raise engine.ModelFitError("injected_ets_failure")
        return history[-1] + np.arange(1, 8, dtype=float)
    monkeypatch.setattr(engine, "_ets_forecast", ets)
    monkeypatch.setattr(research, "prophet_forecast", lambda dates, history: np.full(7, 999.0))
    result = research.benchmark(observations())
    assert result["selected_models"][0]["model"] == engine.ETS
    assert metric(result, "test", engine.ETS)["fallback_days"] == 14
    assert all(r["used_model"] == "last_value" for r in result["predictions"] if r["model"] == engine.ETS)
    assert all(r["model"] == engine.ETS and r["used_model"] == "last_value" for r in result["forecast"])


def test_missing_prophet_stops_before_baseline_fits(monkeypatch):
    original_import = builtins.__import__
    def missing(name, *args, **kwargs):
        if name == "prophet":
            raise ModuleNotFoundError("injected missing Prophet")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", missing)
    monkeypatch.setattr(service_evaluation, "select_model", lambda *a, **k: pytest.fail("baseline should not fit"))
    with pytest.raises(RuntimeError, match="requirements-inference.txt"):
        research.benchmark(observations())


def test_adapter_preserves_dates_clips_negatives_and_keeps_fractions(monkeypatch):
    dates = pd.date_range("2025-09-01", periods=56)
    fit_dirs = []
    class FakeProphet:
        def __init__(self, **kwargs):
            assert kwargs["weekly_seasonality"] == 3
            assert kwargs["yearly_seasonality"] is False
            assert kwargs["uncertainty_samples"] == 0
        def fit(self, frame, *, seed, output_dir):
            assert frame.columns.tolist() == ["ds", "y"]
            assert pd.DatetimeIndex(frame.ds).equals(dates)
            assert frame.y.tolist() == list(range(56))
            assert seed == 42
            fit_dirs.append(Path(output_dir))
            assert fit_dirs[-1].is_dir()
        def predict(self, frame):
            assert pd.DatetimeIndex(frame.ds).equals(pd.date_range("2025-10-27", periods=7))
            return frame.assign(yhat=[-1.5, 0, 0.5, 1, 2, 3, 4])
    monkeypatch.setattr("prophet.Prophet", FakeProphet)
    assert research.prophet_forecast(dates, np.arange(56)).tolist() == [0, 0, 0.5, 1, 2, 3, 4]
    assert not fit_dirs[0].exists()


@pytest.mark.parametrize("problem", ["nonfinite", "wrong_dates", "wrong_length", "fit_failure"])
def test_adapter_invalid_output_is_a_fit_failure(monkeypatch, problem):
    fit_dirs = []
    class FakeProphet:
        def __init__(self, **kwargs):
            pass
        def fit(self, frame, *, seed, output_dir):
            fit_dirs.append(Path(output_dir))
            (fit_dirs[-1] / "optimizer.csv").touch()
            if problem == "fit_failure":
                raise RuntimeError("numerical fit failed")
        def predict(self, frame):
            if problem == "wrong_length":
                return frame.iloc[:6].assign(yhat=0)
            if problem == "wrong_dates":
                frame = frame.assign(ds=frame.ds + pd.Timedelta(days=1))
            return frame.assign(yhat=np.nan if problem == "nonfinite" else 0)
    monkeypatch.setattr("prophet.Prophet", FakeProphet)
    with pytest.raises(engine.ModelFitError) as error:
        research.prophet_forecast(pd.date_range("2025-09-01", periods=56), np.arange(56))
    assert not fit_dirs[0].exists()
    if problem == "fit_failure":
        assert str(error.value) == "RuntimeError"
        assert str(error.value.__cause__) == "numerical fit failed"


def test_bad_history_rejected_before_fitting(light_models):
    for rows in (observations(days=90), observations()[:-1]):
        with pytest.raises(ValueError, match="exactly 91"):
            research.benchmark(rows)
    rows = observations()
    rows[5]["eligible_post_count"] = 0
    with pytest.raises(ValueError, match="positive"):
        research.benchmark(rows)
    rows = observations()
    rows[5]["date"] = "2025-08-31"
    with pytest.raises(ValueError, match="contiguous"):
        research.benchmark(rows)


@pytest.mark.parametrize("fail_fold", [False, True])
def test_csv_json_figures_manifest_and_source_provenance(light_models, monkeypatch, tmp_path, fail_fold):
    if fail_fold:
        def forecast(dates, history):
            if len(history) == 84:
                raise engine.ModelFitError("exported_failure")
            return trend_forecast(dates, history)
        monkeypatch.setattr(research, "prophet_forecast", forecast)
    source = tmp_path / "daily_series.csv"
    pd.DataFrame(observations()).to_csv(source, index=False)
    source_config = {"model_run_id": "frozen-test-run", "thresholds": {"AURI": 0.81}}
    (tmp_path / "run_config.json").write_text(json.dumps(source_config))
    output = tmp_path / "comparison"
    result = research.run_comparison(source, output)
    assert result["config"]["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["config"]["aggregate_source_config"] == source_config
    for relative_path, digest in result["config"]["source_sha256"].items():
        assert hashlib.sha256((Path(__file__).resolve().parents[1] / relative_path).read_bytes()).hexdigest() == digest
    saved = pd.read_csv(output / "predictions.csv")
    for row in result["metrics"]:
        if row["split"] != "test":
            continue
        actual = saved.loc[saved.model.eq(row["model"])].dropna(subset=["prediction"])
        assert len(actual) == row["n"]
        if row["status"] == "complete":
            errors = actual.prediction - actual.actual
            assert row["mae"] == pytest.approx(errors.abs().mean())
            assert row["rmse"] == pytest.approx(np.sqrt(np.square(errors).mean()))
    assert json.loads((output / "metrics.json").read_text()) == result["metrics"]
    assert all(r["actual"] is None for r in json.loads((output / "forecast.json").read_text()))
    for name in ("model_comparison", "held_out_forecasts"):
        for suffix in ("png", "svg"):
            assert (output / f"{name}.{suffix}").stat().st_size > 1000
    for entry in json.loads((output / "artifact_manifest.json").read_text()):
        contents = (output / entry["path"]).read_bytes()
        assert len(contents) == entry["bytes"]
        assert hashlib.sha256(contents).hexdigest() == entry["sha256"]
    assert (output / "diagnostics.csv").is_file()
    if fail_fold:
        assert "unavailable" in (output / "README.md").read_text()
    else:
        assert result["config"]["status"] == "complete"
    with pytest.raises(FileExistsError):
        research.run_comparison(source, output)


def test_real_prophet_on_zero_constant_and_weekly_histories():
    dates = pd.date_range("2025-09-01", periods=56)
    for values, expected in ((np.zeros(56), np.zeros(7)), (np.full(56, 3), np.full(7, 3)),
                             (np.tile(np.arange(7), 8), np.arange(7))):
        predicted = research.prophet_forecast(dates, values)
        assert np.isfinite(predicted).all() and (predicted >= 0).all()
        np.testing.assert_allclose(predicted, expected, atol=0.1)
