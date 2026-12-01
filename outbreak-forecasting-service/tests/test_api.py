from fastapi.testclient import TestClient
import pytest

from healthph_forecasting import OutbreakForecaster, engine
from healthph_forecasting.api import create_app


def test_real_python_api_parity_and_health(observations):
    engine = OutbreakForecaster()
    rows = observations()
    with TestClient(create_app(lambda: engine)) as client:
        assert client.get("/health/live").json() == {"status": "ok"}
        assert client.get("/health/ready").json() == {"status": "ready", "forecast_version": engine.forecast_version}
        for options in ({}, {"model": "auto"}, {"model": "prophet"}):
            response = client.post("/v1/outbreak/forecast", json={"observations": rows, **options})
            assert response.status_code == 200, response.text
            assert response.json() == engine.forecast(rows, **options)
            if options.get("model") == "prophet":
                assert response.json()["results"][0]["model"] == "prophet"
        assert "/v1/outbreak/forecast" in client.get("/openapi.json").json()["paths"]
    assert client.app.state.forecaster is None


@pytest.mark.parametrize("malformation", ["extra", "missing", "bool_count", "fraction", "duplicate",
                                          "gap", "wrong_date", "unknown_model", "null_model"])
def test_invalid_request_422_before_engine_runs(observations, malformation):
    class NeverCalled:
        forecast_version = "sha256:" + "a" * 64

        def forecast(self, rows, *, model):
            pytest.fail("invalid request must not run forecasting")

    rows = observations()
    body = {"observations": rows}
    if malformation == "extra":
        body["horizon"] = 14
    elif malformation == "missing":
        del rows[0]["post_count"]
    elif malformation == "bool_count":
        rows[0]["post_count"] = True
    elif malformation == "fraction":
        rows[0]["post_count"] = 1.0
    elif malformation == "duplicate":
        rows[-1] = rows[0]
    elif malformation == "gap":
        rows[0]["date"] = "2025-08-31"
    elif malformation == "unknown_model":
        body["model"] = "zero"
    elif malformation == "null_model":
        body["model"] = None
    else:
        rows[0]["date"] = "2025-02-30"
    with TestClient(create_app(NeverCalled)) as client:
        assert client.post("/v1/outbreak/forecast", json=body).status_code == 422


def test_unavailable_503_and_malformed_json_422(observations):
    client = TestClient(create_app())
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 503
    assert client.post("/v1/outbreak/forecast", json={"observations": observations()}).status_code == 503
    assert client.post("/v1/outbreak/forecast", content="{", headers={"Content-Type": "application/json"}).status_code == 422


@pytest.mark.parametrize("invalid_response", [False, True])
def test_unexpected_failures_and_invalid_output_500(observations, invalid_response):
    class Broken:
        forecast_version = "broken"

        def forecast(self, rows, *, model):
            if invalid_response:
                return {"results": []}
            raise RuntimeError("private error")

    with TestClient(create_app(Broken)) as client:
        response = client.post("/v1/outbreak/forecast", json={"observations": observations()})
        assert response.status_code == 500
        assert response.json() == {"detail": "Outbreak forecasting failed"}


@pytest.mark.parametrize("stage,days", [("validation", 63), ("refit", 77)])
def test_explicit_prophet_failure_is_atomic_and_names_disease_and_stage(monkeypatch, observations, stage, days):
    def predict(dates, history):
        if history[0] == 2 and len(history) == days:
            raise engine.ModelFitError("numerical_failure")
        return history[-7:]
    monkeypatch.setattr(engine, "prophet_forecast", predict)
    rows = observations([1] * 77) + observations([2] * 77, label="TB")
    with TestClient(create_app()) as client:
        response = client.post("/v1/outbreak/forecast", json={"observations": rows, "model": "prophet"})
    assert response.status_code == 422
    assert response.json() == {"detail": f"Prophet could not fit TB during {stage}."}


@pytest.mark.parametrize("model", ["auto", "prophet"])
def test_unexpected_prophet_errors_produce_500(monkeypatch, observations, model):
    def broken(dates, history):
        raise KeyError("private internal error")
    monkeypatch.setattr(engine, "prophet_forecast", broken)
    with TestClient(create_app()) as client:
        response = client.post("/v1/outbreak/forecast", json={"observations": observations(), "model": model})
    assert response.status_code == 500
    assert response.json() == {"detail": "Outbreak forecasting failed"}


def test_unusable_stan_executable_blocks_startup(monkeypatch):
    from cmdstanpy import CmdStanModel

    monkeypatch.setattr(CmdStanModel, "exe_info", lambda self: {})
    app = create_app()
    with pytest.raises(RuntimeError, match="Stan executable"):
        with TestClient(app):
            pytest.fail("service started without a working Stan executable")
    assert app.state.forecaster is None
