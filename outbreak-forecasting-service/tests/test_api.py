from fastapi.testclient import TestClient
import pytest

from healthph_forecasting import OutbreakForecaster
from healthph_forecasting.api import create_app


def test_real_python_api_parity_and_health(observations):
    engine = OutbreakForecaster()
    rows = observations()
    with TestClient(create_app(lambda: engine)) as client:
        assert client.get("/health/live").json() == {"status": "ok"}
        assert client.get("/health/ready").json() == {"status": "ready", "forecast_version": engine.forecast_version}
        response = client.post("/v1/outbreak/forecast", json={"observations": rows})
        assert response.status_code == 200
        assert response.json() == engine.forecast(rows)
        assert "/v1/outbreak/forecast" in client.get("/openapi.json").json()["paths"]
    assert client.app.state.forecaster is None


@pytest.mark.parametrize("malformation", ["extra", "missing", "bool_count", "fraction", "duplicate", "gap", "wrong_date"])
def test_invalid_request_422_before_engine_runs(observations, malformation):
    class NeverCalled:
        forecast_version = "sha256:" + "a" * 64

        def forecast(self, rows):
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

        def forecast(self, rows):
            if invalid_response:
                return {"results": []}
            raise RuntimeError("private error")

    with TestClient(create_app(Broken)) as client:
        response = client.post("/v1/outbreak/forecast", json={"observations": observations()})
        assert response.status_code == 500
        assert response.json() == {"detail": "Outbreak forecasting failed"}
