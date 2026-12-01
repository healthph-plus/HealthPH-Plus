"""The generated service must remain independent and match the canonical runtime."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from healthph_forecasting.engine import RUNTIME_FILES

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "outbreak-forecasting-service"


def test_generated_forecast_runtime_matches_canonical():
    for name in RUNTIME_FILES:
        assert (ROOT / "healthph_forecasting" / name).read_bytes() == (SERVICE / "healthph_forecasting" / name).read_bytes()


def test_copied_service_forecasts_outside_repository(tmp_path):
    target = tmp_path / "handoff"
    shutil.copytree(SERVICE, target, ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache"))
    script = '''
from pathlib import Path
import json
import healthph_forecasting
from healthph_forecasting import prophet_model
from healthph_forecasting import OutbreakForecaster
from healthph_forecasting.api import create_app
from fastapi.testclient import TestClient
from datetime import date, timedelta
assert Path(healthph_forecasting.__file__).resolve().is_relative_to(Path.cwd())
assert Path(prophet_model.__file__).resolve().is_relative_to(Path.cwd())
rows = [{"date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(), "disease_label": "AURI",
         "post_count": i % 7, "eligible_post_count": 100} for i in range(77)]
with TestClient(create_app()) as client:
    forecaster = OutbreakForecaster()
    for model in ("auto", "prophet"):
        response = client.post("/v1/outbreak/forecast", json={"observations": rows, "model": model})
        assert response.status_code == 200, response.text
        assert response.json() == forecaster.forecast(rows, model=model)
        assert any(row["model"] == "prophet" for row in response.json()["results"][0]["candidate_metrics"])
    assert response.json()["results"][0]["model"] == "prophet"
    print(json.dumps({"version": response.json()["forecast_version"]}))
'''
    env = dict(os.environ, PYTHONPATH="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run([sys.executable, "-c", script], cwd=target, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"version": "sha256:' in result.stdout
