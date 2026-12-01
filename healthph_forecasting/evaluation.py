"""Frozen-selection, 91-day benchmark; no classifier weights or post text needed."""

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from .data import prepare_observations
from .engine import (CANDIDATES, FIT_LOCK, MODEL_PACKAGES, PROPHET, OutbreakForecaster,
                     refit_model, select_model, surge_details)


def benchmark(observations, *, include_prophet=True):
    """Select using days 1–77 only; score frozen candidates on days 78–91.

    Each test origin refits on already observed history. A failed ETS or Prophet test fit
    uses the validation-selected baseline, with used_model and fallback_days
    recording that policy explicitly. Test actuals never change model selection.
    """
    prepared = prepare_observations(observations)
    if len(prepared.dates) != 91:
        raise ValueError("benchmark requires exactly 91 days per disease")
    engine = OutbreakForecaster()
    candidates = tuple(model for model in CANDIDATES if include_prophet or model != PROPHET)
    selected_models, metrics, predictions, diagnostics, surges = [], [], [], [], []
    with FIT_LOCK:
        for label, values in prepared.histories.items():
            scores, issues = select_model(values[:77], prepared.dates[:77], candidates=candidates)
            diagnostics.extend({"disease_label": label, **issue} for issue in issues)
            selected = scores[0]["model"]
            selected_models.append({"disease_label": label, "model": selected,
                                    "validation_mae": scores[0]["mae"], "validation_rmse": scores[0]["rmse"]})
            for score in scores:
                model = score["model"]
                metrics.append({"split": "validation", "disease_label": label, **score,
                                "is_selected": model == selected, "fallback_days": 0})
                model_rows = []
                for fold, origin in enumerate((77, 84), 1):
                    used_score, forecast, issues = refit_model(
                        values[:origin], prepared.dates[:origin], score, scores, stage=f"test_fold_{fold}",
                    )
                    used = used_score["model"]
                    diagnostics.extend({"disease_label": label, **issue} for issue in issues)
                    model_rows.extend({
                        "split": "test", "fold": fold, "disease_label": label,
                        "origin_date": prepared.dates[origin - 1].isoformat(),
                        "target_date": prepared.dates[origin + step].isoformat(), "horizon": step + 1,
                        "model": model, "used_model": used, "prediction": float(predicted),
                        "actual": float(actual), "is_selected": model == selected,
                    } for step, (predicted, actual) in enumerate(zip(forecast, values[origin:origin + 7])))
                    if model == selected:
                        surges.append({"disease_label": label, "fold": fold,
                                       "origin_date": prepared.dates[origin - 1].isoformat(),
                                       "model": model, "used_model": used,
                                       "actual_week_total": float(values[origin:origin + 7].sum()),
                                       **surge_details(values[:origin], forecast)})
                predictions.extend(model_rows)
                errors = np.array([row["prediction"] - row["actual"] for row in model_rows])
                metrics.append({"split": "test", "disease_label": label, "model": model,
                                "mae": float(np.abs(errors).mean()),
                                "rmse": float(np.sqrt(np.square(errors).mean())), "n": 14,
                                "is_selected": model == selected,
                                "fallback_days": sum(row["used_model"] != model for row in model_rows)})
    start = perf_counter()
    future = engine._forecast(prepared.records, model="auto", candidates=candidates)
    latency = perf_counter() - start
    return {
        "config": {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "initial_train_days": 56, "validation_folds": 3, "test_folds": 2, "horizon_days": 7,
                   "start_date": prepared.dates[0].isoformat(), "end_date": prepared.dates[-1].isoformat(),
                   "selection_cutoff": prepared.dates[76].isoformat(), "timezone": "Asia/Manila",
                   "forecast_version": engine.forecast_version, "input_fingerprint": prepared.fingerprint,
                   "python": platform.python_version(), "platform": platform.platform(),
                   "candidate_order": list(candidates), "packages": {name: version(name) for name in MODEL_PACKAGES},
                   "request_latency_seconds": latency,
                   "interpretation": "Retrospective sampled post counts; no prospective outbreak validation"},
        "selected_models": selected_models, "metrics": metrics, "predictions": predictions,
        "diagnostics": diagnostics, "surges": surges, "forecast": future,
    }


def export_benchmark(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in result.items():
        (output_dir / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        if name in ("selected_models", "metrics", "predictions"):
            with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(value[0]))
                writer.writeheader()
                writer.writerows(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="91-day daily_series.csv")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--exclude-prophet", action="store_true", help="Benchmark only the four baselines and ETS")
    args = parser.parse_args()
    result = benchmark(pd.read_csv(args.input), include_prophet=not args.exclude_prophet)
    export_benchmark(result, args.output_dir)
    print(json.dumps({"output_dir": str(args.output_dir), "selected_models": result["selected_models"],
                      "request_latency_seconds": result["config"]["request_latency_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
