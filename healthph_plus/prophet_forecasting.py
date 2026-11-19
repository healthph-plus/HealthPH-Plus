"""Compare Prophet with the existing 91-day baseline/ETS research benchmark.

Only daily aggregates are read. No NLP models, HTTP services, or raw posts are
needed. The standalone forecasting runtime and its candidate list are unchanged.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
from time import perf_counter
import uuid

import numpy as np
import pandas as pd

from healthph_forecasting.baselines import BASELINES
from healthph_forecasting.data import prepare_observations
from healthph_forecasting.engine import CANDIDATES, FIT_LOCK, ModelFitError, forecast_model
from healthph_forecasting.evaluation import benchmark as baseline_benchmark

PROPHET = "prophet"
MODEL_ORDER = (*CANDIDATES, PROPHET)
SEED = 42
PROPHET_PARAMETERS = {
    "growth": "linear", "seasonality_mode": "additive", "weekly_seasonality": 3,
    "yearly_seasonality": False, "daily_seasonality": False,
    "changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0,
    "n_changepoints": 25, "changepoint_range": 0.8, "scaling": "absmax",
    "mcmc_samples": 0, "uncertainty_samples": 0,
}
SETUP = "Install research dependencies: python -m pip install -r requirements-forecasting-research.txt"
LIMITATIONS = (
    "Retrospective sampled disease-labeled post counts, not clinical cases or outbreak probabilities. "
    "Collection scope and source composition vary. For the default aggregate source, the classifier "
    "was trained after the observation period without a chronological cutoff; this is not prospective "
    "outbreak validation. Highly overlapping disease labels in that corpus require classifier review."
)


def _load_prophet():
    try:
        from prophet import Prophet
        # Check the installed Stan backend before starting the benchmark.
        Prophet(**PROPHET_PARAMETERS)
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(f"Prophet or its Stan backend is unavailable. {SETUP}") from exc
    return Prophet


def prophet_forecast(dates, history):
    """Fit on the supplied origin history and return seven clipped point forecasts."""
    Prophet = _load_prophet()
    values = np.asarray(history, dtype=float)
    stamps = pd.DatetimeIndex(dates)
    if (values.ndim != 1 or len(values) < 2 or len(stamps) != len(values)
            or not np.isfinite(values).all() or (values < 0).any()
            or stamps.hasnans or stamps.tz is not None
            or not stamps.equals(stamps.normalize())
            or not stamps.equals(pd.date_range(stamps[0], periods=len(stamps), freq="D"))):
        raise ValueError("Prophet requires aligned, contiguous daily dates and finite nonnegative history")
    future = pd.date_range(stamps[-1] + pd.Timedelta(days=1), periods=7, freq="D")
    try:
        model = Prophet(**PROPHET_PARAMETERS)
        model.fit(pd.DataFrame({"ds": stamps, "y": values}), seed=SEED)
        forecast = model.predict(pd.DataFrame({"ds": future}))
        predicted = forecast["yhat"].to_numpy(dtype=float)
        if not pd.DatetimeIndex(forecast["ds"]).equals(future):
            raise ModelFitError("misaligned_prediction_dates")
        if predicted.shape != (7,) or not np.isfinite(predicted).all():
            raise ModelFitError("nonfinite_or_invalid_predictions")
        return np.maximum(predicted, 0.0)
    except ModelFitError:
        raise
    except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ModelFitError(f"{type(exc).__name__}: {exc}") from exc


def _metric(rows, *, split, label, expected):
    good = [row for row in rows if row["prediction"] is not None]
    complete = len(good) == expected
    errors = np.array([row["prediction"] - row["actual"] for row in good])
    return {"split": split, "disease_label": label, "model": PROPHET,
            "mae": float(np.abs(errors).mean()) if complete else None,
            "rmse": float(np.sqrt(np.square(errors).mean())) if complete else None,
            "n": len(good), "expected_n": expected, "is_selected": False,
            "fallback_days": 0, "status": "complete" if complete else "incomplete"}


def benchmark(observations):
    """Add Prophet, freeze validation selection, and refit that winner for the demo.

    Validation uses origins 56/63/70; testing uses 77/84. A failed Prophet fold
    retains explicit null predictions and incomplete metrics, never a substitute
    baseline. Existing ETS fallback behavior is preserved, including used_model.
    """
    prepared = prepare_observations(observations)
    if len(prepared.dates) != 91:
        raise ValueError("Prophet comparison requires exactly 91 days per disease")
    _load_prophet()
    started = perf_counter()
    original = baseline_benchmark(prepared.records)
    baseline_seconds = perf_counter() - started
    metrics = [{**row, "expected_n": row["n"], "status": "complete"}
               for row in original["metrics"]]
    predictions = [{**row, "status": "complete"} for row in original["predictions"]]
    diagnostics = list(original["diagnostics"])
    timings, validation_predictions, forecast_rows, selections = [], [], [], []

    def fit(label, dates, values, split, fold, model):
        start = perf_counter()
        status = "complete"
        try:
            return (prophet_forecast(dates, values) if model == PROPHET
                    else forecast_model(values, model))
        except ModelFitError as exc:
            status = "failed"
            diagnostics.append({"disease_label": label, "model": model,
                                "code": "PROPHET_FIT_FAILED" if model == PROPHET else "DEMONSTRATION_FIT_FAILED",
                                "stage": f"{split}_fold_{fold}", "reason": str(exc)})
            return None
        finally:
            timings.append({"disease_label": label, "model": model, "split": split, "fold": fold,
                            "train_days": len(values), "seconds": perf_counter() - start, "status": status})

    def rows_for(label, values, split, fold, origin, predicted, status):
        return [{"split": split, "fold": fold, "disease_label": label,
                 "origin_date": prepared.dates[origin - 1].isoformat(),
                 "target_date": prepared.dates[origin + step].isoformat(), "horizon": step + 1,
                 "model": PROPHET, "used_model": PROPHET if predicted is not None else None,
                 "prediction": float(predicted[step]) if predicted is not None else None,
                 "actual": float(values[origin + step]), "is_selected": False, "status": status}
                for step in range(7)]

    with FIT_LOCK:
        for label, values in prepared.histories.items():
            validation = []
            for fold, origin in enumerate((56, 63, 70), 1):
                predicted = fit(label, prepared.dates[:origin], values[:origin], "validation", fold, PROPHET)
                validation.extend(rows_for(label, values, "validation", fold, origin, predicted,
                                           "complete" if predicted is not None else "failed"))
            validation_predictions.extend(validation)
            score = _metric(validation, split="validation", label=label, expected=21)
            metrics.append(score)
            # Freeze selection before reading this disease's test-week targets.
            candidates = [row for row in metrics if row["disease_label"] == label
                          and row["split"] == "validation" and row["status"] == "complete"]
            best = min(candidates, key=lambda row: (row["mae"], row["rmse"], MODEL_ORDER.index(row["model"])))
            selected = best["model"]
            test_rows = []
            for fold, origin in enumerate((77, 84), 1):
                predicted = (fit(label, prepared.dates[:origin], values[:origin], "test", fold, PROPHET)
                             if score["status"] == "complete" else None)
                status = ("excluded" if score["status"] != "complete" else
                          "complete" if predicted is not None else "failed")
                test_rows.extend(rows_for(label, values, "test", fold, origin, predicted, status))
            predictions.extend(test_rows)
            test_score = _metric(test_rows, split="test", label=label, expected=14)
            if score["status"] != "complete":
                test_score["status"] = "excluded"
            metrics.append(test_score)

            # Use the validation-frozen winner, unlike the API's full-history reselection.
            predicted = fit(label, prepared.dates, values, "demonstration", 1, selected)
            used = selected
            if predicted is None and selected in CANDIDATES and selected not in BASELINES:
                used = min((row for row in candidates if row["model"] in BASELINES),
                           key=lambda row: (row["mae"], row["rmse"], MODEL_ORDER.index(row["model"])))["model"]
                predicted = fit(label, prepared.dates, values, "demonstration", 1, used)
                diagnostics.append({"disease_label": label, "model": selected, "used_model": used,
                                    "code": "ETS_REFIT_FALLBACK", "stage": "demonstration",
                                    "reason": "selected ETS fit failed; used best validation baseline"})
            selections.append({"disease_label": label, "model": selected,
                               "validation_mae": best["mae"], "validation_rmse": best["rmse"],
                               "test_status": next(row["status"] for row in metrics if row["split"] == "test"
                                                   and row["disease_label"] == label and row["model"] == selected),
                               "demonstration_status": "complete" if predicted is not None else "failed"})
            for step in range(7):
                forecast_rows.append({"disease_label": label, "origin_date": prepared.dates[-1].isoformat(),
                                      "target_date": (prepared.dates[-1] + timedelta(days=step + 1)).isoformat(),
                                      "horizon": step + 1, "model": selected,
                                      "used_model": used if predicted is not None else None,
                                      "prediction": float(predicted[step]) if predicted is not None else None,
                                      "actual": None, "split": "demonstration", "is_selected": True,
                                      "status": "complete" if predicted is not None else "failed"})

    chosen = {row["disease_label"]: row["model"] for row in selections}
    for row in [*metrics, *predictions, *validation_predictions]:
        row["is_selected"] = row["model"] == chosen[row["disease_label"]]
    package_names = ("numpy", "pandas", "scipy", "statsmodels", "prophet", "cmdstanpy",
                     "holidays", "stanio", "matplotlib", "tqdm")
    source_files = [Path(__file__).resolve(), *[Path(__file__).resolve().parents[1] / "healthph_forecasting" / name
                                    for name in ("baselines.py", "data.py", "engine.py", "evaluation.py")]]
    config = {key: value for key, value in original["config"].items() if key != "request_latency_seconds"}
    config.update({"status": "complete" if all(row["status"] == "complete" for row in metrics)
                   and all(row["status"] == "complete" for row in forecast_rows) else "incomplete",
                   "candidate_order": list(MODEL_ORDER), "prophet_parameters": PROPHET_PARAMETERS.copy(),
                   "seed": SEED, "packages": {name: version(name) for name in package_names},
                   "selection": "pooled validation MAE, then RMSE, then candidate_order; frozen before test",
                   "demonstration_selection": "refit validation-frozen winner on all 91 observed days",
                   "baseline_ets_benchmark_seconds": baseline_seconds,
                   "experiment_seconds": perf_counter() - started, "interpretation": LIMITATIONS,
                   "source_sha256": {str(path.relative_to(Path(__file__).resolve().parents[1])):
                                     hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}})
    folds = [{"split": split, "fold": fold, "train_days": origin,
              "train_start": prepared.dates[0].isoformat(), "origin_date": prepared.dates[origin - 1].isoformat(),
              "target_start": (prepared.dates[origin - 1] + timedelta(days=1)).isoformat(),
              "target_end": (prepared.dates[origin - 1] + timedelta(days=7)).isoformat()}
             for split, origins in (("validation", (56, 63, 70)), ("test", (77, 84)), ("demonstration", (91,)))
             for fold, origin in enumerate(origins, 1)]
    return {"config": config, "daily_series": prepared.records, "folds": folds, "metrics": metrics,
            "selected_models": selections, "predictions": predictions,
            "prophet_validation_predictions": validation_predictions, "forecast": forecast_rows,
            "diagnostics": diagnostics, "fit_timings": timings}


def _save_chart(fig, output_path, *, show):
    import matplotlib.pyplot as plt

    with plt.rc_context({"svg.fonttype": "none"}):
        for suffix in ("png", "svg"):
            fig.savefig(output_path.with_suffix(f".{suffix}"), dpi=300,
                        bbox_inches="tight", facecolor="white")
    if show:
        from IPython.display import display
        display(fig)
    plt.close(fig)


def _charts(result, directory, *, show):
    import matplotlib.pyplot as plt

    labels = [row["disease_label"] for row in result["selected_models"]]
    metrics = pd.DataFrame(result["metrics"])
    fig, axes = plt.subplots(len(labels), 2, figsize=(15, 3.5 * len(labels)), squeeze=False, layout="constrained")
    for row_axes, label in zip(axes, labels):
        for ax, metric in zip(row_axes, ("mae", "rmse")):
            for offset, split, color in ((-0.2, "validation", "#E69F00"), (0.2, "test", "#009E73")):
                frame = metrics.loc[metrics.disease_label.eq(label) & metrics.split.eq(split)]
                frame = frame.set_index("model").reindex(MODEL_ORDER)
                ax.bar(np.arange(len(MODEL_ORDER)) + offset, frame[metric], width=0.4, label=split, color=color)
            ax.set_xticks(np.arange(len(MODEL_ORDER)), MODEL_ORDER, rotation=25, ha="right")
            ax.set(title=f"{label}: {metric.upper()}", ylabel="Posts/day", ylim=(0, None))
            ax.grid(axis="y", alpha=0.2)
            ax.legend()
    fig.suptitle("Chronological model comparison; missing bars indicate unavailable scores (see metrics)")
    _save_chart(fig, directory / "model_comparison", show=show)

    fig, axes = plt.subplots(len(labels), 1, figsize=(14, 3.5 * len(labels)), squeeze=False, layout="constrained")
    for ax, label in zip(axes.flat, labels):
        actuals = [r for r in result["daily_series"] if r["disease_label"] == label]
        ax.plot(pd.to_datetime([r["date"] for r in actuals]), [r["post_count"] for r in actuals],
                color="black", label="Observed sampled posts")
        for model in MODEL_ORDER:
            rows = [r for r in result["predictions"] if r["disease_label"] == label and r["model"] == model]
            if rows:
                ax.plot(pd.to_datetime([r["target_date"] for r in rows]),
                        [np.nan if r["prediction"] is None else r["prediction"] for r in rows], label=model, alpha=0.8)
        future = [r for r in result["forecast"] if r["disease_label"] == label]
        ax.plot(pd.to_datetime([r["target_date"] for r in future]),
                [np.nan if r["prediction"] is None else r["prediction"] for r in future],
                "o--", color="#CC79A7", label=f"Unscored demo ({future[0]['model']})")
        ax.axvline(pd.Timestamp(result["config"]["selection_cutoff"]), color="gray", linestyle=":")
        ax.set(title=label, ylabel="Sampled posts", xlabel="Posting date (Asia/Manila)", ylim=(0, None))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, ncol=3)
    fig.suptitle("Held-out seven-day forecasts and validation-frozen demonstration; not case forecasts")
    _save_chart(fig, directory / "held_out_forecasts", show=show)


def export_comparison(result, output_dir, *, show=False):
    """Write to a new directory; never replace an earlier experiment."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in result.items():
        (directory / f"{name}.json").write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if isinstance(value, list):
            fields = list(dict.fromkeys(key for row in value for key in row)) or [
                "disease_label", "model", "code", "stage", "reason"]
            with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(value)
    _charts(result, directory, show=show)
    lines = ["# Prophet retrospective comparison", "", f"Experiment status: **{result['config']['status']}**.", "",
             "Selection uses three validation weeks; test errors use two later weekly origins. "
             "The final demonstration refits the validation-frozen winner. Errors are posts per day.", "",
             "| Disease | Candidate | Validation MAE | Test MAE | Test RMSE | Selected | Test status |",
             "| --- | --- | ---: | ---: | ---: | --- | --- |"]
    lookup = {(r["disease_label"], r["model"]): r for r in result["metrics"] if r["split"] == "test"}
    def number(value):
        return "unavailable" if value is None else f"{value:.3f}"
    for row in result["metrics"]:
        if row["split"] != "validation":
            continue
        test = lookup[(row["disease_label"], row["model"])]
        lines.append(f"| {row['disease_label']} | {row['model']} | {number(row['mae'])} | {number(test['mae'])} | "
                     f"{number(test['rmse'])} | {'yes' if row['is_selected'] else ''} | {test['status']} |")
    winners = result["selected_models"]
    selected_count = sum(row["model"] == PROPHET for row in winners)
    outcomes = {"lower": [], "higher": [], "equal": [], "unavailable": []}
    for winner in winners:
        label = winner["disease_label"]
        existing = min((row for row in result["metrics"] if row["split"] == "validation"
                        and row["disease_label"] == label and row["model"] != PROPHET),
                       key=lambda row: (row["mae"], row["rmse"], MODEL_ORDER.index(row["model"])))
        prophet_mae = lookup[(label, PROPHET)]["mae"]
        old_mae = lookup[(label, existing["model"])]["mae"]
        outcome = ("unavailable" if prophet_mae is None else "lower" if prophet_mae < old_mae
                   else "higher" if prophet_mae > old_mae else "equal")
        outcomes[outcome].append(label)
    interpretation = f"Validation selected Prophet for {selected_count} of {len(winners)} disease series. "
    for outcome in ("lower", "higher", "equal"):
        if outcomes[outcome]:
            interpretation += (f"Prophet's held-out MAE was {outcome} compared with the validation-selected "
                               f"baseline/ETS candidate for {', '.join(outcomes[outcome])}. ")
    if outcomes["unavailable"]:
        interpretation += f"Prophet's held-out comparison was unavailable for {', '.join(outcomes['unavailable'])}. "
    lines.extend(["", interpretation, "", "Prophet is evaluated with one fixed configuration; it is not required to win. "
                  "Incomplete Prophet folds have null aggregate scores; ETS baseline substitutions are "
                  "identified by `used_model` and `fallback_days`.", "", LIMITATIONS, "",
                  "See [configuration and provenance](config.json), [metrics](metrics.csv), "
                  "[predictions](predictions.csv), [diagnostics](diagnostics.json), and [fit timings](fit_timings.csv).", "",
                  "![Model errors](model_comparison.svg)", "", "![Held-out forecasts](held_out_forecasts.svg)", ""])
    (directory / "README.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = [{"path": path.name, "bytes": path.stat().st_size,
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in sorted(directory.iterdir()) if path.is_file()]
    (directory / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def default_output_dir():
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    return Path(__file__).resolve().parents[1] / "reports/forecasting/prophet" / run_id


def run_comparison(input_path, output_dir, *, show=False):
    """Read an immutable CSV snapshot, benchmark it, and export its provenance."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    input_path = Path(input_path).resolve()
    contents = input_path.read_bytes()
    result = benchmark(pd.read_csv(io.BytesIO(contents)))
    result["config"].update(input_path=str(input_path), input_sha256=hashlib.sha256(contents).hexdigest())
    source_config = input_path.parent / "run_config.json"
    if source_config.is_file():
        contents = source_config.read_bytes()
        result["config"]["aggregate_source_config"] = json.loads(contents)
        result["config"]["aggregate_source_config_sha256"] = hashlib.sha256(contents).hexdigest()
    export_comparison(result, output_dir, show=show)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="91-day daily_series.csv")
    parser.add_argument("--output-dir", required=True, type=Path, help="New experiment directory")
    args = parser.parse_args()
    result = run_comparison(args.input, args.output_dir)
    print(json.dumps({"output_dir": str(args.output_dir), "status": result["config"]["status"],
                      "selected_models": result["selected_models"]}, indent=2))
    if result["config"]["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
