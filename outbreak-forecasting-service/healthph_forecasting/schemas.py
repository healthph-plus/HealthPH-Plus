"""HTTP schemas and response invariants shared with standalone tests."""

from datetime import date, timedelta
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .baselines import BASELINES
from .data import MAX_COUNT, prepare_observations
from .engine import CANDIDATES

Count = Annotated[int, Field(strict=True, ge=0, le=MAX_COUNT)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Fingerprint = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
Day = Annotated[str, Field(strict=True, pattern=r"^\d{4}-\d{2}-\d{2}$")]
Label = Literal["AURI", "PN", "TB", "COVID"]
ModelName = Literal["zero", "last_value", "seasonal_naive_7", "mean_7", "ets_add_damped_weekly", "prophet"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Observation(StrictModel):
    date: Day
    disease_label: Label
    post_count: Count
    eligible_post_count: Annotated[int, Field(strict=True, gt=0, le=MAX_COUNT)]


class ForecastRequest(StrictModel):
    observations: Annotated[list[Observation], Field(min_length=77, max_length=1464)]
    model: Literal["auto", "prophet"] = "auto"

    @model_validator(mode="after")
    def complete_history(self):
        prepare_observations([row.model_dump() for row in self.observations])
        return self


class CandidateMetric(StrictModel):
    model: ModelName
    mae: Nonnegative
    rmse: Nonnegative
    n: Literal[21]


class ForecastDay(StrictModel):
    date: Day
    predicted_post_count: Nonnegative


class Diagnostic(StrictModel):
    code: Literal["ETS_EXCLUDED", "ETS_REFIT_FALLBACK", "PROPHET_EXCLUDED", "PROPHET_REFIT_FALLBACK"]
    stage: str
    reason: str


class Surge(StrictModel):
    flag: Annotated[bool, Field(strict=True)]
    rule: Literal["weekly_mean_plus_2_sample_sd_v1"]
    interpretation: str
    historical_week_totals: Annotated[list[Nonnegative], Field(min_length=8, max_length=8)]
    historical_week_mean: Nonnegative
    historical_week_std: Nonnegative
    threshold: Nonnegative
    predicted_week_total: Nonnegative

    @model_validator(mode="after")
    def consistent_threshold(self):
        mean = sum(self.historical_week_totals) / 8
        std = math.sqrt(sum((value - mean) ** 2 for value in self.historical_week_totals) / 7)
        for left, right in ((mean, self.historical_week_mean), (std, self.historical_week_std),
                            (mean + 2 * std, self.threshold)):
            if not math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("surge threshold must match the historical weekly totals")
        if self.flag != (self.predicted_week_total > self.threshold):
            raise ValueError("surge flag must match the threshold")
        return self


class DiseaseForecast(StrictModel):
    disease_label: Label
    model: ModelName
    validation_mae: Nonnegative
    validation_rmse: Nonnegative
    candidate_metrics: Annotated[list[CandidateMetric], Field(min_length=len(BASELINES), max_length=len(CANDIDATES))]
    forecast: Annotated[list[ForecastDay], Field(min_length=7, max_length=7)]
    surge: Surge
    diagnostics: list[Diagnostic]

    @model_validator(mode="after")
    def consistent_selection(self):
        metrics = {row.model: row for row in self.candidate_metrics}
        if len(metrics) != len(self.candidate_metrics) or not set(BASELINES) <= set(metrics):
            raise ValueError("candidate metrics must contain each baseline exactly once")
        selected = metrics.get(self.model)
        if selected is None or selected.mae != self.validation_mae or selected.rmse != self.validation_rmse:
            raise ValueError("selected validation metrics must match the selected model")
        if not math.isclose(sum(day.predicted_post_count for day in self.forecast),
                            self.surge.predicted_week_total, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("weekly forecast total must equal the daily prediction sum")
        return self


class ForecastResponse(StrictModel):
    origin_date: Day
    timezone: Literal["Asia/Manila"]
    horizon_days: Literal[7]
    history_days: Annotated[int, Field(ge=77, le=366)]
    forecast_version: Fingerprint
    input_fingerprint: Fingerprint
    results: Annotated[list[DiseaseForecast], Field(min_length=1, max_length=4)]

    @model_validator(mode="after")
    def aligned_dates(self):
        labels = [row.disease_label for row in self.results]
        if len(set(labels)) != len(labels):
            raise ValueError("disease results must be unique")
        origin = date.fromisoformat(self.origin_date)
        expected = [(origin + timedelta(days=i)).isoformat() for i in range(1, 8)]
        if any([day.date for day in result.forecast] != expected for result in self.results):
            raise ValueError("forecast dates must be the seven days after the origin")
        return self
