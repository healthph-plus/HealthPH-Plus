"""Shared, strict observation validation for Python, HTTP, and backtests."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import hashlib
import json
from numbers import Integral
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

LABELS = ("AURI", "PN", "TB", "COVID")
TIMEZONE = "Asia/Manila"
HORIZON = 7
MIN_DAYS = 77
MAX_DAYS = 366
MAX_COUNT = 9_007_199_254_740_991  # Exact in both Python and JavaScript.
FIELDS = {"date", "disease_label", "post_count", "eligible_post_count"}


def local_today():
    return datetime.now(ZoneInfo(TIMEZONE)).date()


@dataclass
class Prepared:
    dates: tuple[date, ...]
    histories: dict[str, np.ndarray]
    records: list[dict]
    fingerprint: str


def prepare_observations(observations, *, today=None):
    """Sort records canonically; never fill gaps, truncate history, or round counts.

    DataFrames are accepted by Python callers, including naive midnight Timestamp
    dates produced by the research aggregator. HTTP uses ISO calendar strings.
    """
    if isinstance(observations, pd.DataFrame):
        observations = observations.to_dict("records")
        for row in observations:
            value = row.get("date")
            if isinstance(value, pd.Timestamp):
                if pd.isna(value) or value.tzinfo is not None or value != value.normalize():
                    raise ValueError("date must be a timezone-naive calendar day at midnight")
                row["date"] = value.date().isoformat()
    if not isinstance(observations, list) or not MIN_DAYS <= len(observations) <= 4 * MAX_DAYS:
        raise ValueError("observations must be a list with 77–1464 daily disease observations")
    today = local_today() if today is None else today
    by_label, totals, seen = {}, {}, set()
    for row in observations:
        if not isinstance(row, Mapping) or set(row) != FIELDS:
            raise ValueError("each observation requires exactly date, disease_label, post_count, eligible_post_count")
        stamp = row["date"]
        if not isinstance(stamp, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", stamp):
            raise ValueError("date must be an ISO YYYY-MM-DD calendar string")
        try:
            day = date.fromisoformat(stamp)
        except ValueError:
            raise ValueError("date must be a valid ISO calendar date") from None
        if day >= today:
            raise ValueError("observations must cover completed days before today in Asia/Manila")
        label = row["disease_label"]
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError(f"disease_label must be one of {LABELS}")
        counts = []
        for field in ("post_count", "eligible_post_count"):
            value = row[field]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not 0 <= value <= MAX_COUNT:
                raise ValueError(f"{field} must be a nonnegative safe integer")
            counts.append(int(value))
        count, eligible = counts
        if eligible == 0:
            raise ValueError("eligible_post_count must be positive; unavailable days cannot become observed zeros")
        if count > eligible:
            raise ValueError("post_count cannot exceed eligible_post_count")
        if (day, label) in seen:
            raise ValueError("duplicate date/disease_label observations are not allowed")
        seen.add((day, label))
        if day in totals and totals[day] != eligible:
            raise ValueError("eligible_post_count must be identical across diseases on each date")
        totals[day] = eligible
        by_label.setdefault(label, {})[day] = count
    calendar, histories, records = None, {}, []
    for label in LABELS:
        if label not in by_label:
            continue
        days = tuple(sorted(by_label[label]))
        if not MIN_DAYS <= len(days) <= MAX_DAYS:
            raise ValueError(f"{label}: expected 77–366 daily observations")
        if days != tuple(days[0] + timedelta(days=i) for i in range(len(days))):
            raise ValueError(f"{label}: history must be contiguous with no missing dates")
        if calendar is not None and calendar != days:
            raise ValueError("all disease histories must cover the same calendar dates")
        calendar = days
        histories[label] = np.array([by_label[label][day] for day in days], dtype=float)
        records.extend({"date": day.isoformat(), "disease_label": label,
                        "post_count": by_label[label][day], "eligible_post_count": totals[day]}
                       for day in days)
    fingerprint = "sha256:" + hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return Prepared(calendar, histories, records, fingerprint)
