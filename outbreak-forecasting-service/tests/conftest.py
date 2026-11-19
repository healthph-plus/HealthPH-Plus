from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def observations():
    def make(values=None, *, days=77, label="AURI", start=date(2025, 9, 1), eligible=10000):
        values = np.tile(np.arange(1, 8), 11) if values is None else values
        return [{"date": (start + timedelta(days=i)).isoformat(), "disease_label": label,
                 "post_count": int(value), "eligible_post_count": eligible}
                for i, value in enumerate(values[:days])]
    return make
