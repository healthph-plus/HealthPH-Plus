"""FastText inference with keyword overrides or a trained regional model."""

from __future__ import annotations

import csv
import math
import os
import re
from pathlib import Path
from threading import Lock
from typing import Literal, NotRequired, TypedDict

from .cleaning import normalize_text
from .regional import REGIONAL_LABELS, REGIONAL_MODEL_FILENAME, load_regional_policy

ASSET_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGIONAL_MODEL_DIR = ASSET_ROOT / "models" / "regional"
SUPPORTED_LANGUAGES = frozenset({"en", "tl", "ceb", "fil", "ilo", "hil"})
MAX_BATCH_SIZE = 32
MAX_TEXT_CHARACTERS = 10_000
DEFAULT_SECONDARY_MIN_CONFIDENCE = 0.30
PredictionSource = Literal["fasttext", "keyword_override", "regional_fasttext"]


class FastTextPrediction(TypedDict):
    language: str
    confidence: float
    confidence_percentage: float


class Prediction(TypedDict):
    language: str
    cleaned_text: str
    is_supported: bool
    prediction_source: PredictionSource
    fasttext_language: str
    fasttext_confidence: float
    fasttext_confidence_percentage: float
    fasttext_predictions: NotRequired[list[FastTextPrediction]]
    regional_prediction: NotRequired[FastTextPrediction]


def validate_prediction_options(top_k: int, secondary_min_confidence: float) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k not in (1, 2):
        raise ValueError("top_k must be the integer 1 or 2")
    if (isinstance(secondary_min_confidence, bool)
            or not isinstance(secondary_min_confidence, (int, float))
            or not 0 <= secondary_min_confidence <= 1
            or not math.isfinite(secondary_min_confidence)):
        raise ValueError("secondary_min_confidence must be a finite number between 0 and 1")


def clean_valid_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    cleaned = normalize_text(text)
    if not re.search(r"[a-zA-Z]", cleaned):
        raise ValueError("text must contain an ASCII letter after cleaning")
    return cleaned


def load_keyword_pattern(path: Path) -> re.Pattern:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        keywords = {row[0].strip() for row in csv.reader(handle) if row and row[0].strip()}
    if not keywords:
        raise ValueError(f"Language keyword list is empty: {path}")
    alternatives = [re.escape(word).replace(r"\ ", r"\s+")
                    for word in sorted(keywords, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)", re.IGNORECASE)


def _load_model(path: Path):
    import fasttext

    try:
        return fasttext.load_model(str(path))
    except Exception as exc:
        raise RuntimeError(f"Could not load FastText model: {path}") from exc


def _predict_candidates(model, texts: list[str], top_k: int) -> list[list[FastTextPrediction]]:
    # List input avoids FastText 0.9.3's scalar conversion issue with NumPy 2.
    labels, scores = model.predict(texts, k=top_k)
    if len(labels) != len(texts) or len(scores) != len(texts):
        raise RuntimeError("FastText returned an incomplete batch")
    results = []
    for row_labels, row_scores in zip(labels, scores, strict=True):
        if len(row_labels) != top_k or len(row_scores) != top_k:
            raise RuntimeError("FastText returned incomplete predictions")
        candidates: list[FastTextPrediction] = []
        for label, score in zip(row_labels, row_scores, strict=True):
            confidence = float(score)
            if not math.isfinite(confidence):
                raise RuntimeError("FastText returned a non-finite confidence")
            # FastText can slightly exceed 1 due to numerical rounding.
            confidence = min(1.0, max(0.0, confidence))
            candidates.append({
                "language": label.removeprefix("__label__"),
                "confidence": confidence,
                "confidence_percentage": round(confidence * 100, 2),
            })
        results.append(candidates)
    return results


class LanguageDetector:
    """Load assets once and reuse this instance for single or bulk predictions.

    Python bulk calls accept any number of texts, processing 32 at a time.
    HTTP request size limits are enforced by the API, not offline notebooks.
    """

    def __init__(self, model_path: str | Path | None = None,
                 keyword_dir: str | Path | None = None, *,
                 regional_model_dir: str | Path | None = None):
        explicit = model_path if model_path is not None else os.getenv("HEALTHPH_LANGUAGE_MODEL_PATH")
        if explicit is not None:
            selected = Path(explicit).expanduser().resolve()
        else:
            candidates = [ASSET_ROOT / "models" / name for name in ("lid.176.bin", "lid.176.ftz")]
            selected = next((path for path in candidates if path.is_file()), None)
            if selected is None:
                raise FileNotFoundError("FastText model missing. Checked: " + ", ".join(map(str, candidates)))
        if not selected.is_file():
            raise FileNotFoundError(f"FastText model missing: {selected}")
        self.model_path = selected
        regional_dir = (regional_model_dir if regional_model_dir is not None
                        else os.getenv("HEALTHPH_LANGUAGE_REGIONAL_MODEL_DIR"))
        self.regional_model_path = None
        self._regional_policy = None
        self._regional_model = None
        self._patterns = []
        if regional_dir is None:
            keyword_dir = Path(keyword_dir) if keyword_dir is not None else ASSET_ROOT / "keywords"
            self._patterns = [
                (language, load_keyword_pattern(keyword_dir / filename))
                for language, filename in (("hil", "hiligaynon_keywords.csv"), ("ilo", "ilocano_keywords.csv"))
            ]
        else:
            self.regional_model_path = Path(regional_dir).expanduser().resolve() / REGIONAL_MODEL_FILENAME
            self._regional_policy = load_regional_policy(self.regional_model_path, selected)
            self._regional_model = _load_model(self.regional_model_path)
            labels = {label.removeprefix("__label__") for label in self._regional_model.get_labels()}
            if labels != REGIONAL_LABELS:
                raise ValueError(f"Unexpected labels in regional FastText model: {self.regional_model_path}")
        self._model = _load_model(selected)
        self._lock = Lock()

    def predict(self, text: str, *, top_k: int = 1,
                secondary_min_confidence: float = DEFAULT_SECONDARY_MIN_CONFIDENCE) -> Prediction:
        """Optionally include up to two model candidates, independent of overrides."""
        return self.predict_many(
            [text], top_k=top_k, secondary_min_confidence=secondary_min_confidence,
        )[0]

    def predict_many(self, texts: list[str], *, top_k: int = 1,
                     secondary_min_confidence: float = DEFAULT_SECONDARY_MIN_CONFIDENCE) -> list[Prediction]:
        """Apply the score threshold only to the optional second candidate."""
        validate_prediction_options(top_k, secondary_min_confidence)
        if not isinstance(texts, list):
            raise ValueError("texts must be a list of strings")
        # Validate the whole input before inference; never return a partial batch.
        cleaned = [clean_valid_text(text) for text in texts]
        results: list[Prediction] = []
        policy = self._regional_policy
        for start in range(0, len(texts), MAX_BATCH_SIZE):
            batch = cleaned[start:start + MAX_BATCH_SIZE]
            with self._lock:
                general = _predict_candidates(self._model, batch, top_k)
                regional = (_predict_candidates(self._regional_model, batch, 2)
                            if policy is not None and policy.enabled else None)
            for index, (normalized, candidates) in enumerate(zip(batch, general, strict=True)):
                fasttext_language = candidates[0]["language"]
                language = fasttext_language
                source: PredictionSource = "fasttext"
                regional_prediction = None
                if regional is not None and policy is not None:
                    first, second = regional[index]
                    if policy.accepts(normalized, first["language"], first["confidence"], second["confidence"]):
                        language, source = first["language"], "regional_fasttext"
                        regional_prediction = first
                for override, pattern in self._patterns:
                    if pattern.search(texts[start + index]):
                        language, source = override, "keyword_override"
                        break
                result: Prediction = {
                    "language": language,
                    "cleaned_text": normalized,
                    "is_supported": language in SUPPORTED_LANGUAGES,
                    "prediction_source": source,
                    "fasttext_language": fasttext_language,
                    "fasttext_confidence": candidates[0]["confidence"],
                    "fasttext_confidence_percentage": candidates[0]["confidence_percentage"],
                }
                if regional_prediction is not None:
                    result["regional_prediction"] = regional_prediction
                if top_k == 2:
                    result["fasttext_predictions"] = candidates[:1] + [
                        candidate for candidate in candidates[1:]
                        if candidate["confidence"] >= secondary_min_confidence
                    ]
                results.append(result)
        return results
