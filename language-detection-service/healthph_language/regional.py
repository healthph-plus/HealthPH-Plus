"""Load the decision policy and verify the assets from a regional training run."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

REGIONAL_MODEL_FILENAME = "regional_lid.bin"
REGIONAL_LANGUAGES = frozenset({"ilo", "ceb", "hil"})
REGIONAL_LABELS = REGIONAL_LANGUAGES | {"other"}
WORD_PATTERN = re.compile(r"[a-z]+(?:[-'][a-z]+)*")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class RegionalPolicy:
    enabled: bool
    min_score: float
    min_margin: float
    min_words: int

    def accepts(self, text: str, language: str, score: float, runner_up_score: float) -> bool:
        return (language in REGIONAL_LANGUAGES
                and score >= self.min_score
                and score - runner_up_score >= self.min_margin
                and len(WORD_PATTERN.findall(text)) >= self.min_words)


def load_regional_policy(model_path: Path, fallback_path: Path) -> RegionalPolicy:
    manifest_path = model_path.with_name("manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cleaner = manifest["cleaner"]
        decision = manifest["decision"]
        regional_sha256 = manifest["model_sha256"]
        fallback_sha256 = manifest["inputs"]["general_fasttext"]["sha256"]
        cleaner_sha256 = cleaner["implementation_sha256"]
        enabled = decision["enabled"]
        min_score = decision["min_score"]
        min_margin = decision["min_margin"]
        min_words = decision["min_words"]
        if (manifest["model_file"] != REGIONAL_MODEL_FILENAME
                or set(manifest["labels"]) != REGIONAL_LABELS
                or set(manifest["target_languages"]) != REGIONAL_LANGUAGES
                or cleaner["function"] != "healthph_language.cleaning.normalize_text"
                or cleaner["word_pattern"] != WORD_PATTERN.pattern
                or decision["fallback_field"] != "fasttext_language"):
            raise ValueError("Unexpected model, labels, or preprocessing")
        if (type(enabled) is not bool or type(min_words) is not int or min_words < 1
                or any(type(value) not in (int, float) or not 0 <= value <= 1
                       for value in (min_score, min_margin))):
            raise ValueError("Invalid decision thresholds")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid regional model manifest {manifest_path}: {exc}") from exc

    if file_sha256(model_path) != regional_sha256:
        raise ValueError(f"Regional FastText model checksum mismatch: {model_path}")
    if file_sha256(fallback_path) != fallback_sha256:
        raise ValueError(f"Regional model requires its calibrated general FastText model: {fallback_path}")
    if file_sha256(Path(__file__).with_name("cleaning.py")) != cleaner_sha256:
        raise ValueError("Regional model was trained with a different text cleaner")
    return RegionalPolicy(enabled, min_score, min_margin, min_words)
