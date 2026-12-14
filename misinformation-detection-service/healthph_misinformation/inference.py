"""Offline CPU inference for the notebook's XLM-RoBERTa misinformation model."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = {0: "not_misinformation", 1: "misinformation"}
MODEL_INPUT = "post text with whitespace collapsed and Unicode, case, and punctuation preserved"
MAX_TEXT_CHARACTERS = 10_000
MAX_BATCH_SIZE = 32
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "model"
MODEL_SUBDIR = Path("xlmr/model")
REQUIRED_MODEL_FILES = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")
OPTIONAL_TOKENIZER_FILES = ("sentencepiece.bpe.model", "special_tokens_map.json", "added_tokens.json")
RUN_CONFIG = Path("run_config.json")
THRESHOLDS = Path("thresholds.json")


def validate_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if len(text) > MAX_TEXT_CHARACTERS:
        raise ValueError(f"text must contain at most {MAX_TEXT_CHARACTERS} characters")
    return text


def inference_files(root: Path) -> tuple[Path, ...]:
    """Paths relative to a notebook run or its exported bundle."""
    required = (RUN_CONFIG, THRESHOLDS, *(MODEL_SUBDIR / name for name in REQUIRED_MODEL_FILES))
    missing = [str(path) for path in required if not (root / path).is_file()]
    if missing:
        raise ValueError(f"Missing XLM-R misinformation artifacts in {root}: {', '.join(missing)}")
    optional = tuple(
        MODEL_SUBDIR / name for name in OPTIONAL_TOKENIZER_FILES
        if (root / MODEL_SUBDIR / name).is_file()
    )
    return required + optional


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unable to read misinformation metadata from {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _model_settings(root: Path) -> tuple[int, float]:
    expected_labels = {str(key): name for key, name in LABELS.items()}
    run = _read_json(root / RUN_CONFIG)
    xlmr = run.get("xlmr")
    if (run.get("label_mapping") != expected_labels
            or run.get("model_input") != MODEL_INPUT or not isinstance(xlmr, dict)):
        raise ValueError("Run metadata must match the notebook's XLM-R misinformation classifier")

    config = _read_json(root / MODEL_SUBDIR / "config.json")
    if (config.get("model_type") != "xlm-roberta"
            or config.get("architectures") != ["XLMRobertaForSequenceClassification"]
            or config.get("id2label") != expected_labels
            or config.get("label2id") != {name: key for key, name in LABELS.items()}
            or config.get("num_labels", 2) != 2
            or config.get("problem_type") not in (None, "single_label_classification")):
        raise ValueError("Model configuration must match the binary XLM-R misinformation labels")

    max_length = xlmr.get("max_length")
    max_positions = config.get("max_position_embeddings")
    padding_idx = config.get("pad_token_id")
    # XLM-R position IDs start at padding_idx + 1 for non-padding tokens.
    if (type(max_length) is not int or max_length < 2 or type(max_positions) is not int
            or type(padding_idx) is not int or padding_idx < 0
            or max_length > max_positions - padding_idx - 1):
        raise ValueError("XLM-R max_length must allow special tokens and fit the position embeddings")

    threshold = _read_json(root / THRESHOLDS).get("xlmr")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("The xlmr threshold in thresholds.json must be a finite probability in [0, 1]")
    return max_length, float(threshold)


def _model_version(root: Path, paths: tuple[Path, ...], max_length: int, threshold: float) -> str:
    digest = hashlib.sha256(b"healthph-xlmr-misinformation-inference-v1\0")
    digest.update(json.dumps({
        "max_length": max_length, "threshold": threshold, "normalization": MODEL_INPUT,
    }, sort_keys=True).encode())
    for path in sorted(paths):
        if path in (RUN_CONFIG, THRESHOLDS):
            continue
        with (root / path).open("rb") as artifact:
            file_digest = hashlib.file_digest(artifact, "sha256").digest()
        digest.update(path.as_posix().encode() + b"\0" + file_digest)
    return "sha256:" + digest.hexdigest()


class MisinformationPredictor:
    """Load an XLM-R misinformation bundle once and reuse it across requests."""

    def __init__(self, artifact_dir: str | Path | None = None):
        self.artifact_dir = Path(
            artifact_dir if artifact_dir is not None else
            os.environ.get("HEALTHPH_MISINFORMATION_ARTIFACT_DIR", DEFAULT_ARTIFACT_DIR)
        ).expanduser().resolve()
        paths = inference_files(self.artifact_dir)
        self.max_length, self.threshold = _model_settings(self.artifact_dir)

        model_dir = self.artifact_dir / MODEL_SUBDIR
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False, use_fast=True,
        )
        self.model, loading_info = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, output_loading_info=True,
        )
        if any(loading_info.get(key) for key in (
            "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
        )):
            raise ValueError(f"Checkpoint weights do not match model configuration: {loading_info}")
        if len(self.tokenizer) != self.model.get_input_embeddings().num_embeddings:
            raise ValueError("Tokenizer vocabulary size does not match model embeddings")
        for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if getattr(self.tokenizer, name) != getattr(self.model.config, name):
                raise ValueError(f"Tokenizer {name} does not match model configuration")
        if not self.tokenizer.is_fast or self.max_length > self.tokenizer.model_max_length:
            raise ValueError("Tokenizer must support fast encoding and the saved token limit")

        self.model.to("cpu").eval()
        self.model_version = _model_version(self.artifact_dir, paths, self.max_length, self.threshold)
        self._lock = threading.Lock()

    def predict(self, text: str) -> dict:
        return self.predict_many([text])[0]

    def predict_many(self, texts: list[str]) -> list[dict]:
        if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_BATCH_SIZE:
            raise ValueError(f"texts must be a list containing 1–{MAX_BATCH_SIZE} texts")
        normalized = [re.sub(r"\s+", " ", validate_text(text)).strip() for text in texts]
        with self._lock, torch.inference_mode():
            encoded = self.tokenizer(
                normalized, padding=True, truncation=True, max_length=self.max_length,
                return_tensors="pt",
            )
            logits = self.model(**encoded).logits
            if logits.shape != (len(texts), len(LABELS)) or not torch.isfinite(logits).all():
                raise RuntimeError("Model returned invalid misinformation logits")
            probabilities = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()

        results = []
        for probability in probabilities:
            label = int(probability >= self.threshold)
            results.append({
                "predicted_label": label,
                "predicted_label_name": LABELS[label],
                "misinformation_probability": probability,
                "threshold_used": self.threshold,
                "model_version": self.model_version,
            })
        return results
