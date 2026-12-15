"""Validate annotations and prepare reproducible, disjoint multilabel splits."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
from pathlib import Path

LABELS = ("AURI", "PN", "TB", "COVID")
NORMALIZATION = "collapse whitespace and strip; preserve casing and Unicode"
MAX_LENGTH = 128
SPLITS = ("train", "validation", "test")
SHARED_DATASET = Path("data/training_data/gold_standard_final.csv")
SHARED_SCHEMA_VERSION = 2
SHARED_COLUMNS = (
    "id", "post", "annotate", "sentiment_label",
    "misinformation_label", "language", "code_switched", "family_id", "is_synthetic",
    "disease_topic", "example_type", "source_rows",
)
REBUILD = "python -m healthph_plus.training_data build"


def is_shared_training_csv(path):
    """Recognize the default file and renamed copies of the shared dataset."""
    path = Path(path).expanduser()
    if path.name == SHARED_DATASET.name:
        return True
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), ())
    return {"id", "post", "annotate", "sentiment_label", "misinformation_label"}.issubset(columns)


def read_shared_training_csv(path):
    """Verify the CSV against its adjacent manifest and return its raw rows."""
    path = Path(path).expanduser().resolve()
    try:
        manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Shared training dataset is incomplete at {path}. Run {REBUILD}.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid training dataset manifest at {path}. Run {REBUILD}.") from exc

    if (not isinstance(manifest, dict) or manifest.get("schema_version") != SHARED_SCHEMA_VERSION
            or hashlib.sha256(payload).hexdigest() != manifest.get("dataset_sha256")):
        raise ValueError(f"Training dataset manifest version or SHA-256 mismatch at {path}. Run {REBUILD}.")
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    rows = list(reader)
    if (tuple(reader.fieldnames or ()) != SHARED_COLUMNS or len(rows) != manifest.get("rows")
            or any(None in row or None in row.values() for row in rows)):
        raise ValueError(f"Training dataset schema or row count mismatch at {path}. Run {REBUILD}.")
    if manifest.get("disease_label_order") != list(LABELS):
        raise ValueError(f"{path}: unexpected disease label order")
    for index, row in enumerate(rows, 2):
        parse_labels(row["annotate"])
        if any(row[key] not in ("0", "1") for key in ("sentiment_label", "misinformation_label")):
            raise ValueError(f"{path}: row {index}: expected binary sentiment and misinformation labels")
    return rows, manifest


def parse_labels(value: str) -> list[int]:
    try:
        labels = ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError) as exc:
        raise ValueError("annotate must be a list of four binary integers") from exc
    if (not isinstance(labels, list) or len(labels) != len(LABELS)
            or any(type(item) is not int or item not in (0, 1) for item in labels)):
        raise ValueError("annotate must contain four integer zeros/ones in AURI, PN, TB, COVID order")
    return labels


def _annotation(post, value, architecture):
    if not isinstance(post, str) or not post.strip():
        raise ValueError("post must be a nonblank string")
    normalized = " ".join(post.split())
    return {
        "text": normalized if architecture == "xlm-roberta" else post,
        "labels": parse_labels(value),
        "text_fingerprint": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
    }


def _load_shared_annotations(path, architecture):
    rows, manifest = read_shared_training_csv(path)
    records = [
        {**_annotation(row["post"], row["annotate"], architecture),
         "id": row["id"], "family_id": row["family_id"],
         "source_rows": [{"file_index": 0, "csv_row": csv_row}]}
        for csv_row, row in enumerate(rows, 2)
    ]
    return records, {
        **manifest["disease_audit"],
        "sources": [{"path": str(path), "sha256": manifest["dataset_sha256"]}],
        "dataset_rows": len(rows),
        "split_strategy": "runtime_family_disjoint",
    }


def load_annotations(paths, architecture, conflict_policy="reject"):
    """Read the shared disease annotations or deduplicate legacy CSVs."""
    if architecture not in {"electra", "xlm-roberta"}:
        raise ValueError("Unsupported disease architecture")
    if conflict_policy not in {"reject", "exclude"}:
        raise ValueError("Conflict policy must be reject or exclude")
    paths = [Path(path).expanduser().resolve() for path in paths]
    if any(is_shared_training_csv(path) for path in paths):
        if len(paths) != 1:
            raise ValueError("Use a single --data path for the shared dataset.")
        return _load_shared_annotations(paths[0], architecture)
    records, fingerprints, sources, conflicts = [], {}, [], set()
    raw_rows = 0
    for path in paths:
        payload = path.read_bytes()
        sources.append({"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()})
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
        if not reader.fieldnames or not {"post", "annotate"}.issubset(reader.fieldnames):
            raise ValueError(f"{path}: CSV requires post and annotate columns")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path}: duplicate column names")
        for source_row, row in enumerate(reader, 2):
            raw_rows += 1
            location = {"file_index": len(sources) - 1, "csv_row": source_row}
            try:
                record = _annotation(row["post"], row["annotate"], architecture)
            except ValueError as exc:
                raise ValueError(f"{path}: row {source_row}: {exc}") from exc
            fingerprint = record["text_fingerprint"]
            if fingerprint in fingerprints:
                previous = records[fingerprints[fingerprint]]
                if previous["labels"] != record["labels"]:
                    if conflict_policy == "reject":
                        raise ValueError(
                            f"{path}: row {source_row}: conflicting annotations for duplicate post. "
                            "Correct the annotations or use --conflict-policy exclude to exclude the entire post group."
                        )
                    conflicts.add(fingerprint)
                previous["source_rows"].append(location)
                continue
            fingerprints[fingerprint] = len(records)
            records.append({**record, "source_rows": [location]})
    excluded = [{"text_fingerprint": row["text_fingerprint"], "source_rows": row["source_rows"]}
                for row in records if row["text_fingerprint"] in conflicts]
    records = [row for row in records if row["text_fingerprint"] not in conflicts]
    if not records:
        raise ValueError("Dataset is empty or has no consistently annotated posts")
    return records, {
        "sources": sources, "raw_rows": raw_rows, "retained_posts": len(records),
        "duplicate_rows_removed": sum(len(row["source_rows"]) - 1 for row in records),
        "conflicting_posts": len(conflicts), "conflicting_rows_excluded": sum(len(row["source_rows"]) for row in excluded),
        "excluded_conflicts": excluded,
        "retained_posts_over_service_character_limit": sum(len(row["text"]) > 10_000 for row in records),
        "duplicate_identity": NORMALIZATION, "conflict_policy": conflict_policy,
    }


def partition_indices(ids, families, *, test_ids=None, test_size=0.2, validation_size=0, seed=42):
    """Keep siblings together. Explicit test IDs take precedence over test_size."""
    import numpy as np
    from sklearn.model_selection import GroupShuffleSplit

    if len(ids) != len(set(ids)) or not all(ids) or len(ids) != len(families):
        raise ValueError("Expected unique nonblank post IDs and one family entry per post")
    groups = np.asarray([f"family:{family}" if family else f"post:{key}"
                         for key, family in zip(ids, families)])
    indices = np.arange(len(ids))

    def hold_out(pool, fraction):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        keep, held = next(splitter.split(pool, groups=groups[pool]))
        return pool[keep], pool[held]

    if test_ids is None:
        if not 0 < test_size < 1:
            raise ValueError("Test fraction must be between zero and one")
        train, test = hold_out(indices, test_size)
    else:
        chosen = set(test_ids)
        if not chosen or not chosen.issubset(ids):
            raise ValueError("Provide a nonempty selection of known test IDs")
        selected = {group for key, group in zip(ids, groups) if key in chosen}
        mask = np.isin(groups, list(selected))
        train, test = indices[~mask], indices[mask]
        test_size = len(test) / len(ids)
    if not (validation_size >= 0 and validation_size + test_size < 1):
        raise ValueError("Training must retain some data after validation and test selection")
    if validation_size:
        train, validation = hold_out(train, validation_size / (1 - test_size))
        return {"train": train, "validation": validation, "test": test}
    return {"train": train, "test": test}


def _stratify_annotations(records, validation_size, test_size, seed):
    import numpy as np
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    if not (0 < validation_size < 1 and 0 < test_size < 1 and validation_size + test_size < 1):
        raise ValueError("Validation/test fractions must be positive and sum to less than 1")
    if len(records) < 3:
        raise ValueError("Need enough distinct posts for nonempty train, validation, and test splits")
    labels = np.asarray([record["labels"] for record in records])
    try:
        splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        trainval, test = next(splitter.split(np.zeros(len(records)), labels))
        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=validation_size / (1 - test_size), random_state=seed,
        )
        train, validation = next(splitter.split(np.zeros(len(trainval)), labels[trainval]))
    except ValueError as exc:
        raise ValueError("Dataset is too small for the requested split fractions") from exc
    indices = {"train": trainval[train], "validation": trainval[validation], "test": test}
    return {name: [records[int(index)] for index in selected] for name, selected in indices.items()}


def split_annotations(records, validation_size=0.1, test_size=0.1, seed=42, *, test_ids=None):
    """Split shared posts by family, or stratify legacy disease annotations."""
    import numpy as np

    if records and "id" in records[0]:
        indices = partition_indices(
            [row["id"] for row in records], [row["family_id"] for row in records],
            validation_size=validation_size, test_size=test_size, seed=seed, test_ids=test_ids,
        )
        parts = {name: [records[i] for i in selected] for name, selected in indices.items()}
    else:
        if test_ids is not None:
            raise ValueError("Manual test IDs require the shared dataset")
        parts = _stratify_annotations(records, validation_size, test_size, seed)
    for name, rows in parts.items():
        counts = np.asarray([row["labels"] for row in rows]).reshape(-1, 4).sum(axis=0)
        missing = [label for label, count in zip(LABELS, counts) if count == 0 or count == len(rows)]
        if not rows or missing:
            raise ValueError(
                f"{name}: every disease needs positive and negative examples; insufficient support for {missing}. "
                "Add annotated posts or adjust the test selection, split fractions or seed."
            )
    return parts
