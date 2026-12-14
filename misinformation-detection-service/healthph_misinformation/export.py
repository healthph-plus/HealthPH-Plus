"""Export a validated inference bundle from a saved misinformation notebook run."""

from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .inference import DEFAULT_ARTIFACT_DIR, MisinformationPredictor, inference_files

WARMUP_TEXT = "Can pneumonia affect just one lung?"


def export_model_bundle(
    source_dir: str | Path, target_dir: str | Path = DEFAULT_ARTIFACT_DIR,
) -> Path:
    source = Path(source_dir).expanduser().resolve()
    target = Path(target_dir).expanduser().resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Source and target bundle directories must not overlap")
    paths = inference_files(source)
    if target.exists():
        if all((target / path).is_file() and filecmp.cmp(source / path, target / path, shallow=False)
               for path in paths) and inference_files(target) == paths:
            MisinformationPredictor(target).predict(WARMUP_TEXT)
            return target
        raise FileExistsError(f"Bundle already exists at {target}. Choose a different --target-dir.")

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".misinformation-export-", dir=target.parent) as temporary:
        stage = Path(temporary) / "bundle"
        for path in paths:
            destination = stage / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / path, destination)
        MisinformationPredictor(stage).predict(WARMUP_TEXT)
        stage.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a saved XLM-RoBERTa misinformation bundle")
    parser.add_argument("source_dir", help="Notebook run root containing thresholds.json and xlmr/model/")
    parser.add_argument("--target-dir", default=str(DEFAULT_ARTIFACT_DIR))
    args = parser.parse_args()
    print(f"Exported misinformation model to {export_model_bundle(args.source_dir, args.target_dir)}")


if __name__ == "__main__":
    main()
