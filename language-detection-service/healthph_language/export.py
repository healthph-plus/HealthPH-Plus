"""Export a trained regional language bundle into the standalone service."""

from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .detector import DEFAULT_REGIONAL_MODEL_DIR, LanguageDetector
from .regional import REGIONAL_MODEL_FILENAME

BUNDLE_FILES = (REGIONAL_MODEL_FILENAME, "manifest.json", "metrics.json")


def export_model_bundle(source_dir: str | Path, target_dir: str | Path = DEFAULT_REGIONAL_MODEL_DIR) -> Path:
    """Copy and verify the notebook outputs before publishing the bundle."""
    source = Path(source_dir).expanduser().resolve()
    target = Path(target_dir).expanduser().resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Source and target bundle directories must not overlap")

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".language-export-", dir=target.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        for name in BUNDLE_FILES:
            shutil.copy2(source / name, stage / name)
        detector = LanguageDetector(regional_model_dir=stage)
        detector.predict_many(["May hilanat ako halin sang kahapon.", "ubo"])
        if target.exists():
            if all((target / name).is_file() and filecmp.cmp(stage / name, target / name, shallow=False)
                   for name in BUNDLE_FILES):
                return target
            raise FileExistsError(f"Bundle already exists at {target}. Choose a different --target-dir.")
        stage.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a completed regional language notebook run")
    parser.add_argument("source_dir", help="Notebook run containing the regional model and its manifest")
    parser.add_argument("--target-dir", default=str(DEFAULT_REGIONAL_MODEL_DIR))
    args = parser.parse_args()
    print(f"Exported regional language model to {export_model_bundle(args.source_dir, args.target_dir)}")


if __name__ == "__main__":
    main()
