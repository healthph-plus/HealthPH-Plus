"""Refresh the generated runtime inside the standalone handoff folder."""

from pathlib import Path
import shutil

from .engine import RUNTIME_FILES


def vendor_runtime(service):
    service = Path(service).resolve()
    if not (service / "requirements-inference.txt").is_file():
        raise ValueError("Not an outbreak forecasting service folder")
    target = service / "healthph_forecasting"
    target.mkdir(exist_ok=True)
    for name in RUNTIME_FILES:
        shutil.copy2(Path(__file__).parent / name, target / name)
    (target / "GENERATED.txt").write_text(
        "Generated from the repository healthph_forecasting package. Do not edit this copy.\n"
        "Refresh from the repository root: python -m healthph_forecasting.vendor\n", encoding="utf-8",
    )


if __name__ == "__main__":
    vendor_runtime(Path(__file__).resolve().parents[1] / "outbreak-forecasting-service")
