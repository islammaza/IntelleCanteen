"""Artifact paths for the submission (production) pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pipeline.config import ARTIFACTS_DIR


@dataclass(frozen=True)
class PipelineLayout:
    name: str
    artifacts_dir: Path
    models_dir: Path
    reports_dir: Path
    calibration_path: Path
    corrections_path: Path
    feature_columns_path: Path
    hyperparams_path: Path

    @property
    def training_report_path(self) -> Path:
        return self.reports_dir / "training_report.json"


LEGACY_LAYOUT = PipelineLayout(
    name="production",
    artifacts_dir=ARTIFACTS_DIR,
    models_dir=ARTIFACTS_DIR / "models",
    reports_dir=ARTIFACTS_DIR / "reports",
    calibration_path=ARTIFACTS_DIR / "quantile_calibration.json",
    corrections_path=ARTIFACTS_DIR / "forecast_corrections.json",
    feature_columns_path=ARTIFACTS_DIR / "feature_columns.json",
    hyperparams_path=ARTIFACTS_DIR / "hyperparams.json",
)
