from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def dataset_path(self) -> Path:
        return self.data_dir / "SMSSpamCollection"

    @property
    def model_path(self) -> Path:
        return self.models_dir / "spam_pipeline.joblib"


def get_paths() -> Paths:
    project_root = Path(__file__).resolve().parents[2]
    return Paths(project_root=project_root)
