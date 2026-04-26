from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PIG_TRACKER_", extra="ignore")

    data_dir: Path = Path("data")
    database_url: str = "sqlite:///data/pig_tracker.db"
    yolo_model: str = "yolov8n.pt"
    detection_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    reid_match_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    reid_ambiguity_margin: float = Field(default=0.05, ge=0.0, le=1.0)

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def crop_dir(self) -> Path:
        return self.data_dir / "crops"

    @property
    def clip_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def export_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models"

    def ensure_directories(self) -> None:
        for path in [
            self.upload_dir,
            self.crop_dir,
            self.clip_dir,
            self.export_dir,
            self.model_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)
