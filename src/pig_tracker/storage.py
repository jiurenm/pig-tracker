from pathlib import Path
from uuid import uuid4

from pig_tracker.config import Settings


class LocalStorage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

    def new_video_id(self) -> str:
        return uuid4().hex

    def video_upload_path(self, video_key: str, filename: str) -> Path:
        directory = self.settings.upload_dir / video_key
        directory.mkdir(parents=True, exist_ok=True)
        return directory / filename

    def tracklet_crop_path(self, tracklet_key: str, frame_number: int) -> Path:
        directory = self.settings.crop_dir / tracklet_key
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{frame_number:06d}.jpg"

    def model_artifact_path(self, version: str) -> Path:
        self.settings.model_dir.mkdir(parents=True, exist_ok=True)
        return self.settings.model_dir / f"{version}.json"

    def export_path(self, video_id: int, suffix: str) -> Path:
        directory = self.settings.export_dir / str(video_id)
        directory.mkdir(parents=True, exist_ok=True)
        return directory / suffix
