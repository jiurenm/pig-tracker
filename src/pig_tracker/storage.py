from pathlib import Path
from uuid import uuid4

from pig_tracker.config import Settings


def safe_path_component(value: str, label: str) -> str:
    component = Path(value).name
    if not component or component in {".", ".."}:
        raise ValueError(f"{label} must not be empty")
    return component


def ensure_under_root(root: Path, candidate: Path) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_root != resolved_candidate and resolved_root not in resolved_candidate.parents:
        raise ValueError(f"path escapes storage root: {candidate}")
    return candidate


class LocalStorage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

    def new_video_id(self) -> str:
        return uuid4().hex

    def video_upload_path(self, video_key: str, filename: str) -> Path:
        safe_video_key = safe_path_component(video_key, "video_key")
        safe_filename = safe_path_component(filename, "filename")
        directory = self.settings.upload_dir / safe_video_key
        directory.mkdir(parents=True, exist_ok=True)
        return ensure_under_root(self.settings.upload_dir, directory / safe_filename)

    def tracklet_crop_path(self, tracklet_key: str, frame_number: int) -> Path:
        safe_tracklet_key = safe_path_component(tracklet_key, "tracklet_key")
        directory = self.settings.crop_dir / safe_tracklet_key
        directory.mkdir(parents=True, exist_ok=True)
        return ensure_under_root(self.settings.crop_dir, directory / f"{frame_number:06d}.jpg")

    def model_artifact_path(self, version: str) -> Path:
        safe_version = safe_path_component(version, "version")
        self.settings.model_dir.mkdir(parents=True, exist_ok=True)
        return ensure_under_root(self.settings.model_dir, self.settings.model_dir / f"{safe_version}.json")

    def export_path(self, video_id: int, suffix: str) -> Path:
        safe_suffix = safe_path_component(suffix, "suffix")
        directory = self.settings.export_dir / str(video_id)
        directory.mkdir(parents=True, exist_ok=True)
        return ensure_under_root(self.settings.export_dir, directory / safe_suffix)
