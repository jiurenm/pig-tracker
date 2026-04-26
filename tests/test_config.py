from pathlib import Path

from pig_tracker.config import Settings


def test_settings_create_storage_directories(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", database_url="sqlite:///test.db")

    settings.ensure_directories()

    assert settings.upload_dir == tmp_path / "data" / "uploads"
    assert settings.upload_dir.exists()
    assert settings.crop_dir.exists()
    assert settings.clip_dir.exists()
    assert settings.export_dir.exists()
    assert settings.model_dir.exists()
