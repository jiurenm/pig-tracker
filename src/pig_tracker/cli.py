from pathlib import Path

import typer

from pig_tracker.config import Settings

app = typer.Typer(help="Pig tracking processing tools.")


@app.callback()
def main() -> None:
    """Pig tracking command line interface."""


def settings_for_data_dir(data_dir: Path) -> Settings:
    return Settings(data_dir=data_dir, database_url=f"sqlite:///{data_dir / 'pig_tracker.db'}")


def build_processor(data_dir: Path, use_fake: bool = False):
    from pig_tracker.detector import FakeDetector
    from pig_tracker.pipeline import VideoProcessor
    from pig_tracker.storage import LocalStorage
    from pig_tracker.tracker import BoTSORTTracker, SimpleIoUTracker

    settings = settings_for_data_dir(data_dir)
    storage = LocalStorage(settings)

    if use_fake:
        detector = FakeDetector()
        tracker = SimpleIoUTracker()
    else:
        from pig_tracker.detector import YOLOv8Detector

        detector = YOLOv8Detector(settings.yolo_model, settings.detection_confidence)
        tracker = BoTSORTTracker()

    return VideoProcessor(detector, tracker, storage)


@app.command()
def process(
    video_id: int,
    data_dir: Path = Path("data"),
    fake: bool = False,
) -> None:
    from sqlmodel import Session

    from pig_tracker.db import create_db_and_tables, engine_from_settings

    settings = settings_for_data_dir(data_dir)
    engine = engine_from_settings(settings)
    create_db_and_tables(engine)
    processor = build_processor(data_dir=data_dir, use_fake=fake)

    with Session(engine) as session:
        processor.process(session, video_id)


@app.command()
def export_video(
    video_id: int,
    data_dir: Path = Path("data"),
) -> None:
    from sqlmodel import Session

    from pig_tracker.db import create_db_and_tables, engine_from_settings
    from pig_tracker.exports import ExportService
    from pig_tracker.storage import LocalStorage

    settings = settings_for_data_dir(data_dir)
    engine = engine_from_settings(settings)
    create_db_and_tables(engine)
    storage = LocalStorage(settings)

    with Session(engine) as session:
        output_path = ExportService(storage).export_annotated_video(session, video_id)

    typer.echo(str(output_path))
