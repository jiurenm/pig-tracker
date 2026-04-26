from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from sqlmodel import Session

from pig_tracker.api import create_app
from pig_tracker.config import Settings
from pig_tracker.detector import FakeDetector
from pig_tracker.pipeline import VideoProcessor
from pig_tracker.storage import LocalStorage
from pig_tracker.tracker import SimpleIoUTracker


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def create_sample_avi(path: Path) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 64))
    assert writer.isOpened()
    try:
        for value in (0, 32):
            frame = np.full((64, 64, 3), value, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    assert path.exists() and path.stat().st_size > 0
    return path.read_bytes()


async def test_upload_process_list_and_confirm_tracklet_smoke(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        database_url=f"sqlite:///{tmp_path / 'smoke.db'}",
    )
    app = create_app(settings)
    sample_bytes = create_sample_avi(tmp_path / "sample.avi")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        upload_response = await client.post(
            "/videos",
            files={"file": ("sample.avi", sample_bytes, "video/x-msvideo")},
        )
        assert upload_response.status_code == 201
        video_id = upload_response.json()["id"]

        with Session(app.state.engine) as session:
            VideoProcessor(
                FakeDetector(),
                SimpleIoUTracker(),
                LocalStorage(settings),
            ).process(session, video_id)

        tracklets_response = await client.get("/tracklets")
        assert tracklets_response.status_code == 200
        tracklets = tracklets_response.json()
        assert len(tracklets) == 1

        confirm_response = await client.post(
            f"/tracklets/{tracklets[0]['id']}/confirm",
            json={"pig_name": "Pig_001"},
        )

    assert confirm_response.status_code == 200
    assert confirm_response.json()["review_status"] == "confirmed"
