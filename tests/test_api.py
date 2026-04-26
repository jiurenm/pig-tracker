from pathlib import Path

import httpx
import pytest

from pig_tracker.api import create_app
from pig_tracker.config import Settings


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def make_app(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "data",
        database_url=f"sqlite:///{tmp_path / 'api.db'}",
    )
    return create_app(settings)


async def upload_video(client: httpx.AsyncClient) -> dict:
    response = await client.post(
        "/videos",
        files={"file": ("sample.avi", b"fake avi bytes", "video/x-msvideo")},
    )
    assert response.status_code == 201
    return response.json()


async def test_upload_video_creates_record(tmp_path: Path) -> None:
    app = make_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        payload = await upload_video(client)

    assert payload["filename"] == "sample.avi"
    assert payload["status"] == "uploaded"
    uploaded_paths = list((tmp_path / "data" / "uploads").glob("*/sample.avi"))
    assert len(uploaded_paths) == 1


async def test_confirm_tracklet_endpoint(tmp_path: Path) -> None:
    app = make_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        video = await upload_video(client)
        tracklet = app.state.create_test_tracklet(video["id"], short_track_id=1)

        response = await client.post(f"/tracklets/{tracklet.id}/confirm", json={"pig_name": "Pig_001"})

    assert response.status_code == 200
    assert response.json()["review_status"] == "confirmed"


async def test_start_processing_job_endpoint(tmp_path: Path) -> None:
    app = make_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        video = await upload_video(client)

        response = await client.post(f"/videos/{video['id']}/process")
        job = response.json()
        job_response = await client.get(f"/jobs/{job['id']}")

    assert response.status_code == 202
    assert job["status"] == "queued"
    assert job_response.status_code == 200
    assert job_response.json()["video_id"] == video["id"]
