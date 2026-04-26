from pathlib import Path

import httpx
import pytest

from pig_tracker.api import create_app
from pig_tracker.config import Settings


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_tracklet_review_page_renders(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", database_url=f"sqlite:///{tmp_path / 'ui.db'}")
    app = create_app(settings)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        upload_response = await client.post(
            "/videos",
            files={"file": ("sample.avi", b"video", "video/x-msvideo")},
        )
        upload = upload_response.json()
        app.state.create_test_tracklet(video_id=upload["id"], short_track_id=1)

        response = await client.get("/review/tracklets")

    assert response.status_code == 200
    assert "Tracklet Review" in response.text
    assert "Pig name" in response.text
