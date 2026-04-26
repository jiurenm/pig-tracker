from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, engine_from_settings
from pig_tracker.identity import IdentityService
from pig_tracker.models import JobStatus, ProcessingJob, Tracklet, Video
from pig_tracker.storage import LocalStorage


class ConfirmTrackletRequest(BaseModel):
    pig_name: str


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or Settings()
    storage = LocalStorage(resolved_settings)
    engine = engine_from_settings(resolved_settings)
    create_db_and_tables(engine)
    identity = IdentityService(
        storage,
        match_threshold=resolved_settings.reid_match_threshold,
        ambiguity_margin=resolved_settings.reid_ambiguity_margin,
    )

    app = FastAPI(title="Pig Tracker API")
    app.state.settings = resolved_settings
    app.state.storage = storage
    app.state.engine = engine
    app.state.identity = identity
    templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

    async def session_dependency():
        with Session(engine) as session:
            yield session

    @app.post("/videos", status_code=status.HTTP_201_CREATED)
    async def upload_video(
        file: UploadFile = File(...),
        session: Session = Depends(session_dependency),
    ) -> dict:
        filename = file.filename or ""
        try:
            upload_path = storage.video_upload_path(storage.new_video_id(), filename)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        upload_path.write_bytes(await file.read())
        video = Video(filename=Path(upload_path).name, original_path=str(upload_path))
        session.add(video)
        session.commit()
        session.refresh(video)
        return _dump(video)

    @app.get("/tracklets")
    async def list_tracklets(session: Session = Depends(session_dependency)) -> list[dict]:
        tracklets = session.exec(select(Tracklet)).all()
        return [_dump(tracklet) for tracklet in tracklets]

    @app.post("/videos/{video_id}/process", status_code=status.HTTP_202_ACCEPTED)
    async def start_processing_job(video_id: int, session: Session = Depends(session_dependency)) -> dict:
        if session.get(Video, video_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="video not found")

        job = ProcessingJob(video_id=video_id, status=JobStatus.QUEUED)
        session.add(job)
        session.commit()
        session.refresh(job)
        return _dump(job)

    @app.get("/jobs/{job_id}")
    async def get_job(job_id: int, session: Session = Depends(session_dependency)) -> dict:
        job = session.get(ProcessingJob, job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job not found")
        return _dump(job)

    @app.post("/tracklets/{tracklet_id}/confirm")
    async def confirm_tracklet(
        tracklet_id: int,
        request: ConfirmTrackletRequest,
        session: Session = Depends(session_dependency),
    ) -> dict:
        try:
            tracklet = identity.confirm_tracklet(session, tracklet_id, request.pig_name)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return _dump(tracklet)

    @app.get("/review/tracklets")
    async def review_tracklets(request: Request, session: Session = Depends(session_dependency)):
        tracklets = session.exec(select(Tracklet)).all()
        return templates.TemplateResponse(
            request,
            "tracklets.html",
            {"tracklets": tracklets},
        )

    @app.post("/tracklets/{tracklet_id}/confirm-form")
    async def confirm_tracklet_form(
        tracklet_id: int,
        pig_name: str = Form(...),
        session: Session = Depends(session_dependency),
    ):
        try:
            identity.confirm_tracklet(session, tracklet_id, pig_name)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return RedirectResponse("/review/tracklets", status_code=status.HTTP_303_SEE_OTHER)

    def create_test_tracklet(video_id: int, short_track_id: int) -> Tracklet:
        return _create_test_tracklet(engine, video_id, short_track_id)

    app.state.create_test_tracklet = create_test_tracklet
    return app


def _create_test_tracklet(engine: Engine, video_id: int, short_track_id: int) -> Tracklet:
    with Session(engine) as session:
        tracklet = Tracklet(
            video_id=video_id,
            short_track_id=short_track_id,
            start_frame=0,
            end_frame=0,
        )
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)
        return tracklet


def _dump(model) -> dict:
    return model.model_dump(mode="json")
