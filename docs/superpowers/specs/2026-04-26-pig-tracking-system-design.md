# Pig Tracking System Design

## Scope

Build a first-phase pig tracking and identity system around YOLOv8, multi-object tracking, and a Pig ReID training loop. The system starts with offline video processing and keeps the architecture open for future real-time camera or RTSP ingestion.

The first phase must support:

- Uploading pig house videos.
- Detecting pigs with YOLOv8.
- Producing short-term tracks with BoT-SORT.
- Cutting tracks into reviewable tracklets.
- Letting humans bind tracklets to stable pig identities.
- Training a Pig ReID model from reviewed samples.
- Using ReID to assign long-term identities such as `Pig_001`.
- Exporting annotated videos and trajectory data.

The system does not assume ReID is reliable before labeled identity data exists. It first creates an annotation and review loop, then uses confirmed samples to train and improve long-term identification.

## Architecture

The system is split into six layers:

1. Video processing layer: stores uploaded videos, extracts frames, runs YOLOv8 detection, and runs MOT tracking.
2. Tracklet and sample layer: converts raw tracks into cropped images, representative frames, short clips, and trajectory records.
3. Annotation and review layer: exposes a web interface for binding tracklets to pig identities and flagging bad samples.
4. ReID training layer: trains an embedding model from confirmed pig identity samples and stores model versions.
5. Long-term identity layer: combines MOT tracks, ReID embeddings, and historical identity records to assign stable `pig_id` values.
6. Result layer: renders annotated videos and exports trajectory, activity, and identity data.

The main module boundaries are:

- `detector`: YOLOv8 model loading and per-frame pig detection.
- `tracker`: BoT-SORT short-term tracking.
- `tracklet`: crop, clip, representative frame, quality metric, and trajectory generation.
- `identity`: pig identity records, embedding extraction, similarity matching, and model version handling.
- `jobs`: asynchronous orchestration for video processing, tracklet generation, ReID training, and result rendering.
- `api`: upload, task status, review, training, and result endpoints.
- `web`: video upload, task status, tracklet review, and result viewing.

## Data Flow

1. A user uploads a video. The system stores the original file and records metadata such as `video_id`, capture time, pen, frame rate, resolution, and processing status.
2. A background job reads frames, runs YOLOv8 pig detection, and passes detections into BoT-SORT.
3. BoT-SORT produces short-term `track_id` values. These IDs are only trusted within continuous visible segments.
4. The tracklet generator creates reviewable tracklets from each track. Each tracklet stores crop images, representative frames, start and end frame, bounding boxes, confidence scores, occlusion or overlap flags, and quality status.
5. The reviewer binds each valid tracklet to a stable pig identity such as `Pig_001`, or marks it as uncertain, wrong track, or mixed-pig overlap.
6. Once enough reviewed samples exist, the ReID training job trains an embedding model and stores a versioned model artifact.
7. Future video processing extracts embeddings from tracklets and compares them with the identity feature bank.
8. If a match is confident, the system assigns the known `pig_id`. If similarity is low or ambiguous, it sends the tracklet to the review queue.
9. The result layer exports annotated MP4 video, CSV/JSON trajectory data, per-pig activity summaries, and review traceability.

## Technology Choices

- Detection: Ultralytics YOLOv8.
- Tracking: BoT-SORT as the default MOT algorithm. ByteTrack may be kept as an alternative if speed becomes more important than appearance-aware association.
- ReID: embedding interface with a replaceable backbone. Candidate first backbones are OSNet, ResNet50, or ConvNeXt-Tiny.
- Backend API: FastAPI.
- Task queue: Celery or RQ with Redis.
- Database: PostgreSQL for production; SQLite is acceptable for local development.
- File storage: local filesystem for the first phase, with paths structured so MinIO or S3 can replace it later.
- Web UI: React/Vite or a lightweight FastAPI-rendered UI. The first phase only needs upload, task status, tracklet review, training trigger, and result viewing.
- Exports: annotated MP4, CSV, and JSON.

## Error Handling

- Low-confidence detections are not used for automatic identity confirmation. They remain candidates or are filtered out based on threshold settings.
- Broken tracks are not automatically merged. ReID may suggest merges, but ambiguous merges require human review.
- Occluded or mixed-pig tracklets are marked low quality and excluded from ReID training unless a reviewer explicitly confirms them.
- ReID assignments require a confidence threshold and ambiguity check. If multiple identities are close, the system does not force an ID.
- Every automatic identity assignment records the model version, threshold, score, and whether the final identity was automatic or human-confirmed.
- Failed jobs store error state and logs so processing can be retried without losing the original video or reviewed labels.

## Evaluation

Detection metrics:

- Precision.
- Recall.
- mAP50.

Short-term tracking metrics:

- ID switches.
- MOTA or HOTA.
- Track fragmentation count.

ReID metrics:

- Top-1 accuracy.
- ReID mAP.
- Same-pig and different-pig similarity distributions.

System metrics:

- Processing time per minute of video.
- CPU and GPU utilization.
- Tracklets reviewed per hour.
- Percentage of automatic identities accepted by humans.

Business-facing metrics:

- Per-pig trajectory completeness.
- Re-identification success after leaving and re-entering the frame.
- Manual review rate.

## First-Phase Acceptance Criteria

- A user can upload one pig house video and start asynchronous processing.
- The system outputs YOLOv8 detection boxes and BoT-SORT short-term track IDs.
- The system creates reviewable tracklets with crops, representative frames, and trajectory metadata.
- The web UI allows a reviewer to bind tracklets to stable pig IDs.
- The system can train and register a versioned ReID model from reviewed samples.
- A later video can use ReID to merge short-term tracks into long-term identities such as `Pig_001`.
- The system exports an annotated MP4 and CSV/JSON trajectory data.
- Ambiguous identities go to review instead of being forced into a likely wrong pig ID.

## Out of Scope For First Phase

- Fully real-time multi-camera deployment.
- Guaranteed identity recovery without labeled examples.
- Advanced behavior recognition beyond trajectory and activity summaries.
- Production-grade distributed storage.
- Mobile application support.

## Open Assumptions

- The first phase focuses on offline videos before live camera streams.
- The user has pig house videos but no confirmed pig identity labels yet.
- Human review is acceptable for building the initial ReID dataset.
- YOLOv8 is the required detector family.
- BoT-SORT is the default tracker unless later tests show ByteTrack performs better for the available videos.
