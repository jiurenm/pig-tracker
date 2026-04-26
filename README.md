# Pig Tracker

Offline-first pig tracking system using YOLOv8, BoT-SORT style tracking, reviewable tracklets, and a Pig ReID training loop. AVI input videos are supported.

## Local setup

Core development install:

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev]"
python -m pytest -q
```

Full local system install:

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev,api,cli,vision]"
python -m pytest -q
```

The commands above use the Tsinghua PyPI mirror, which is the verified local smoke workflow for this environment.

## Workflow

1. Install the full local system dependencies.
2. Upload AVI source videos through the API.
3. Run processing to create reviewable tracklets.
4. Review and confirm tracklets with stable pig names such as `Pig_001`.
5. Export an annotated video with boxes and confirmed pig names.
6. Use reviewed samples to improve ReID quality over time.

Export an annotated video after processing:

```bash
pig-tracker export-video 1 --data-dir data
```

The command writes `data/exports/1/annotated.mp4`. Confirmed tracklets are labeled with pig names such as `Pig_001`; unconfirmed tracklets fall back to labels such as `Track 7`.

API docs are available at `http://127.0.0.1:8000/docs` when the API server is running. The review UI is available at `http://127.0.0.1:8000/review/tracklets`.

## First Phase Limitations

- BoT-SORT currently has an adapter/fallback path until it is validated against real sample videos.
- ReID quality depends on reviewed samples and will improve only after enough confirmed tracklets are collected.
- The system is offline-first before real-time camera support.
