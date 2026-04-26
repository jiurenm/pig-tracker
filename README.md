# Pig Tracker

Offline-first pig tracking system using YOLOv8, BoT-SORT style tracking, reviewable tracklets, and a Pig ReID training loop. AVI input videos are supported.

## Local setup

```bash
python -m pip install -e ".[dev]"
pytest -q
uvicorn pig_tracker.api:create_app --factory --reload
```
