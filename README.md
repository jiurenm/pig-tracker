# Pig Tracker

Offline-first pig tracking system using YOLOv8, BoT-SORT style tracking, reviewable tracklets, and a Pig ReID training loop. AVI input videos are supported.

## Local setup

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev]"
python -m pytest -q
```

The API server command will be available after the FastAPI task is implemented. For the full system later, install API and vision dependencies with:

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev,api,vision]"
```
