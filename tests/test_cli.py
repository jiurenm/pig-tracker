import builtins
import importlib
import sys

import pytest

from pig_tracker.cli import build_processor


def test_build_processor_uses_fake_components_for_tests(tmp_path) -> None:
    processor = build_processor(data_dir=tmp_path, use_fake=True)

    assert processor.detector.__class__.__name__ == "FakeDetector"


def test_cli_module_import_does_not_require_processing_dependencies(monkeypatch, tmp_path) -> None:
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in {"sqlmodel", "cv2", "numpy", "ultralytics"}:
            raise AssertionError(f"unexpected import: {name}")
        return real_import(name, *args, **kwargs)

    sys.modules.pop("pig_tracker.cli", None)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    cli = importlib.import_module("pig_tracker.cli")

    assert cli.settings_for_data_dir(tmp_path).data_dir == tmp_path
