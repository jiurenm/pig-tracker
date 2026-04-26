from pig_tracker.cli import build_processor


def test_build_processor_uses_fake_components_for_tests(tmp_path) -> None:
    processor = build_processor(data_dir=tmp_path, use_fake=True)

    assert processor.detector.__class__.__name__ == "FakeDetector"
