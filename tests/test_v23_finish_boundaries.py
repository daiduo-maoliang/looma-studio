import cv2
import numpy as np
import pytest

from xiyuan_mvp.cli import main
from xiyuan_mvp.upright_geometry import warp_upright_mask


def test_sparse_eraser_mask_can_reach_last_column_of_wide_mosaic():
    mask = np.zeros((5, 40004), np.uint8)
    mask[1:4, -5:-1] = 255
    report = {"homography": [[1, 0, -3], [0, 1, 1], [0, 0, 1]]}
    warped = warp_upright_mask(mask, report, (40001, 6))
    expected = np.zeros_like(warped)
    expected[2:5, -5:-1] = 255
    np.testing.assert_array_equal(warped, expected)


@pytest.mark.parametrize("flags", [
    ["--eraser-backend", "cloud_gpt26", "--erase-mask", "mask.png"],
    ["--allow-cloud", "--erase-mask", "mask.png"], ["--eraser-backend", "cloud_gpt26", "--allow-cloud"],
])
def test_postprocess_rejects_incomplete_cloud_consent_before_io(flags, tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["postprocess", "not-read.png", "--output-dir", str(tmp_path), *flags])
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def test_extreme_matcher_preserves_non_primary_evidence_for_layered_renderer():
    from xiyuan_mvp.registration import estimate_registration
    rng = np.random.default_rng(819)
    a = cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), np.uint8), (3, 3), .8)
    b = np.roll(a, 20, axis=1)
    b[260:] = np.roll(a[260:], 40, axis=1)
    evidence = estimate_registration(a, b, {"max_feature_size": 384, "warp_mode": "layered_parallax",
                                            "extreme_matching": True})
    assert len(evidence.pts_b) > evidence.metrics["inliers"]
    delta = evidence.pts_b - evidence.pts_a
    for y_range, disparity in [(evidence.pts_b[:, 1] < 235, 20), (evidence.pts_b[:, 1] > 285, 40)]:
        assert (np.linalg.norm(delta[y_range] - [disparity, 0], axis=1) < 1).sum() >= 12


def test_repeated_hdr_edits_keep_perf_fingerprint_separate_from_registration_options():
    from xiyuan_mvp.config import load_config
    from xiyuan_mvp.pipeline import StitchPipeline
    from tests.test_pipeline_smoke import _synthetic_pair

    a, b = _synthetic_pair()
    cfg = load_config(overrides={"perf_engine": {"tiled_multiband": True},
                                 "registration": {"extreme_matching": True}})
    pipe = StitchPipeline(cfg)
    base = pipe.run(a, b)
    for enabled in (True, False):
        cfg["hdr_color_harmony"] = enabled
        updated = pipe.run(a, b, prepared=base)
        assert updated.registration is base.registration
        assert updated.metrics["perf_engine_flags"] == ["tiled_multiband"]
        assert updated.metrics["extreme_matching_requested"] and updated.metrics["hdr_color_harmony"] is enabled
        base = updated
