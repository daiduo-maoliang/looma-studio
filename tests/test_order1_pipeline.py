import numpy as np
import pytest

from xiyuan_mvp.clear_fusion import fuse
from xiyuan_mvp.config import load_config
from xiyuan_mvp.pipeline import StitchPipeline
from xiyuan_mvp.registration import check_registration_divergence
from xiyuan_mvp.run_io import load_run, save_run
from xiyuan_mvp.types import RegistrationResult


def translation(x, y):
    return np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])


@pytest.mark.parametrize("dx,dy,warning", [(0, 0, False), (3, 0, False),
                                        (3, 4, True), (471, 0, True)])
def test_divergence_threshold_in_native_pixels(dx, dy, warning):
    report = check_registration_divergence(np.eye(3), -2 * translation(dx, dy), (501, 701))
    assert report["warning"] is warning and report["sample_count"] == 25
    assert report["median_divergence_px"] == pytest.approx(np.hypot(dx, dy))


def test_divergence_grid_is_in_right_image_and_masked():
    # y=10,30,50,70,90 and x=10,30,50,70,90. Scaling X only makes
    # distances x-dependent: the mask should keep exactly the x=30 column.
    valid = np.zeros((101, 101), np.uint8)
    valid[:, 30] = 1
    r = check_registration_divergence(np.eye(3), np.diag([1.2, 1., 1.]), valid.shape,
                                      overlap_mask_b=valid)
    assert r["sample_count"] == 5
    assert r["warning"] and r["median_divergence_px"] == pytest.approx(6)


def test_divergence_does_not_certify_missing_evidence():
    valid = np.zeros((101, 101), np.uint8)
    for matrix, mask, reason in [(np.eye(3), valid, "no_overlap_samples"),
                                 (np.zeros((3, 3)), None, "invalid_homography"),
                                 (np.array([[1,0,0],[0,1,0],[1,0,-30]]), None, "point_at_infinity")]:
        r = check_registration_divergence(np.eye(3), matrix, valid.shape, overlap_mask_b=mask)
        assert r["warning"] and r["median_divergence_px"] is None and r["reason"] == reason


def rig(monkeypatch, *, contained=False):
    ma = np.zeros((160, 220), np.uint8)
    mb = ma.copy()
    ma[:, :170 if not contained else 220] = 255
    mb[:, 50:] = 255
    rng = np.random.default_rng(2026)
    a = rng.integers(0, 255, (*ma.shape, 3), np.uint8)
    b = a.copy()
    b[50:90, 90:130] = 255
    reg = RegistrationResult(a, b, a, b, ma, mb, ma & mb, np.eye(3), np.eye(3), a)
    monkeypatch.setattr("xiyuan_mvp.pipeline.register_images", lambda *args, **kw: reg)
    cfg = load_config(overrides={"clear_fusion": {"mode": "optimal_multiband"}})
    return reg, StitchPipeline(cfg)


def test_pipeline_uses_the_real_cut_and_round_trips(monkeypatch, tmp_path):
    reg, pipeline = rig(monkeypatch)
    result = pipeline.run(reg.image_a, reg.image_b, comparison_homography_b_to_a=translation(14, 0))
    assert result.metrics["registration_divergence"]["warning"]
    assert result.metrics["clear_fusion_method"] == result.mask.method == "optimal_multiband"
    assert np.any(result.seam_mask) and not result.seam_mask[50:90, 90:130].any()
    assert np.all(result.mask.binary_mask[result.seam_mask != 0] == 255)
    assert np.count_nonzero(result.seam_mask) < np.count_nonzero(result.mask.binary_mask)
    np.testing.assert_array_equal(result.final_image, fuse(reg, pipeline.config["clear_fusion"])[0])
    save_run(tmp_path, result, pipeline.config)
    restored, _ = load_run(tmp_path)
    np.testing.assert_array_equal(restored.seam_mask, result.seam_mask)
    rerun = pipeline.run(reg.image_a, reg.image_b, prepared=restored)
    np.testing.assert_array_equal(rerun.final_image, result.final_image)


def test_pipeline_no_cut_does_not_request_repainting(monkeypatch):
    reg, pipeline = rig(monkeypatch, contained=True)
    result = pipeline.run(reg.image_a, reg.image_b, use_ai=True)
    assert not result.seam_mask.any() and not result.mask.binary_mask.any()
    assert result.metrics["repair_skip_reason"] == "no_ownership_boundary"
    assert result.metrics["diffusion_executed"] is False


def test_optimal_config_validates_pyramid_depth():
    with pytest.raises(ValueError, match="multiband_levels"):
        load_config(overrides={"clear_fusion": {"mode": "optimal_multiband", "multiband_levels": 7}})
