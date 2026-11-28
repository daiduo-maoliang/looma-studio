"""Order 13: test ownership, native pixels and the *rendered* two-plane map."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from xiyuan_mvp.config import load_config
from xiyuan_mvp.dynamic_ghost_cleaner import detect_moving_objects, combine_motion_masks, erase_dynamic_clone
from xiyuan_mvp.errors import StitchError
from xiyuan_mvp.layered_parallax import estimate_dual_planes, warp_layered_parallax
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.pipeline import StitchPipeline
from xiyuan_mvp.run_io import load_run, save_run


def grid(xs, ys):
    return np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2).astype(float)


def two_planes():
    far = grid(np.arange(22, 415, 20), np.arange(18, 120, 15))
    near = grid(np.arange(90, 303, 18), np.arange(195, 286, 17))
    b = np.concatenate((far, near))
    a = b + [6, -2]
    a[len(far):] += [57, 5]
    return a, b, len(far)


def test_two_stage_ransac_handles_outliers_and_duplicate_votes():
    a, b, n = two_planes()
    rng = np.random.default_rng(713)
    ma, mb = (rng.uniform([0, 0], [420, 286], size=(38, 2)) for _ in range(2))
    p = estimate_dual_planes(np.vstack((a, ma)), np.vstack((b, mb)))
    assert p.H2 is not None and not (p.inliers1 & p.inliers2).any()
    assert p.inliers1[:n].mean() > .98 and p.inliers2[n:len(a)].mean() > .98
    # 11 independent locations repeated three times must never qualify.
    ids = np.r_[0:n, np.tile(np.arange(n, n+11), 3)]
    p = estimate_dual_planes(a[ids], b[ids])
    assert p.H2 is None and not p.inliers2.any()


def test_holdout_real_remap_joint_rmse_and_cell_jacobians():
    a, b, _ = two_planes()
    h, w = 320, 440
    y, x = np.mgrid[:h, :w]
    src = np.float32(np.dstack((x, y, np.ones_like(x))))
    H = np.eye(3); H[:2, 2] = (6, -2)
    T = np.eye(3); T[:2, 2] = (13, 10)
    valid = np.full((h, w), 255, np.uint8); valid[254:264, 199:213] = 0
    out, mask, m, model = warp_layered_parallax(src, src, a, b, H, T, (520,350),
                                                valid_mask_b=valid, return_model=True)
    assert m["warp_mode_applied"] == "layered_parallax" and m["folded_cells"] == 0
    assert m["layered_rmse_px"] < .20 * m["global_rmse_px"]
    # Never used to fit either homography or the support field.
    probes = np.array([[45,41],[95,75],[295,94],[112,226],[202,240],[275,262]])
    target = probes + [6,-2]; target[3:] += [57,5]
    np.testing.assert_allclose(model.project_b_to_a(probes), target, atol=2.)
    xx, yy = (target + [13,10]).T
    np.testing.assert_allclose(out[yy,xx,:2], probes, atol=2.)
    hole = np.rint(model.project_b_to_a([[206,258]])[0] + [13,10]).astype(int)
    assert mask[hole[1],hole[0]] == 0 and mask[yy,xx].min() == 255
    d = model.displacement
    vertices = grid(np.linspace(0,519,d.shape[1]),np.linspace(0,349,d.shape[0])).reshape(d.shape) + d
    u, v = np.diff(vertices, axis=1), np.diff(vertices, axis=0)
    for du in (u[:-1],u[1:]):
        for dv in (v[:,:-1],v[:,1:]):
            assert (du[...,0]*dv[...,1] - du[...,1]*dv[...,0]).min() > 0


def test_one_plane_fallback_is_bit_exact_including_black_valid_pixels():
    a, b, n = two_planes()
    img = np.random.default_rng(73).integers(0,256,(320,440,3),np.uint8)
    H = np.eye(3); H[:2, 2] = (6,-2)
    img[10:30,20:50] = 0
    out, mask, metrics = warp_layered_parallax(img,img,a[:n],b[:n],H,np.eye(3),(440,320))
    assert metrics["warp_mode_applied"] == "homography" and metrics["layered_fallback_reason"]
    np.testing.assert_array_equal(out, cv2.warpPerspective(img,H,(440,320)))
    assert mask[18,30] == 255 and not out[18,30].any()


def test_fold_guard_repairs_a_proposed_inversion():
    from xiyuan_mvp.layered_parallax import _guard
    p = grid(np.arange(9)*20.,np.arange(7)*20.).reshape(7,9,2)
    d = np.zeros_like(p); d[2,2] = (51,39); d[3,3] = (-55,-22)
    accepted, m = _guard(p,d)
    assert m["proposed_folded_cells"] > 0 and m["folded_cells"] == 0
    # Check all corners of every actual bilinear cell independently.
    u=np.diff(p+accepted,axis=1); v=np.diff(p+accepted,axis=0)
    for du in (u[:-1],u[1:]):
        for dv in (v[:,:-1],v[:,1:]):
            assert np.all(du[...,0]*dv[...,1] > du[...,1]*dv[...,0])


def test_scattered_secondary_correspondences_do_not_form_a_plane():
    a,b,n = two_planes()
    scattered = grid([4,78,154,230,306,382], [36,134,232,316])
    planes = estimate_dual_planes(np.vstack((a[:n],scattered+[51,3])),np.vstack((b[:n],scattered)))
    assert planes.H1 is not None and planes.H2 is None


def test_motion_detection_support_contact_and_exposure_rejection():
    ma = np.full((160,260),255,np.uint8); ma[:,215:] = 0
    mb = np.full_like(ma,255); mb[:,:46] = 0
    a = np.full((*ma.shape,3), 100, np.uint8)
    b = a + 15
    b[:, :46] = 255; a[:,215:] = 22
    assert not detect_moving_objects(a,b,ma,mb)
    cv2.rectangle(a,(36,33),(65,98),(40,22,210),-1)
    cv2.rectangle(b,(105,45),(129,115),(230,50,33),-1)
    candidates = detect_moving_objects(a,b,ma,mb)
    union = combine_motion_masks(candidates,ma.shape)
    assert union.dtype == np.bool_ and union[68,52] and union[75,121] and not union[22,88]
    assert not union[(ma == 0) | (mb == 0)].any()
    assert any(o.touches_a_only and o.touches_single_side and o.mask[68,52] for o in candidates)
    assert any(not o.touches_single_side and o.area > 500 for o in candidates)


def test_native_motion_obstacle_reroutes_measured_cut():
    a = np.full((140,260,3),110,np.uint8)
    ma = np.full(a.shape[:2],255,np.uint8); ma[:,220:] = 0
    mb = np.full_like(ma,255); mb[:,:40] = 0
    first = optimal_seam(a,a,ma,mb)[2]
    y = 70; x = int(np.median(np.flatnonzero(first[y])))
    obstacle = np.zeros_like(ma); obstacle[45:95, x-9:x+10] = 255
    own_a, own_b, seam = optimal_seam(a,a,ma,mb,motion_mask=obstacle)
    assert (first & (obstacle > 0)).any() and not (seam & (obstacle > 0)).any()
    assert np.any(seam) and not (own_a & own_b).any()


@pytest.mark.parametrize("engine", ["fast_local","cloud_gpt26","local_sdxl"])
def test_clone_protects_every_pixel_even_bad_provider_and_clipped_square(engine,tmp_path):
    src = np.full((144,210,3),(47,92,81),np.uint8)
    hard = np.zeros(src.shape[:2],np.uint8)
    hard[24:87,0:20] = 255; hard[47:60,11:18] = 0  # protected island inside the box
    src[hard > 0] = (220,11,190); src[23:77,151:180] = (220,11,190)  # retained original
    calls = []
    def edit(square,alpha,prompt):
        assert square.shape == (1024,1024,3) and set(np.unique(alpha)) == {0,255}
        calls.append(prompt)
        return np.full_like(square,(50,93,76))  # provider replaced *all* pixels
    opts = {} if engine == "fast_local" else {"editor":edit, "checkpoint_dir":tmp_path}
    out, audit = erase_dynamic_clone(src, hard, engine, **opts)
    assert audit["protected_changed_pixels"] == 0 and audit["editable_changed_pixels"] > 0
    np.testing.assert_array_equal(out[hard == 0],src[hard == 0])
    assert np.mean(abs(out[hard > 0].astype(float)-[47,92,81])) < 12
    if opts:
        replay, second = erase_dynamic_clone(src,hard,engine,**opts)
        assert len(calls) == 1 and second["cached"]
        np.testing.assert_array_equal(out,replay)


def test_pipeline_raw_evidence_seam_and_clone_archive(tmp_path,monkeypatch):
    from xiyuan_mvp import registration
    a,b,_ = two_planes()
    def matches(*args, **kw):
        kps = lambda p: [cv2.KeyPoint(float(x),float(y),1.) for x,y in p]
        return kps(a), kps(b), [cv2.DMatch(i,i,0.) for i in range(len(a))], "SIFT"
    monkeypatch.setattr(registration, "_detect_matches", matches)
    src = np.full((320,440,3),127,np.uint8); src[123:196,129:147] = (11,22,200)
    pipe = StitchPipeline(load_config(overrides={"registration":{"warp_mode":"layered_parallax"},
                     "dynamic_ghost":{"motion_aware_seam":True}}))
    base = pipe.run(src,src)
    assert base.metrics["warp_mode_applied"] == "layered_parallax" and base.metrics["clear_motion_aware"]
    assert base.seam_mask is not None and base.metrics["clear_fusion_method"] == "optimal_multiband"
    mask = np.zeros(base.final_image.shape[:2], np.uint8); mask[125:158,129:147] = 255
    pipe.config["dynamic_ghost"]["engine"] = "cloud_gpt26"
    with pytest.raises(StitchError,match="未发送"):
        pipe.erase_clone(base,mask)
    pipe.config["dynamic_ghost"]["engine"] = "fast_local"
    edited = pipe.erase_clone(base,mask)
    np.testing.assert_array_equal(edited.final_image[mask == 0], base.final_image[mask == 0])
    assert edited.has_processed_output and not base.has_processed_output
    save_run(tmp_path,edited,pipe.config)
    restored,_ = load_run(tmp_path)
    np.testing.assert_array_equal(restored.final_image,edited.final_image)
    np.testing.assert_array_equal(restored.clone_mask,mask)
    np.testing.assert_allclose(restored.registration.apap_model.project_b_to_a(b),
                               edited.registration.apap_model.project_b_to_a(b))


def test_offscreen_controls_and_config(tmp_path):
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    ui = MainWindow(output_root=tmp_path)
    try:
        assert app and not ui.clone_button.isEnabled() and not ui.motion_aware.isChecked()
        ui.warp_mode.setCurrentIndex(ui.warp_mode.findData("layered_parallax"))
        ui.motion_aware.setChecked(True); ui._sync_config()
        assert ui.config["registration"]["warp_mode"] == "layered_parallax"
        assert ui.config["dynamic_ghost"]["motion_aware_seam"]
        ui.config["dynamic_ghost"]["motion_aware_seam"] = False
        ui._load_controls()
        assert not ui.motion_aware.isChecked()
    finally:
        ui.close()


def test_offscreen_clone_action_preserves_a_nonoverlap_pose_and_persists(tmp_path,monkeypatch):
    from PySide6.QtWidgets import QApplication,QFileDialog,QInputDialog
    from xiyuan_mvp.gui import MainWindow
    from xiyuan_mvp.image_io import write_image
    from xiyuan_mvp.types import RegistrationResult
    app = QApplication.instance() or QApplication([])
    ui = MainWindow(output_root=tmp_path/"runs")
    left = np.full((120,200,3),(48,96,50),np.uint8)
    right = left.copy()
    left[38:85,14:29] = (10,50,216); right[35:78,170:182] = (10,50,216)
    ma = np.zeros(left.shape[:2],np.uint8); ma[:,:125] = 255
    mb = np.zeros_like(ma); mb[:,75:] = 255
    reg = RegistrationResult(left,right,left,right,ma,mb,ma & mb,np.eye(3),np.eye(3),left)
    try:
        monkeypatch.setattr("xiyuan_mvp.pipeline.register_images", lambda *a,**k:reg)
        ui.config["registration"]["cross_check"] = False
        source = ui.pipeline.run(left,right)
        ui._on_result(source)
        m = np.zeros_like(ma); m[32:81,168:186] = 255
        assert not np.any((ma & mb) & m)
        path = tmp_path/"删除右边.png"; write_image(path,m)
        monkeypatch.setattr(QFileDialog,"getOpenFileName",lambda *a,**kw:(str(path),"PNG"))
        monkeypatch.setattr(QInputDialog,"getItem",lambda *a,**kw:("fast_local",True))
        ui._apply_clone_tool()
        assert ui.worker is not None and ui.worker.wait(15000)
        app.processEvents()
        assert ui.result is not source and ui.result.metrics["dynamic_clone"]["protected_changed_pixels"] == 0
        np.testing.assert_array_equal(ui.result.final_image[m==0],source.final_image[m==0])
        assert np.mean(abs(ui.result.final_image[50:72,170:182].astype(float)-[48,96,50])) < 4
        restored,_ = load_run(ui.last_output)
        np.testing.assert_array_equal(restored.final_image,ui.result.final_image)
    finally:
        ui.close()


@pytest.mark.parametrize("opts", [{"engine":"auto"}, {"motion_aware_seam":1},
                                   {"checkpoint_dir":"https://not-local"}])
def test_invalid_dynamic_config(opts):
    with pytest.raises(ValueError):
        load_config(overrides={"dynamic_ghost":opts})


@pytest.mark.parametrize("opts", [{"grid_rows":1}, {"min_secondary":11}, {"ransac_threshold":float("nan")}])
def test_invalid_layer_config(opts):
    with pytest.raises(ValueError):
        load_config(overrides={"registration":{"layered_parallax":opts}})


def test_frozen_clone_relocks_even_a_misbehaving_external_renderer(monkeypatch, tmp_path):
    import sys
    from xiyuan_mvp import local_gpu_runtime

    base = np.full((96, 164, 3), (51, 25, 135), np.uint8)
    hard = np.zeros(base.shape[:2], np.uint8)
    hard[15:40, 9:30] = 255
    def worker(op, arrays, options, **kwargs):
        assert op == "clone" and options["checkpoint_dir"] == str(tmp_path)
        assert np.array_equal(arrays["mask"] != 0, hard != 0)
        # Simulate a bad worker returning corrupt protected pixels and counts.
        return np.full_like(arrays["base"], 255), {"protected_changed_pixels": 723,
                                                    "editable_changed_pixels": 0}
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(local_gpu_runtime, "run_external", worker)
    out, audit = erase_dynamic_clone(base, hard, "local_sdxl", checkpoint_dir=tmp_path)
    np.testing.assert_array_equal(out[hard == 0], base[hard == 0])
    assert np.all(out[hard != 0] == 255)
    assert audit["external_runtime"] and audit["protected_changed_pixels"] == 0
    assert audit["editable_changed_pixels"] == cv2.countNonZero(hard)


def test_external_clone_protocol_without_weights(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    from xiyuan_mvp import __version__

    base = np.full((31, 43, 3), 87, np.uint8)
    np.save(tmp_path/"base.npy", base)
    np.save(tmp_path/"mask.npy", np.zeros(base.shape[:2], np.uint8))
    (tmp_path/"job.json").write_text(json.dumps(dict(version=__version__, operation="clone", options={})))
    subprocess.run([sys.executable, "-m", "xiyuan_mvp.local_gpu_runtime", str(tmp_path)],
                   cwd=Path(__file__).resolve().parents[1], check=True, timeout=30)
    np.testing.assert_array_equal(np.load(tmp_path/"result.npy", allow_pickle=False), base)
    assert json.loads((tmp_path/"metrics.json").read_text())["editable_changed_pixels"] == 0


@pytest.mark.parametrize("failure,attempts", [
    ("ambiguous_read", 1), ("result_download", 1), ("preflight", 3), ("edit_rate_limit", 3)])
def test_clone_retries_only_before_or_on_rejected_submission(monkeypatch, failure, attempts):
    from gpt_fusion_mvp.project_image_api import EditNotAcceptedError
    from xiyuan_mvp import outpaint_borders as transport
    failures = {"ambiguous_read": RuntimeError("ReadTimeout"),
                "result_download": RuntimeError("HTTP 429"),
                "preflight": RuntimeError("Project preflight ConnectionError; edit not sent."),
                "edit_rate_limit": EditNotAcceptedError("HTTP 429")}
    calls = []
    def fail(*args):
        calls.append(1)
        raise failures[failure]
    monkeypatch.setattr(transport, "project_edit", fail)
    monkeypatch.setattr(transport, "sleep", lambda _: None)
    image = np.full((32, 32, 3), 59, np.uint8)
    hard = np.zeros(image.shape[:2], np.uint8)
    hard[3:8, 4:7] = 255
    with pytest.raises(RuntimeError):
        erase_dynamic_clone(image, hard, "cloud_gpt26")
    assert len(calls) == attempts
