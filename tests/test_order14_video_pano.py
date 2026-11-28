"""Exercise actual MP4 decode, tracker, registration, export, CLI and Qt worker."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from xiyuan_mvp.errors import CancelledError, StitchError
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.video_panorama import extract_panorama_keyframes, stitch_video_panorama


W, H = 320, 180


def _scene(width):
    rng = np.random.default_rng(1401)
    im = cv2.GaussianBlur(rng.integers(35, 200, (H+20, width, 3), np.uint8), (3, 3), .7)
    for _ in range(width//2):
        x, y = rng.integers([0, 0], [width, H+20])
        color = tuple(map(int, rng.integers(24, 200, 3)))
        cv2.rectangle(im, (x, y), (x+rng.integers(5, 27), y+rng.integers(5, 39)), color, -1)
    # Thin high-contrast strokes make ghost copies measurable on overlap.
    for x in range(25, width, 41):
        cv2.line(im, (x, 10), (x+21, H+5), (205, 210, 196), 2, cv2.LINE_AA)
    return im


def _sweep(folder, distance=634, n=126, reverse=False, suffix=".mp4", codec="mp4v"):
    folder.mkdir(parents=True, exist_ok=True)
    world = _scene(W+distance)
    indices = np.arange(n)
    t = indices/(n-1)
    xs = np.rint(distance*(t - .56*np.sin(2*np.pi*t)/(2*np.pi))).astype(int)
    if reverse:
        xs = distance-xs
    ys = np.rint(9 + 8*np.sin(4.1*np.pi*t)).astype(int)
    blurred = set(np.random.default_rng(1402).choice(indices, n//5, replace=False))
    path = folder/("手持摇拍"+suffix)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 30., (W, H))
    assert writer.isOpened()
    try:
        for i, (x, y) in enumerate(zip(xs, ys)):
            frame = world[y:y+H, x:x+W]
            if i in blurred:
                frame = cv2.blur(frame, (25, 1))
            ae = .91 + .23*np.sin(2.25*np.pi*t[i]+.4)
            writer.write(cv2.LUT(frame, np.clip(np.rint(np.arange(256)*ae), 0, 255).astype("uint8")))
    finally:
        writer.release()
    return path, world, xs, ys, blurred


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    return _sweep(tmp_path_factory.mktemp("order14"))


@pytest.fixture(scope="module")
def run(sweep, tmp_path_factory):
    directory = tmp_path_factory.mktemp("video-result")
    frames, percents = [], []
    result = stitch_video_panorama(
        sweep[0], directory, on_keyframe=lambda i, f: frames.append((i, f.shape)),
        progress=lambda _, p: percents.append(p))
    return result, directory, frames, percents


def test_measured_motion_blur_and_golden_overlaps_against_capture_truth(sweep, run):
    path, _, xs, ys, blur_truth = sweep
    result, _, previews, percents = run
    d = result.selection.diagnostics
    ids = result.selection.indices
    assert d["frame_count"] == len(xs) == len(d["sharpness_curve"])
    assert d["fps"] == pytest.approx(30)
    assert 4 <= len(ids) <= 7 and ids == sorted(set(ids))
    assert set(ids).isdisjoint(blur_truth)
    flagged = set(d["rejected_blur_indices"])
    assert d["rejected_blur_count"] == len(flagged)
    assert len(flagged & blur_truth) >= .90 * len(blur_truth)
    assert len(flagged - blur_truth) <= .05 * len(xs)
    scores = np.asarray(d["sharpness_curve"])
    assert np.median(scores[ids]) > 2*np.median(scores[sorted(blur_truth)])
    measured_x = np.asarray(d["displacement_curve"])
    # Ground truth comes only from capture; the engine sees a lossy, jittering MP4.
    np.testing.assert_allclose(abs(measured_x-measured_x[0]), xs-xs[0], atol=8)
    overlaps = (1-abs(np.diff(xs[ids]))/W)*(1-abs(np.diff(ys[ids]))/H)
    np.testing.assert_allclose(d["selected_overlaps"], overlaps, atol=.025)
    assert min(overlaps) >= .43 and max(overlaps) <= .70
    assert xs[ids[0]] < W*.1 and xs[-1]-xs[ids[-1]] < W*.1
    assert previews == [(i, (H, W, 3)) for i in ids]
    assert percents == sorted(percents) and percents[-1] == 100


def test_native_panorama_matches_original_geometry_and_texture_through_seams(sweep, run):
    _, world, *_ = sweep
    result, directory, _, _ = run
    report = json.loads((directory/"video_run.json").read_text("utf-8"))
    pano = read_image(directory/"panorama.png")
    np.testing.assert_array_equal(pano, result.final_image)
    h, w = pano.shape[:2]
    assert .94*world.shape[1] <= w <= 1.02*world.shape[1] and h >= H-3
    assert report["panorama_size"] == [w, h]
    metrics = report["stitch"]
    assert metrics["sequence_scale"] == 1 and metrics["sequence_projection"] == "planar"
    assert metrics["exposure_dn_after"] < .35 * metrics["exposure_dn_before"]
    assert metrics["clear_fusion_method"] == "optimal_multiband"
    assert "sequence_wave_applied" in metrics
    assert metrics["outpainting"]["remaining_black_pixels"] == 0
    assert metrics["outpainting"]["valid_changed_pixels"] == 0
    assert not np.any(np.all(pano == 0, axis=2))
    gray = cv2.cvtColor(world, cv2.COLOR_BGR2GRAY)
    pg = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    seam_cols = np.flatnonzero(np.any(result.stitch_result.seam_mask[h//4:3*h//4], axis=0))
    assert seam_cols.size > 1
    # Locate independent tiles in the clean source, including actual cut locations.
    # NCC penalizes a blurred/doubled edge but tolerates a global exposure shift.
    centers = np.r_[np.linspace(70, w-70, 8), seam_cols[::max(1, len(seam_cols)//5)]]
    offsets = []
    for center in centers:
        left = int(np.clip(center-35, 0, w-70))
        patch = pg[h//2-28:h//2+28, left:left+70]
        heat = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
        _, correlation, _, (ox, _) = cv2.minMaxLoc(heat)
        assert correlation > .89
        offsets.append(ox-left)
    assert np.ptp(offsets) <= 2
    for name in ("keyframes_strip.png", "keyframe_selection_chart.png"):
        plate = read_image(directory/name)
        assert plate.std() > 15 and plate.shape[1] > 500


def test_reverse_short_sweep_uses_two_native_frames_and_safe_crop(tmp_path):
    path, _, xs, _, _ = _sweep(tmp_path, distance=143, n=41, reverse=True)
    result = stitch_video_panorama(path, tmp_path/"reverse", outpaint_mode="off")
    d = result.selection.diagnostics
    assert len(d["selected_indices"]) == 2
    assert d["displacement_curve"][-1] == pytest.approx(xs[-1]-xs[0], abs=4)
    assert result.final_image.shape[1] > 1.36 * W
    assert result.stitch_result.valid_mask.all()
    assert "outpainting" not in result.stitch_result.metrics


@pytest.mark.parametrize(("suffix", "codec"), [(".avi", "MJPG"), (".mov", "mp4v")])
def test_alternate_containers_use_real_native_frames(tmp_path, suffix, codec):
    path, _, _, _, blur_truth = _sweep(tmp_path, n=63, distance=330, suffix=suffix, codec=codec)
    result = extract_panorama_keyframes(path)
    assert result.diagnostics["frame_count"] == 63 and len(result.indices) >= 3
    assert set(result.indices).isdisjoint(blur_truth)
    cap = cv2.VideoCapture(str(path))
    try:
        for idx, native in zip(result.indices, result.frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, independent = cap.read()
            assert ok
            np.testing.assert_array_equal(native, independent)
    finally:
        cap.release()


def test_fail_instead_of_exporting_downscaled_panorama(sweep, tmp_path):
    with pytest.raises(StitchError, match="原尺寸"):
        stitch_video_panorama(sweep[0], tmp_path/"low-budget",
                              config={"multi_stitch": {"max_canvas_side": 400}})
    assert not (tmp_path/"low-budget"/"video_run.json").exists()


def test_cli_real_video(sweep, tmp_path):
    out = tmp_path/"命令行"
    cmd = [sys.executable, "-m", "xiyuan_mvp.cli", "--video", str(sweep[0]), "--output-dir",
           str(out), "--target-overlap", ".60", "--no-deblur", "--outpaint", "off"]
    proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=90)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    report = json.loads((out/"video_run.json").read_text("utf-8"))
    assert report["options"]["target_overlap"] == .60 and not report["options"]["reject_blur"]
    assert report["selection"]["rejected_blur_count"] == 0
    assert report["options"]["outpaint_mode"] == "off" and (out/"panorama.png").is_file()


def test_studio_toolbar_real_offscreen_video(sweep, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QFileDialog
    from xiyuan_mvp.gui import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path/"studio")
    try:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(sweep[0]), ""))
        action = next(a for a in window.file_actions if a.text() == "视频抽帧全景")
        action.trigger()
        dialog = window.video_dialog
        dialog.start_button.click()
        assert dialog.worker.wait(90000)
        app.processEvents()
        assert dialog.result is not None, dialog.status.text()
        assert dialog.frame_count == dialog.strip.count() == len(dialog.result.selection.frames)
        assert not dialog.strip.item(0).icon().isNull()
        assert dialog.panorama_view.scene().items()
        assert (dialog.last_output/"panorama.png").is_file()
        dialog.close()
    finally:
        window.close()


def test_missing_static_cancelled_and_cloud_without_consent(tmp_path, sweep):
    with pytest.raises(StitchError):
        extract_panorama_keyframes(tmp_path/"missing.mov")
    path, *_ = _sweep(tmp_path, distance=0, n=28)
    with pytest.raises(StitchError):
        extract_panorama_keyframes(path)
    with pytest.raises(CancelledError):
        stitch_video_panorama(sweep[0], tmp_path/"cancelled", cancelled=lambda: True)
    with pytest.raises(StitchError, match="确认"):
        stitch_video_panorama(sweep[0], tmp_path/"paid", outpaint_mode="cloud_gpt26")
    assert not (tmp_path/"paid").exists() and not (tmp_path/"cancelled").exists()
