"""Order #4: flagship desktop, local-only comparisons and offline acceptance."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from scripts.check_order4_pages import validate_page, PAGES
from scripts.summarize_blind_eval import DEFAULT_KEY
from tests.test_order1_pipeline import rig, translation
from xiyuan_mvp import __version__
from xiyuan_mvp.config import load_config
from xiyuan_mvp.errors import StitchError
from xiyuan_mvp.gui import ComparisonView, MainWindow

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path):
    w = MainWindow(output_root=tmp_path / "gui")
    yield w
    w.close()


def choose(combo, data):
    idx = combo.findData(data)
    assert idx != -1, data
    combo.setCurrentIndex(idx)


def test_flagship_selectors_and_legacy_defaults(window):
    assert __version__ == "2.4.0" and __version__ in window.windowTitle()
    assert window.tabs.count() == 7
    assert load_config()["clear_fusion"]["mode"] == "adaptive_detail"
    assert window.fusion_mode.currentData() == "optimal_multiband"
    assert window.strength.value() == 1 and window.cross_check.isChecked()
    for mode in ("adaptive_detail", "feather", "poisson", "optimal_multiband"):
        choose(window.fusion_mode, mode)
        window._sync_config()
        clear = window.config["clear_fusion"]
        if mode in ("feather", "poisson"):
            assert not clear["enabled"] and window.config["blend"]["baseline"] == mode
        else:
            assert clear["enabled"] and clear["mode"] == mode
    for engine in ("neural_alignment", "cloud", "diffusion"):
        choose(window.repair_engine, engine)
        window._sync_config()
        assert window.config["inpainting"]["engine"] == engine
        assert window.controlnet.isEnabled() == (engine == "diffusion")
    for branch in ("canny", "tile"):
        window.controlnet.setCurrentText(branch)
        window.ai_boundary_guard.setChecked(branch == "tile")
        window._sync_config()
        ai = window.config["inpainting"]
        assert (ai["controlnet"], ai["use_lcm"], ai["steps"]) == (branch, True, 8)
        assert int(ai["steps"] * ai["strength"]) == 8
        assert ai["patch_layout"] == "native_tiled" and ai["local_files_only"]
        assert window.config["blend"]["ai_boundary_guard"] == (branch == "tile")


@pytest.mark.parametrize("mode", ["feather", "poisson", "optimal_multiband", "adaptive_detail"])
def test_selected_fusion_reaches_actual_pipeline(window, monkeypatch, mode):
    reg, _ = rig(monkeypatch)
    choose(window.fusion_mode, mode)
    window._sync_config()
    result = window.pipeline.run(reg.image_a, reg.image_b, comparison_homography_b_to_a=translation(8, 0))
    window._on_result(result)
    if mode == "optimal_multiband":
        assert result.seam_mask.any() and result.mask.method == mode
    elif mode == "adaptive_detail":
        assert result.metrics["clear_fusion_enabled"] and result.seam_mask is None
    else:
        expected = result.traditional_image if mode == "feather" else result.poisson_image
        np.testing.assert_array_equal(result.final_image, expected)
    assert "错配预警" in window.status_label.text() and "8.0 px" in window.status_label.text()
    window.comparison_toggle.setChecked(True)
    assert window.tabs.currentWidget() is window.initial_view
    choose(window.comparison_baseline, "poisson")
    window.comparison_toggle.setChecked(False)
    choose(window.fusion_mode, "feather" if mode != "feather" else "poisson")
    assert window.result is None and not window.ai_button.isEnabled()


def test_independent_registration_warning_without_supplied_transform(window, monkeypatch):
    reg, _ = rig(monkeypatch)
    reg.metrics["feature_method"] = "SIFT"

    def second(a, b, config, *args, estimate_only):
        assert config["method"] == "orb" and estimate_only
        return translation(0, 9)

    monkeypatch.setattr("xiyuan_mvp.registration._register_images", second)
    window._sync_config()
    result = window.pipeline.run(reg.image_a, reg.image_b)
    check = result.metrics["registration_divergence"]
    assert check["sample_count"] > 0 and check["warning"] and check["comparison_method"] == "ORB"
    window._on_result(result)
    assert "错配预警" in window.status_label.text() and "9.0 px" in window.status_label.text()


def test_cloud_requires_key_and_explicit_action(window, monkeypatch):
    reg, pipe = rig(monkeypatch)
    base = pipe.run(reg.image_a, reg.image_b)
    window._on_result(base)
    window.image_a_path = window.image_b_path = "not_read_for_prepared_frame"
    choose(window.repair_engine, "cloud")
    monkeypatch.setattr("xiyuan_mvp.gui.cloud_available", lambda: False)
    from xiyuan_mvp import cloud_seam_repair
    calls = []

    def fake(base_image, mask, soft):
        calls.append(True)
        assert mask.any() and soft.shape == base_image.shape[:2]
        return base_image.copy(), {"protected_changed_pixels": 0}

    monkeypatch.setattr(cloud_seam_repair, "repair_seam", fake)
    window._start(True)
    assert "API Key" in window.status_label.text() and window.worker is None
    with pytest.raises(StitchError, match="单次确认"):
        window.pipeline.run(reg.image_a, reg.image_b, prepared=base, use_ai=True)
    assert not calls
    # Verify actual backend routing with a local function double, never a paid request.
    edited = window.pipeline.run(reg.image_a, reg.image_b, prepared=base, use_ai=True, cloud_confirmed=True)
    assert calls == [True] and edited.metrics["repair_engine"] == "cloud"
    window._on_result(edited)
    window.comparison_toggle.setChecked(True)
    assert window.tabs.currentWidget() is window.final_view


def test_slider_pixels_drag_keys_and_toggle(app):
    view = ComparisonView()
    try:
        view.resize(500, 300)
        left = np.full((180, 320, 3), (10, 10, 225), np.uint8)
        right = np.full_like(left, (222, 15, 15))
        view.show()
        view.set_image(right)
        view.set_comparison(left)
        app.processEvents()

        def point(fraction):
            return view.mapFromScene(QPointF(320*fraction, 180*.27))

        def color(fraction):
            return view.viewport().grab().toImage().pixelColor(point(fraction)).getRgb()[:3]

        assert color(.25) == (225, 10, 10) and color(.65) == (15, 15, 222)
        QTest.mousePress(view.viewport(), Qt.LeftButton, pos=point(.5))
        QTest.mouseMove(view.viewport(), point(.78))
        QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=point(.78))
        assert view.split_ratio == pytest.approx(.78, abs=.01)
        assert color(.65) == (225, 10, 10)
        before = view.split_ratio
        QTest.keyClick(view, Qt.Key_Left)
        assert view.split_ratio < before
        view.set_comparison(None)
        assert color(.25) == (15, 15, 222)
    finally:
        view.close()


def run_script(name, *args):
    # Explicit UTF-8 on Windows redirected stdout and stderr.
    return subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / name), *map(str, args)],
                          cwd=ROOT, capture_output=True, encoding="utf-8", timeout=60)


@pytest.mark.parametrize("branch", ["tile", "canny"])
def test_acceptance_cpu_dry_run(tmp_path, branch):
    out = tmp_path / "acceptance"
    proc = run_script("run_8gb_acceptance.py", "--dry-run", "--controlnet", branch, "--output-dir", out)
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "dry_run.json").read_text(encoding="utf-8"))
    assert report["status"] == "dry_run_ok" and report["cuda_executed"] is False
    assert len({im["sha256"] for im in report["samples"]}) == 2
    cfg = report["config"]
    assert cfg["registration"]["method"] == "loftr" and cfg["clear_fusion"]["mode"] == "optimal_multiband"
    assert cfg["inpainting"]["controlnet"] == branch
    assert cfg["inpainting"]["steps"] == 8 and cfg["inpainting"]["use_lcm"]
    assert cfg["inpainting"]["local_files_only"] and cfg["inpainting"]["patch_layout"] == "native_tiled"
    assert not (out / "panorama.png").exists()


def test_offline_resources_and_blinding():
    assert validate_page(*PAGES[0]) == 39 + 11  # classic artifacts + flagship web previews
    assert validate_page(*PAGES[1]) == 24
    html = PAGES[1][0].read_text(encoding="utf-8")
    assert not any(s in html.lower() for s in ("answer_key", "gpt", "lcm", "poisson", "candidate", "baseline"))
    deck = json.loads(re.search(r'<script id="deck" type="application/json">(.*?)</script>', html, re.S)[1])
    key = json.loads(DEFAULT_KEY.read_text(encoding="utf-8"))
    assert deck["edition"] == key["edition"] and len(deck["questions"]) == 12
    for q in deck["questions"]:
        assert set(q["images"]) == set(key["questions"][q["id"]]["images"])
        assert all(re.fullmatch(r"images/[a-f0-9]{16}\.png", f) for f in q["images"])


def test_unblind_complete_ballots_and_reject_duplicates(tmp_path):
    key = json.loads(DEFAULT_KEY.read_text(encoding="utf-8"))
    path = tmp_path / "blind_eval_results.json"
    rows = []
    for i, (qid, q) in enumerate(key["questions"].items()):
        by_role = {m["role"]: name for name, m in q["images"].items()}
        # Alternate left/right and use all four votes; first two decisions in each group favor candidate.
        left, right = by_role["candidate"], by_role["baseline"]
        if i % 2:
            left, right = right, left
        rows.append(dict(id=qid, left=left, right=right, vote=("left", "right", "tie", "neither")[i % 4]))
    ballot = {"schema": 1, "edition": key["edition"], "responses": rows[::-1]}
    path.write_text(json.dumps(ballot), encoding="utf-8")
    args = ("summarize_blind_eval.py", path, "--answer-key", DEFAULT_KEY, "--output-dir", tmp_path)
    proc = run_script(*args)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((tmp_path / "blind_eval_summary.json").read_text(encoding="utf-8"))
    table = (tmp_path / "blind_eval_summary.md").read_text(encoding="utf-8")
    assert len(summary["groups"]) == 3 and summary["overall"]["candidate_score"] == 7.5
    texture = [c for c in summary["comparisons"] if c["group"] == "硬断缝纹理"]
    assert {c["candidate"] for c in texture} == {"GPT-Image-2.6", "SD1.5＋Canny＋LCM8"}
    assert all(c["n"] == 2 and c["baseline"] == "传统泊松" for c in texture)
    for group, c in summary["groups"].items():
        assert group in table and group in proc.stdout
        assert (c["n"], c["candidate_wins"], c["ties"], c["neither"]) == (4, 2, 1, 1)
        assert (c["candidate_win_rate"], c["tie_rate"], c["candidate_score"], c["baseline_score"]) == (.5, .25, 2.5, .5)
    # A second reviewer prefers the opposite side on both decisive rows.
    second = tmp_path / "ballot2.json"
    second.write_text(json.dumps({**ballot, "responses": [
        {**r, "vote": {"left": "right", "right": "left"}.get(r["vote"], r["vote"])}
        for r in ballot["responses"]
    ]}), encoding="utf-8")
    assert run_script(args[0], path, second, *args[2:]).returncode == 0
    pooled = json.loads((tmp_path / "blind_eval_summary.json").read_text(encoding="utf-8"))
    assert pooled["ballots"] == 2 and pooled["overall"]["n"] == 24
    assert (pooled["overall"]["baseline_wins"], pooled["overall"]["candidate_wins"]) == (6, 6)
    assert pooled["overall"]["baseline_score"] == pooled["overall"]["candidate_score"] == 9
    ballot["responses"][-1] = ballot["responses"][0]
    path.write_text(json.dumps(ballot), encoding="utf-8")
    assert run_script(*args).returncode != 0
