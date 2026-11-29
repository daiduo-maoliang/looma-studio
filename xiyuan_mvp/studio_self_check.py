"""Offline release acceptance: exercise real file I/O, panorama math and Qt."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import time

import cv2
import numpy as np

from . import __version__
from .config import load_config
from .image_io import read_image, write_image
from .pipeline import StitchPipeline


def _check_workspaces(app, window):
    """Exercise real selector signals, document restoration and the modal video editor."""
    # Expert controls are intentionally collapsed in the beginner workspace.
    window.advanced_toggle.click()
    app.processEvents()
    modes = [window.work_mode.itemData(i) for i in range(window.work_mode.count())]
    if modes != ["pair", "multi", "batch", "video"] or len(window.quad_view.views) != 4:
        raise RuntimeError("Studio is missing a required workspace or quad comparison view")

    if not window.auto_pro.isVisible() or window.auto_pro.isChecked():
        raise RuntimeError("Pair workspace does not expose the opt-in Smart Auto-Pro control")
    window.warp_mode.setCurrentIndex(window.warp_mode.findData("layered_parallax"))
    window.motion_aware.setChecked(True)
    window.hdr_color_harmony.setChecked(True)
    window.auto_lens_undistort.setChecked(True)
    window.extreme_matching.setChecked(True)
    window.upright_mode.setCurrentIndex(window.upright_mode.findData("vertical_only"))
    window.color_preset.setCurrentIndex(window.color_preset.findData("classic_chrome"))
    window._sync_config()
    if (window.config["registration"]["warp_mode"] != "layered_parallax"
            or not all(window.config["registration"][k] for k in ("auto_lens_undistort", "extreme_matching"))
            or window.config["postprocess"]["color_preset"] != "classic_chrome"
            or window.config["postprocess"]["upright_mode"] != "vertical_only"
            or not window.config["dynamic_ghost"]["motion_aware_seam"]
            or not window.config["hdr_color_harmony"]
            or window.fusion_mode.isEnabled() or not window.clone_button.isVisible()):
        raise RuntimeError("Pair geometry, HDR or motion-aware seam controls are not connected")

    window._pick_mode("multi")
    app.processEvents()
    if not window.sequence_group.isVisible() or not window.hdr_color_harmony.isVisible():
        raise RuntimeError("Multi panorama workspace is not active")
    window._sync_config()
    if (window.geometry_group.isVisible() or window.auto_pro.isVisible() or any(window.config["registration"][k]
            for k in ("auto_lens_undistort", "extreme_matching"))):
        raise RuntimeError("Pair-only registration switches leaked into the multi workspace")
    window.color_preset.setCurrentIndex(window.color_preset.findData("natural"))
    window._pick_mode("batch")
    if window.workspace.currentWidget() is not window.batch_page:
        raise RuntimeError("Batch workspace is not active")
    window._pick_mode("pair")
    window._pick_mode("video")
    app.processEvents()
    video = window.video_dialog
    if (video is None or not video.isVisible() or not video.hdr_color_harmony.isChecked()
            or any(video.config["registration"][k] for k in ("auto_lens_undistort", "extreme_matching"))):
        raise RuntimeError("Video panorama workspace did not inherit HDR from the photo editor")
    video.hdr_color_harmony.setChecked(False)
    video.close()
    app.processEvents()
    if (window.video_dialog is not None or window.work_mode.currentData() != "pair"
            or not window.hdr_color_harmony.isChecked() or not window.motion_aware.isChecked()
            or not window.auto_lens_undistort.isChecked() or not window.extreme_matching.isChecked()
            or window.color_preset.currentData() != "classic_chrome"
            or window.upright_mode.currentData() != "vertical_only"
            or window.warp_mode.currentData() != "layered_parallax"):
        raise RuntimeError("Video mode changed the photo document or failed to return to it")
    return modes


def _exercise_welcome(app, window, preview=None):
    """Click the shipping CTA, not a test-only asset loader or a canned render."""
    window.resize(1280, 800)
    window.show()
    app.processEvents()
    if not window.demo_button.isVisible() or window.advanced_toggle.isChecked():
        raise RuntimeError("The first-run workspace must show the demo CTA with advanced options collapsed")
    welcome = window.grab() if preview is not None else None
    window.demo_button.click()
    deadline = time.monotonic() + 60
    while window._is_busy() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    app.processEvents()
    result = window.result
    if (window._is_busy() or window.demo_button.isVisible() or result is None
            or not result.metrics.get("auto_pro") or not window.quick_export_button.isEnabled()):
        raise RuntimeError("Welcome demo failed to deliver an exportable Auto-Pro panorama")
    if preview is not None:
        from PySide6.QtGui import QImage, QPainter
        result_frame = window.grab()
        if any((frame.width(), frame.height()) != (1280, 800) for frame in (welcome, result_frame)):
            raise RuntimeError("For pixel-exact captures, use QT_QPA_PLATFORM=offscreen and QT_SCALE_FACTOR=1")
        sheet = QImage(1280, 1600, QImage.Format_RGB32)
        with QPainter(sheet) as paint:
            paint.drawPixmap(0, 0, welcome)
            paint.drawPixmap(0, 800, result_frame)
        if not sheet.save(str(preview), "PNG"):
            raise RuntimeError("Unable to write desktop preview")
    return {"one_click": True, "auto_pro": True, "panorama_shape": list(result.final_image.shape)}


def _settings_preview(app, window, dest):
    """Grab native Qt widgets. Offscreen plugins expose top-level dialogs separately."""
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QLineEdit
    window.resize(1280, 800)
    window.show()
    app.processEvents()
    sheet = QImage(1280, 1600, QImage.Format_RGB32)
    for index, (show, attr) in enumerate(((window._open_demo_library, "demo_dialog"),
                                         (window._open_settings, "settings_dialog"))):
        show()
        app.processEvents()
        dialog = getattr(window, attr)
        if not dialog.isVisible():
            raise RuntimeError("Expected a visible Studio dialog")
        if index == 1 and (dialog.tabs.count() != 3 or dialog.key_edit.text()
                           or dialog.key_edit.echoMode() != QLineEdit.Password):
            raise RuntimeError("Refusing to capture a populated or unmasked key field")
        # Center using actual layout sizes, never fabricate controls or their content.
        local = QPoint((window.width()-dialog.width())//2, (window.height()-dialog.height())//2)
        dialog.move(window.mapToGlobal(local))
        app.processEvents()
        frame = window.grab()
        if (frame.width(), frame.height()) != (1280, 800):
            raise RuntimeError("Preview requires 1280×800 at device pixel ratio 1")
        with QPainter(sheet) as paint:
            paint.drawPixmap(0, index*800, frame)
            paint.drawPixmap(local.x(), local.y()+index*800, dialog.grab())
        dialog.reject()
        app.processEvents()
    if not sheet.save(str(dest), "PNG"):
        raise RuntimeError("Could not save settings preview")


def _exercise_library(app, window):
    from .builtin_demos import DEMOS
    evidence = {}
    for demo in DEMOS:
        previous = window.result
        window._open_demo_library()
        app.processEvents()
        chooser = window.demo_dialog
        chooser.buttons[demo.id].click()
        until = time.monotonic() + 75
        while window._is_busy() and time.monotonic() < until:
            app.processEvents()
            time.sleep(.01)
        app.processEvents()
        result = window.result
        if (window._is_busy() or result is previous or result is None or result.final_image.std() < 8
                or not window.quick_export_button.isEnabled()):
            raise RuntimeError(f"Offline demo not exportable: {demo.id}")
        enabled = result.metrics.get("auto_pro", {}).get("plan", {}).get("enabled_modules", [])
        required = {"hdr": "hdr_color_harmony", "pedestrian": "dynamic_ghost_cleaner",
                    "wide": "auto_lens_undistort"}.get(demo.id)
        if required and required not in enabled:
            raise RuntimeError(f"Missing demonstrated effect: {demo.id}")
        evidence[demo.id] = {"shape": list(result.final_image.shape), "enabled_modules": enabled}
        if demo.id == "brick":
            flow = result.metrics.get("local_flow_audit", {})
            if not flow.get("accepted"):
                raise RuntimeError("The brick demo did not apply its elastic flow correction")
            evidence[demo.id]["local_flow_accepted"] = True
    return evidence


def run_self_check(app, window, output, *, preview=None, settings_preview=None):
    # This is the CPU/offline acceptance path; do not let a vendor ICD or
    # its user-profile shader cache determine whether the Studio launches.
    cv2.ocl.setUseOpenCL(False)
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    config = load_config()
    config["registration"]["warp_mode"] = "apap"
    config["clear_fusion"].update(enabled=True, mode="optimal_multiband")
    config["outpainting"]["mode"] = "fast_local"

    # Staggered viewpoints leave actual geometric voids. Mild local parallax
    # exercises the APAP mesh rather than its intentional planar fallback.
    rng = np.random.default_rng(11)
    scene = rng.integers(24, 233, (260, 760, 3), dtype=np.uint8)
    for _ in range(110):
        x, y = rng.integers([0, 0], [760, 260])
        color = tuple(int(c) for c in rng.integers(32, 240, 3))
        cv2.circle(scene, (int(x), int(y)), int(rng.integers(2, 12)), color, -1)
    y, x = np.indices((228, 490), dtype=np.float32)
    second = cv2.remap(scene, x + 237 + 2.6 * np.sin(y / 31),
                       y + 21 + 1.5 * np.sin(x / 37), cv2.INTER_LINEAR)
    with TemporaryDirectory(prefix="xiyuan-pair-", dir=dest.parent) as tmp:
        a, b = Path(tmp) / "left.png", Path(tmp) / "right.png"
        write_image(a, scene[:228, :490])
        write_image(b, second)
        result = StitchPipeline(config).run(a, b)
        # Use the actual click handler, worker, and completion signal. A visible
        # checkbox alone doesn't prove the one-click workflow works when frozen.
        previous_root = window.output_root
        try:
            window.output_root = Path(tmp) / "pro"
            if settings_preview:
                _settings_preview(app, window, settings_preview)
            demo = _exercise_welcome(app, window, preview)
            library = _exercise_library(app, window)
            window.set_input("a", a)
            window.set_input("b", b)
            if not window.auto_pro.isEnabled() or window.auto_pro.isChecked():
                raise RuntimeError("Smart Auto-Pro must be enabled but opt-in for a loaded pair")
            window.auto_pro.click()
            deadline = time.monotonic() + 60
            while window._is_busy() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.01)
            if (window._is_busy() or not window.auto_pro.isChecked() or window.result is None
                    or not window.result.metrics.get("auto_pro") or not window.last_output
                    or not (window.last_output / "auto_pro_report.json").is_file()):
                raise RuntimeError("One-click Smart Auto-Pro didn't deliver an offline result")
            pro_result = window.result
            window.auto_pro.click()
            if window.auto_pro.isChecked() or window.result is not pro_result:
                raise RuntimeError("Returning to manual mode lost the Pro result")
        finally:
            window.output_root = previous_root
    m = result.metrics
    seam_pixels = int(np.count_nonzero(result.seam_mask))
    borders = m["outpainting"]
    if not (m["inliers"] >= 8 and m["warp_mode_applied"] == "apap"
            and seam_pixels > 0 and m["clear_fusion_method"] == "optimal_multiband"
            and m["clear_bands"] >= 2 and borders["mode"] == "fast_local"
            and borders["outpainted_area_pct"] > 0 and borders["valid_changed_pixels"] == 0
            and borders["remaining_black_pixels"] == 0):
        raise RuntimeError("Self-check failed: incomplete registration, seam, blend or border fill")
    window._on_result(result)
    window.show()
    app.processEvents()
    if not window.isVisible() or window.result is not result:
        raise RuntimeError("Studio failed to display the stitched panorama")
    modes = _check_workspaces(app, window)
    png = dest.with_suffix(".png")
    write_image(png, result.final_image)
    if not np.array_equal(read_image(png), result.final_image):
        raise RuntimeError("Panorama PNG failed lossless round-trip")
    frozen = bool(getattr(sys, "frozen", False))
    bundled = []
    virtual = []
    if frozen:
        internal = Path(sys._MEIPASS).resolve()
        if any(not Path(path).resolve().is_relative_to(internal) for path in sys.path):
            raise RuntimeError("External Python import search path in frozen runtime")
        for name, module in sys.modules.copy().items():
            filename = getattr(module, "__file__", None)
            if filename and not filename.startswith("<"):
                path = Path(filename)
                # The bootloader (struct.pyc, pyimod*.pyc) and PySide's
                # signature support expose in-memory code via virtual names.
                # They are not files read from CWD, which is not on sys.path.
                if not path.is_absolute() and not path.exists():
                    virtual.append(name)
                elif not path.resolve().is_relative_to(internal):
                    raise RuntimeError(f"Module {name} was loaded outside the extracted runtime")
                else:
                    bundled.append(name)
    report = dict(status="passed", version=__version__, frozen=frozen, bundled_modules_checked=len(bundled),
                  welcome_demo=demo, builtin_demos=library,
                  qt_platform=app.platformName(), window_title=window.windowTitle(), network_guard=True,
                  workspaces=modes, smart_auto_pro_pair_control=window.auto_pro.isVisible(),
                  smart_auto_pro_toggle_verified=True,
                  quad_views=len(window.quad_view.views), virtual_modules=virtual,
                  pair_registration={key: window.config["registration"][key]
                                     for key in ("auto_lens_undistort", "extreme_matching")},
                  finish_controls={key: window.config["postprocess"][key]
                                   for key in ("upright_mode", "color_preset")},
                  input_pngs=2, registration=m["warp_mode_applied"], inliers=m["inliers"],
                  seam_pixels=seam_pixels, fusion=m["clear_fusion_method"], bands=m["clear_bands"],
                  outpainting=borders, panorama_png=png.name, image_shape=list(result.final_image.shape))
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    window.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="studio-self-check.json", help="Destination for the JSON report")
    parser.add_argument("--desktop-preview", type=Path, help="Optional PNG of the actual welcome and demo result windows")
    parser.add_argument("--settings-preview", type=Path, help="Capture the five-demo chooser and blank settings dialog")
    args = parser.parse_args(argv)

    def deny_network(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            raise RuntimeError("Network is disabled during the studio self-check")

    sys.addaudithook(deny_network)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    # Self-checks are never entitled to the current user's provider, even when
    # a customer runs the command manually rather than via the release builder.
    with TemporaryDirectory(prefix="looma-check-") as blank:
        for key in ("APPDATA", "LOCALAPPDATA", "HOME", "USERPROFILE", "XDG_CONFIG_HOME", "CODEX_HOME"):
            os.environ[key] = blank
        for key in ("LOOMA_SDXL_PYTHON", "XIYUAN_SDXL_PYTHON"):
            os.environ.pop(key, None)
        from PySide6.QtWidgets import QApplication
        from .gui import XiyuanStudio
        app = QApplication.instance() or QApplication([])
        app.setStyle("Fusion")
        window = XiyuanStudio(output_root=Path(blank) / "runs")
        try:
            run_self_check(app, window, args.output, preview=args.desktop_preview, settings_preview=args.settings_preview)
        finally:
            window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
