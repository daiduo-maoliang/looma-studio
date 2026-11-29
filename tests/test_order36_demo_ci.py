"""Public, CPU-only acceptance checks on the shipped files (never re-encode)."""
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageSequence
import yaml


ROOT = Path(__file__).resolve().parents[1]
MP4 = ROOT / "docs/结题交付大礼包/02-结题答辩材料/LoomaStudio-v3.0-答辩演示视频.mp4"
LOOP = ROOT / "docs/assets/looma-demo-loop.webp"
AUDIT = ROOT / "outputs/order36-demo-video-20261129/video_keyframes_audit.png"
WORKFLOW = ROOT / ".github/workflows/verify.yml"
URL = "https://github.com/patimaheira283-hash/looma-studio/actions/workflows/verify.yml"


def test_mp4_decodes_to_eof_and_matches_six_audit_tiles():
    assert 0 < MP4.stat().st_size < 12_000_000
    checks = [round(t*24) for t in (2, 13, 18.9, 25.5, 32, 40.4)]
    with Image.open(AUDIT) as sheet:
        assert sheet.format == "PNG" and sheet.size == (1280, 1080)
        tiles = np.asarray(sheet.convert("RGB"))
    cap = cv2.VideoCapture(str(MP4))
    try:
        assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-24) < .01
        declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (720, 1280, 3)
            assert frame[::16, ::16].mean() > 10, f"dark frame {count}"
            if count in checks:
                i = checks.index(count)
                x, y = i%2*640, i//2*360
                ref = tiles[y:y+360, x:x+640]
                thumb = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                # Allow decoder differences and area vs. Lanczos thumbnailing.
                assert np.abs(thumb.astype(float)-ref).mean() < 5
            count += 1
        assert count == declared == 50*24
    finally:
        cap.release()


def test_readme_preview_plays_and_loops():
    assert 0 < LOOP.stat().st_size < 3_500_000
    with Image.open(LOOP) as im:
        assert im.format == "WEBP" and im.size == (960, 540)
        assert im.is_animated and im.info["loop"] == 0 and im.n_frames > 40
        duration = 0
        for frame in ImageSequence.Iterator(im):
            frame.load()
            duration += frame.info["duration"]
        assert duration == 12_000


def test_public_workflow_yaml_and_readme_links():
    # BaseLoader keeps the GitHub Actions key 'on' a string, unlike YAML 1.1.
    workflow = yaml.load(WORKFLOW.read_text("utf8"), Loader=yaml.BaseLoader)
    assert {"push", "pull_request", "workflow_dispatch"} <= workflow["on"].keys()
    job = workflow["jobs"]["public-core"]
    assert set(job["strategy"]["matrix"]["os"]) == {"windows-latest", "ubuntu-latest"}
    assert job["env"]["QT_QPA_PLATFORM"] == "offscreen"
    steps = job["steps"]
    assert any(s.get("with", {}).get("python-version") == "3.12" for s in steps)
    test_step, = [s["run"] for s in steps if "pytest -q" in s.get("run", "")]
    assert {"tests/test_order33_looma_brand.py", "tests/test_order36_demo_ci.py"} <= set(test_step.split())
    readme = (ROOT / "README.md").read_text("utf8")
    assert f'href="{URL}"' in readme and f'src="{URL}/badge.svg"' in readme
    gallery = readme.split("## 一眼看懂效果", 1)[1].split("**01", 1)[0]
    for path in (LOOP, MP4, AUDIT):
        assert path.relative_to(ROOT).as_posix() in re.findall(r'\]\(([^)]+)\)', gallery)
        assert path.is_file()
