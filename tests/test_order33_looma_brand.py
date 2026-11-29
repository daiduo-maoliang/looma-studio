"""Public Looma entry points and compatibility with real pre-rebrand projects."""
from importlib.metadata import EntryPoint
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Thread
from urllib.request import urlopen

import numpy as np
from PIL import Image
import pytest

import looma
import xiyuan_mvp
from xiyuan_mvp.project_io import load_looma_project, load_xiyuan_project, save_looma_project
from xiyuan_mvp.web_server import create_server

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def test_public_import_is_same_engine():
    assert looma.__version__ == xiyuan_mvp.__version__ == "3.0.0"
    assert looma.StitchPipeline is xiyuan_mvp.StitchPipeline


@pytest.mark.parametrize("name", ["looma", "looma-studio"])
def test_console_entry_point_maps_to_live_cli(name, capsys):
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text("utf8"))["project"]["scripts"]
    cli = EntryPoint(name=name, value=scripts[name], group="console_scripts").load()
    assert cli(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "Looma Studio 3.0.0"


@pytest.mark.parametrize(("args", "token"), [
    (["--version"], "Looma Studio 3.0.0"),
    (["serve", "--help"], "--port"),
    (["--help"], "--auto-pro"),
])
def test_module_cli(args, token):
    cmd = [sys.executable, "-X", "utf8", "-m", "looma", *args]
    result = subprocess.run(cmd, check=True, capture_output=True, encoding="utf8", timeout=20)
    assert token in result.stdout


def test_reopen_real_legacy_project_and_save_as_looma(tmp_path):
    legacy = ROOT / "outputs/order18-interactive-web-studio-20261128/demo_project.xiyuan"
    original = load_looma_project(legacy)
    output = tmp_path / "looma-project.looma"
    save_looma_project(output, original)
    # A new extension does not change the archive contract, checksums or pixels.
    for reader in (load_looma_project, load_xiyuan_project):
        reopened = reader(output)
        assert reopened.source_bytes == original.source_bytes
        assert reopened.registration == original.registration
        np.testing.assert_array_equal(reopened.constraints.keep_right_mask,
                                      original.constraints.keep_right_mask)
        np.testing.assert_array_equal(reopened.preview_bgr, original.preview_bgr)


def test_web_brand_and_live_health():
    with create_server("127.0.0.1", 0) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/", timeout=10) as reply:
                page = reply.read().decode("utf8")
            assert '<span class="brand-name">Looma Studio</span>' in page
            assert "织幕全景工作台 · v3.0" in page
            assert 'accept=".looma,.xiyuan"' in page
            assert "looma-project.looma" in page and "looma-panorama.png" in page
            with urlopen(base + "/api/health", timeout=10) as reply:
                assert reply.status == 200
                data = json.load(reply)
            assert data["brand"] == "Looma Studio" and data["version"] == looma.__version__
            assert data["modules"] and all(data["modules"].values())
        finally:
            server.shutdown()
            worker.join(10)


def test_homepage_uses_one_brand_and_release_destination():
    text = (ROOT / "README.md").read_text("utf8")
    repo = "https://github.com/patimaheira283-hash/looma-studio"
    pages = "https://patimaheira283-hash.github.io/looma-studio/"
    zip_url = f"{repo}/releases/download/v3.0.0/LoomaStudio-v3.0.0-win64.zip"
    assert {repo, pages, zip_url} <= set(re.findall(r'https://[^)"<>\s]+', text))
    assert "xiyuan-stitch/" not in text.lower()
    assert "<h1>Looma Studio · 织幕</h1>" in text
    assert "真实实验与诚实边界 · No Hype Policy" in text
    assert "python -m looma serve --port 8765" in text
    assert re.search(r"python -m looma .*?--auto-pro", text)
    credit = "本项目同时作为复旦大学「曦源」本科生学术研究资助计划（FDUROP）课题成果参与结项。"
    assert text.rstrip().endswith(f"*{credit}*") and text.count("FDUROP") == text.count("曦源") == 1


def test_homepage_assets_are_real_and_all_listed():
    text = (ROOT / "README.md").read_text("utf8")
    links = set(re.findall(r'docs/assets/[^)"<>\s]+\.png', text))
    for filename in ("readme-hero-v3.png", "showcase-web-studio-v3.png"):
        assert f"docs/assets/{filename}" in links
    for link in links:
        with Image.open(ROOT / link) as im:
            im.load()
            assert im.format == "PNG"
            if link.endswith("readme-hero-v3.png"):
                assert im.size == (1600, 520)
