"""Regressions for the portable (windowed executable + CLI + Web) contract."""
import sys
from zipfile import ZipFile

import pytest

from scripts import build_v2_release as release, desktop_entry
from xiyuan_mvp import __version__


def test_desktop_cli_uses_real_parser(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["XiyuanStudio.exe", "--cli", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        desktop_entry.main()
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert all(flag in help_text for flag in ("--mosaic-2d", "--spherical-360", "--video",
                                              "--extreme-matching", "--tiled-multiband"))


def test_desktop_web_alias_uses_real_parser(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["XiyuanStudio.exe", "serve", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        desktop_entry.main()
    assert exit_info.value.code == 0
    assert "--port" in capsys.readouterr().out


def test_windowed_version_does_not_start_gui(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["XiyuanStudio.exe", "--version"])
    assert desktop_entry.main() == 0
    assert capsys.readouterr().out.strip() == __version__


@pytest.mark.parametrize("corrupt", ["default.yaml", "web_studio.html", "spherical_viewer.html"])
def test_archive_audit_rejects_stale_assets(tmp_path, corrupt):
    archive = tmp_path / "candidate.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("XiyuanStudio/XiyuanStudio.exe", b"placeholder")
        for asset in release.BUNDLE_ASSETS:
            contents = (release.ROOT / "xiyuan_mvp" / asset).read_bytes()
            z.writestr("XiyuanStudio/_internal/xiyuan_mvp/" + asset,
                       contents + b"stale" if asset == corrupt else contents)
    with pytest.raises(ValueError, match="Missing or stale bundle asset: " + corrupt):
        release.audit_zip(archive)
