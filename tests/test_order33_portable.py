"""Release audits must inspect the rebranded layout, not just the old basename."""
import pytest

from scripts import build_v2_release as release
from scripts.audit_v23_release import Audit


def test_archive_layout_uses_one_loomastudio_root():
    assert release.ZIP_NAME == "LoomaStudio-v3.0.0-win64.zip"
    release.check_name("LoomaStudio/LoomaStudio.exe", outer=True)
    release.check_name("LoomaStudio/_internal/configs/default.yaml", outer=True)
    with pytest.raises(ValueError, match="Unexpected release layout"):
        release.check_name("XiyuanStudio/_internal/configs/default.yaml", outer=True)


@pytest.mark.parametrize("brand", ["LoomaStudio", "XiyuanStudio"])
def test_privacy_scan_enters_both_executable_formats(brand, monkeypatch):
    audit = Audit()
    entered = []
    monkeypatch.setattr(audit, "executable", lambda name, data: entered.append(name))
    member = f"{brand}/{brand}.exe"
    audit.content(member, b"MZ\0")
    assert entered == [member]
