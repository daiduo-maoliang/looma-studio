"""The checked-in filing artifacts, public receipt and validation failure paths."""

import json
import re
import shutil

import pytest
from PIL import Image

from scripts.order34_guide import FUNCTIONS, TECHNIQUE, TECHNIQUE_SHORT, guide_text
from scripts.order34_layout import AUDIT, GUIDE, KIT, MANUAL, REPORT, SOURCE, TITLE
from scripts.verify_order34_cpcc_kit import AuditError, Word, check_code, check_header, digest, scan, verify


def test_receipt_is_bound_to_delivered_bytes():
    receipt = json.loads((KIT / REPORT).read_text("utf-8"))
    assert receipt["software"] == TITLE and receipt["passed"] is True
    assert receipt["source_inventory"]["effective_lines"] == 18_754
    assert receipt["source_inventory"]["file_count"] == 93
    assert receipt["pdf"][SOURCE]["code_lines_per_page"] == [52] * 60
    assert receipt["pdf"][SOURCE]["ordinal_ranges"] == [[1, 1560], [17195, 18754]]
    assert 16 <= receipt["pdf"][MANUAL]["pages"] <= 20
    for name in (SOURCE, MANUAL):
        data = (KIT / name).read_bytes()
        info = receipt["pdf"][name]
        assert data.startswith(b"%PDF-") and info["sha256"] == digest(data)
        assert info["bytes"] == len(data) < 30_000_000
    assert digest(AUDIT.read_bytes()) == receipt["visual_audit"]["sha256"]
    with Image.open(AUDIT) as plate:
        assert plate.width >= 1600 and plate.height >= 1200


@pytest.mark.skipif(not all(shutil.which(exe) for exe in ("pdftotext", "pdfimages")),
                    reason="Independent PDF content check requires Poppler")
def test_binary_audit_recomputes_receipt():
    saved = json.loads((KIT / REPORT).read_text("utf-8"))
    saved.pop("visual_audit")
    assert verify(render=False) == saved


def test_guide_is_current_and_has_usable_field_lengths():
    guide = (KIT / GUIDE).read_text("utf-8")
    assert guide == guide_text(18_754)
    assert 250 <= len(FUNCTIONS) <= 400 and 200 <= len(TECHNIQUE) <= 350
    assert 0 < len(TECHNIQUE_SHORT) <= 100
    for field in ("织幕全景图像拼接软件", "织幕全景", "V3.0", "2026-11-29", "18754"):
        assert f"`{field}`" in guide
    assert "[请本人填写]" in guide and not scan(guide, brand=False)
    assert len(re.findall(r"^\d+\. \*\*", guide, re.M)) == 6
    assert len(re.findall(r"^- \[ \] \d\d ", guide, re.M)) == 10


@pytest.mark.parametrize(("probe", "tag"), [
    ("SPDX-License-Identifier: " + "example", "license_notice"),
    ("学号：" + "0" * 9, "student_number"),
    ("1" + "38" + "0" * 8, "mobile"),
    ("api_key=" + "'" + "x" * 15 + "'", "assigned_secret"),
    ("C:" + "/Users/" + "fixture", "home_path"),
    ("xi" + "yuan", "legacy_brand"),
])
def test_sensitive_signatures_are_not_reported_verbatim(probe, tag):
    assert scan(probe) == [tag]
    assert not scan("import cv2\nfrom PySide6 import QtCore")


def test_a_foreign_header_cannot_be_hidden_by_a_correct_body_title():
    words = [Word("其他名称 V3.0", 34, 24, 160, 37), Word(TITLE, 34, 86, 160, 98),
             Word("第 1 页 / 共 60 页", 495, 24, 560, 36)]
    with pytest.raises(AuditError, match="页眉"):
        check_header(words, 1, 60)


def test_51_rows_and_a_footer_do_not_pass_for_52_lines():
    rows = [Word("pass", 34, 89 + 13 * i, 50, 99 + 13 * i) for i in range(51)]
    rows.append(Word("52", 34, 810, 48, 819))
    with pytest.raises(AuditError, match="52"):
        check_code(rows, [None] * 52, 1)
