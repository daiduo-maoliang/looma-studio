"""Keep the release scanner fail-closed for actual values, not API field names."""
import io
import json
import marshal
import zlib
from zipfile import ZipFile

import pytest

from scripts.audit_v23_release import Audit


@pytest.mark.parametrize(("text", "rule"), [
    ("sk-" + "a1" * 13, "provider_key"),
    ("gho_" + "z9" * 12, "provider_key"),
    ("Authorization: Bearer " + "k0" * 10, "bearer"),
    ("KGAT_" + "x01" * 8, "provider_key"),
    ("KAGGLE_KEY=" + "afe2" * 8, "secret_assignment"),
    ('{"key":"' + "caf1" * 8 + '"}', "legacy_kaggle_key"),
    ("联系电话：" + "138" + "-2468" + "-0864", "cn_mobile"),
    ("学号：" + "xy" + "203" * 3, "labelled_student_id"),
    ("ident=" + "02" * 5 + "1", "bare_11_digit_id"),
], ids=("provider-format", "oauth-format", "auth-header", "kaggle-format", "env-assignment",
        "legacy-json", "mobile", "student", "unlabelled-id"))
def test_matching_release_signatures_never_echo_values(text, rule):
    audit = Audit()
    audit.content("example.log", text.encode("utf-16"))
    assert rule in {item["rule"] for item in audit.hits}
    assert text not in json.dumps(audit.result(), ensure_ascii=False)


def test_nested_office_fragments_and_python_constants():
    marker = "Bearer " + "xa" * 10
    xml = ('<doc xmlns:n="urn:test"><n:p><n:t>学号：</n:t><n:r><n:t>'
           + "AB" + "012" * 3 + '</n:t></n:r></n:p></doc>').encode()
    body = io.BytesIO()
    with ZipFile(body, "w") as out:
        out.writestr("word/content.xml", xml)
        out.writestr("module.pyc", bytes(16) + marshal.dumps(compile("msg=" + repr(marker), "module", "exec")))
    audit = Audit()
    audit.content("nested.zip", body.getvalue())
    assert {"labelled_student_id", "bearer"} <= {item["rule"] for item in audit.hits}


def test_compressed_png_metadata_not_skipped():
    def chunk(kind, data):
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
    metadata = b"comment\0\0" + zlib.compress(b"Bearer " + b"abc" * 6)
    audit = Audit()
    audit.content("sample.png", b"\x89PNG\r\n\x1a\n" + chunk(b"zTXt", metadata) + chunk(b"IEND", b""))
    assert any(item["rule"] == "bearer" for item in audit.hits)


def test_scientific_metrics_and_runtime_tokens_are_not_credentials():
    audit = Audit()
    audit.content("metrics.json", b'{"error":0.' + b"14" * 5 + b'1,"token":"use env"}')
    assert not audit.finding_count
