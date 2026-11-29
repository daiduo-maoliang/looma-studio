"""Build the Order 30 portable ZIP without replacing any earlier release artifact.

    python scripts/package_order30_web_studio.py

--skip-freeze uses the existing Order 30 freezer output, *never* skips audits.
The ZIP is intentionally not tracked in Git; its compact verification receipt is.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __package__:
    from . import build_v2_release as release
else:
    import build_v2_release as release


ROOT = release.ROOT
WORK = ROOT / ".work" / "order30-freezer"
DIST = ROOT / ".work" / "order30-dist"
OUT = ROOT / "outputs" / "order30-web-studio-v3-20261129"
ZIP_NAME = "XiyuanStudio-web-v3-win64.zip"
RECEIPT = "frozen_web_check.json"


@contextmanager
def _release_layout():
    for path in (WORK, DIST, OUT):
        if path.resolve() != path:
            raise ValueError("Order 30 staging or evidence path is redirected")
        path.mkdir(parents=True, exist_ok=True)
    previous = release.WORK, release.DELIVERY, release.EVIDENCE
    release.WORK, release.DELIVERY, release.EVIDENCE = WORK, DIST, OUT
    try:
        yield
    finally:
        release.WORK, release.DELIVERY, release.EVIDENCE = previous


def _check_extracted(archive):
    # Local temporary directory, but never execute from the source tree's
    # package directory or the freezer's dist. No Python/venv/PATH inheritance.
    with TemporaryDirectory(prefix="order30-extracted-", dir=WORK.parent) as scratch:
        sandbox = Path(scratch).resolve()
        env_home = sandbox / "empty-home"
        cwd = sandbox / "workspace"
        for folder in (cwd, env_home / "Local", env_home / "Roaming", env_home / "Temp"):
            folder.mkdir(parents=True)
        with ZipFile(archive) as zf:
            # Called only after audit_zip verified every name, CRC, nested
            # archive, bundled source module and packaged data resource.
            zf.extractall(sandbox / "app")
        exe = sandbox / "app" / release.NAME / (release.NAME + ".exe")
        system = Path(os.environ["SystemRoot"])
        env = {
            "SystemRoot": str(system), "WINDIR": str(system),
            "PATH": os.pathsep.join(map(str, (system/"System32", system))),
            "COMSPEC": str(system / "System32" / "cmd.exe"),
            "USERPROFILE": str(env_home), "HOME": str(env_home),
            "LOCALAPPDATA": str(env_home / "Local"), "APPDATA": str(env_home / "Roaming"),
            "TMP": str(env_home / "Temp"), "TEMP": str(env_home / "Temp"),
            "QT_QPA_PLATFORM": "offscreen", "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        }
        result = release.verify_web(exe, cwd, env)
        if result["health"].get("studio_version") != "3.0":
            raise RuntimeError("Wrong version of the extracted Web Studio")
        # No ports, IDs, rendered pixels, absolute paths, or environment values.
        return dict(exe_sha256=release.sha256(exe), exe_bytes=exe.stat().st_size,
                    extracted_from_candidate_zip=True, os_only_path=True, fresh_profile=True,
                    health_status=result["health"]["status"], loopback_only=result["loopback_only"],
                    web_html_bytes=result["web_html_bytes"], workflow_ms=result["workflow_milliseconds"],
                    viewer_and_certificate_checked=True)


def package(*, skip_freeze=False):
    """Publish only a fully audited candidate exercised from a fresh extracted copy."""
    if os.name != "nt":
        raise RuntimeError("This release must be exercised on Windows x64")
    with _release_layout():
        if not skip_freeze:
            release.freeze()
        print("Checking freezer provenance…", flush=True)
        provenance = release.check_provenance()
        with TemporaryDirectory(prefix="order30-candidate-", dir=WORK) as staging:
            temp = Path(staging)
            candidate = temp / ZIP_NAME
            print("Packing explicit freezer collection…", flush=True)
            release.pack(candidate)
            print("Auditing resources, sources, archive names and binary contents…", flush=True)
            audit = release.audit_zip(candidate, app_sources=provenance["application_sources"])
            if audit["violations"] or not audit["current_source_modules_verified"]:
                raise RuntimeError("Incomplete frozen code audit")
            print("Running verified ZIP's Web Studio on loopback…", flush=True)
            live = _check_extracted(candidate)
            report = dict(
                status="passed", studio_version="3.0", engine_version=release.VERSION,
                verified_utc=datetime.now(timezone.utc).isoformat(),
                zip=ZIP_NAME, zip_bytes=candidate.stat().st_size, sha256=release.sha256(candidate),
                provenance_inputs=provenance["checked_input_entries"],
                audit={key: audit[key] for key in (
                    "zip_members", "nested_zip_members", "exe_members", "pyz_modules",
                    "current_source_modules_verified", "verified_resource_count", "violations")},
                extracted_web=live,
            )
            receipt = temp / RECEIPT
            receipt.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            candidate.replace(OUT / ZIP_NAME)
            receipt.replace(OUT / RECEIPT)
    print(f"Verified {report['zip']}: {report['zip_bytes']:,} bytes, SHA-256 {report['sha256']}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-freeze", action="store_true",
                        help="Reuse .work/order30-dist; compare its contents to current sources")
    package(skip_freeze=parser.parse_args().skip_freeze)
