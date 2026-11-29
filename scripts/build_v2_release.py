"""Build, audit and independently exercise the Windows x64 portable studio.

    # Run from the project/worktree root with the prepared release venv:
    python scripts/build_v2_release.py

The default smoke test extracts into a new directory outside the checkout
(LOOMA_ACCEPTANCE_TEMP can select its parent). Hosts with a worktree-only
write policy may pass --mapped-scratch; that mode uses an empty SUBST drive
backed by worktree scratch, and the receipt explicitly distinguishes the two.
The ZIP is published only after source/resource comparison, detached GUI/CLI
and HTTP checks, and the decompressed credential/PII audit pass.

No user photographs, model caches, provider profiles or repository snapshots
are release inputs. Only the freezer's output may enter the distribution.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import hashlib
import http.client
from importlib.metadata import distribution
import importlib.util
import io
import json
import locale
import marshal
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import stat
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable).resolve()
VERSION = runpy.run_path(str(ROOT / "xiyuan_mvp/__init__.py"))["__version__"]
NAME = "LoomaStudio"
LEGACY_NAME = "XiyuanStudio"  # read-only audit of historical ZIPs
ZIP_NAME = f"{NAME}-v{VERSION}-win64.zip"
WORK = ROOT / ".work" / f"v{VERSION}-freezer"
DELIVERY = ROOT / "deliverables" / f"v{VERSION}"
EVIDENCE = ROOT / "outputs" / "order38-settings-demos-20261129"
EVIDENCE_INDEX = {
    "desktop_preview": "desktop_settings_and_demos.png",
    "checksum": "SHA256SUMS.txt",
}
BUNDLE_ASSETS = ("default.yaml", "web_studio.html", "spherical_viewer.html",
                 "web_demo/courtyard.jpg", "web_demo/kloofendal.jpg", "web_demo/masonry.jpg",
                 "web_demo/SOURCES.md")
# Entries here are required in the freezer manifest AND compared as bytecode
# against the worktree. Include dynamically probed Web Studio engine modules.
ENGINE_MODULES = (
    "cli", "gui", "desktop_workspace", "desktop_theme", "desktop_services", "studio_actions", "studio_widgets",
    "history_stack", "batch_queue", "builtin_demos", "engine_settings", "desktop_settings", "web_settings",
    "studio_self_check", "local_gpu_runtime", "video_studio", "video_panorama", "_video_keyframes",
    "dynamic_ghost_cleaner", "layered_parallax", "hdr_exposure_fusion", "spherical_pano",
    "spherical_blend", "spherical_features", "spherical_pose", "spherical_render", "pano_viewer_export",
    "perf_engine", "hierarchical_seam", "seam_detail_enhancer", "web_server", "interactive_seam",
    "web_workflows", "web_demos", "web_finish", "web_codec",
    "local_flow_align", "_flow_geometry", "hard_seam_snap", "smart_auto_pro",
    "auto_pro_geometry", "_auto_pro_lens_guard", "auto_pro_appearance",
    "project_io", "lens_undistort", "lens_geometry", "lens_evidence", "extreme_matching",
    "_extreme_features", "registration_enhancements", "mosaic_2d", "mosaic_2d_compose",
    "mosaic_2d_geometry", "pano_postprocess", "smart_eraser", "upright_geometry",
    "optimal_seam", "apap_registration", "cloud_seam_repair", "sdxl_inpainting", "offline_sdxl_outpaint_v2",
    "multi_stitch", "auto_seam_router", "outpaint_borders", "pano_quality_audit", "pano_quality_report",
)
# Independently assert presence as well as truth: a removed probe is a failure.
HEALTH_REQUIRED = {
    "sdxl_inpainting", "dynamic_ghost_cleaner", "layered_parallax", "video_panorama",
    "hdr_exposure_fusion", "spherical_pano", "perf_engine", "seam_detail_enhancer",
    "local_flow_align", "smart_auto_pro", "offline_sdxl_outpaint_v2", "pipeline", "project_io",
    "interactive_seam", "web_studio", "lens_undistort", "extreme_matching",
    "mosaic_2d", "upright_geometry", "smart_eraser", "pano_postprocess", "pano_quality_audit",
}


def public_resources():
    """Only version-controlled presets, studio pages and curated showcase materials."""
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "configs", "gpt_fusion_mvp/web", "deliverables/final-showcase"],
        cwd=ROOT).decode("utf-8").split("\0")
    resources = {path for path in paths if path and Path(path).suffix.lower() in
                 {".yaml", ".json", ".html", ".js", ".css", ".png", ".jpg", ".jpeg", ".webp", ".svg"}}
    return sorted(resources | {f"xiyuan_mvp/{name}" for name in BUNDLE_ASSETS})


def require_flagship_resources(resources):
    required = {"configs/default.yaml", "configs/sdxl-inpaint-pro.yaml", *(f"deliverables/final-showcase/{name}.html"
                for name in ("interactive_showcase", "viewer_360", "quality_certificate"))}
    if not required <= set(resources):
        raise ValueError(f"Missing tracked release resources: {sorted(required - set(resources))}")


# Never collect optional model runtimes or developer/experiment stacks.
EXCLUDED = (
    "torch", "torchvision", "kornia", "diffusers", "transformers", "peft", "skimage",
    "lpips", "kaggle", "matplotlib", "pandas", "IPython", "pytest", "tensorboard", "notebook",
    "jupyter", "tkinter", "onnxruntime", "tensorflow", "huggingface_hub", "accelerate",
    "setuptools", "sphinx", "sympy",
)

# Real provider/credential formats and quoted secret assignments. The matched
# bytes are never included in exception strings or machine-readable reports.
TOKEN = re.compile(
    rb"(?:(?<![A-Za-z0-9])sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|"
    rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
    rb"(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35}|hf_[A-Za-z0-9]{25,}|"
    rb"xox[baprs]-[0-9A-Za-z-]{20,}|-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----[\r\n]+[A-Za-z0-9+/=]{16,})"
)
ASSIGNMENT = re.compile(
    rb'''(?i)\b(?:api[_-]?key|access[_-]?token|client[_-]?secret|aws_secret_access_key|password)["']?'''
    rb'''\s*[:=]\s*["']([A-Za-z0-9+/=._-]{16,})["']'''
)
SENSITIVE_NAMES = {
    ".env", ".netrc", "_netrc", ".git-credentials", ".pypirc", ".npmrc", "id_rsa", "id_ed25519",
    "kaggle.json", "fusion-provider.json", "credentials", "credentials.json", "application_default_credentials.json",
    "auth.json", "secrets.json", "secrets.toml", "config.toml", "token.json", "engine-settings.json",
    ".git", ".ssh", ".aws", ".venv",
}
SENSITIVE_SUFFIXES = {
    ".doc", ".docx", ".docm", ".ppt", ".pptx", ".xls", ".xlsx", ".pdf", ".pst", ".ost", ".kdbx",
    ".key", ".pfx", ".p12", ".ppk", ".jks", ".pth", ".pt", ".ckpt", ".safetensors", ".gguf", ".onnx",
    ".tflite", ".joblib", ".pickle", ".pkl", ".h5", ".hdf5", ".bin",
}


def check_name(name, *, outer=False, bundle=NAME):
    parts = name.rstrip("/").split("/")
    p = PurePosixPath(name.lower())
    if (not name or "\\" in name or ":" in name or "\0" in name or
            any(not n or n in (".", "..") or n.endswith((".", " ")) or
                Path(n).is_reserved() for n in parts)):
        raise ValueError("Unsafe archive member path")
    if outer and not (name == f"{bundle}/{bundle}.exe" or name.startswith(f"{bundle}/_internal/")):
        raise ValueError("Unexpected release layout")
    if (any(n in SENSITIVE_NAMES or n.startswith(".env.") or n.endswith(".env") or
            re.match(r"(?:client[_-]?secret|service[_-]?account|credentials)[._-]", n)
            for n in p.parts) or p.suffix in SENSITIVE_SUFFIXES or
            (p.suffix == ".pem" and p.name != "cacert.pem")):
        raise ValueError("Prohibited credential, personal document or model filename")


# SciPy 1.18.1 win_amd64 wheel RECORD: an Itanium C++ symbol for the HiGHS
# callback contains a provider-like substring *inside* its function name.
# Pin the upstream file, position and match, not a file/extension allowlist.
REVIEWED_SYMBOLS = {
    **{(f"{bundle}/_internal/scipy/optimize/_highspy/_core.cp312-win_amd64.pyd", 5845222):
       ("e6beb8321a4905c9bd0ba0eec2dfa7e27d76a01ab7d0abeab81fcce9ae6732e1",
        "d5ac2d294246fcce24156ebc0dcd9f67e9e538a55d4681d8fa092ae2ab7dae22")
       for bundle in (NAME, LEGACY_NAME)},
    # Pillow 12.3.0 load_default() embeds the public Aileron Regular font as
    # base64. ImageFont.py SHA-256 e9601111f8817e8387fd792b3643e709a5a11febea43cb49de1732e776ba5f60
    # agrees with the installed wheel RECORD; pin both frozen code and bytes.
    ("PIL.ImageFont", 63610):
        ("3253cad4e9112eb77060682c6400e503cfc18803057fde960a7adb85b07a597b",
         "57a26f03da1274be9ce14c3b04dd685a62f78c9424d2e34addf2d925f55b86fe"),
}


def check_bytes(name, data):
    reviewed = []
    for match in TOKEN.finditer(data):
        expected = REVIEWED_SYMBOLS.get((name, match.start()))
        if expected is None or expected != (hashlib.sha256(data).hexdigest(), hashlib.sha256(match[0]).hexdigest()):
            raise ValueError(f"Credential signature in {name}")
        reason = ("Pillow wheel: Aileron Regular embedded font" if name == "PIL.ImageFont"
                  else "wheel RECORD verified: HiGHS C++ callback symbol")
        reviewed.append(dict(member=name, offset=match.start(), member_sha256=expected[0],
                             match_sha256=expected[1], reason=reason))
    if ASSIGNMENT.search(data):
        raise ValueError(f"Credential signature in {name}")
    # Windows applications can store UTF-16LE instead of UTF-8 credentials.
    if any(marker.encode("utf-16le") in data for marker in
           ("sk-", "ghp_", "github_pat_", "AKIA", "ASIA", "AIza", "hf_", "xox", "PRIVATE KEY", "api_key", "password")):
        for offset in (0, 1):
            packed = data[offset::2]
            if TOKEN.search(packed) or ASSIGNMENT.search(packed):
                raise ValueError(f"Wide credential signature in {name}")
    return reviewed


def runtime_notices():
    """Ship the actual installed wheels' notices, not a historic version's dependency list."""
    yield Path(sys.base_prefix) / "LICENSE.txt", "licenses/CPython"
    for name in ("Qt-GPL-3.0.txt", "Qt-LGPL-3.0.txt"):
        yield ROOT / "docs/delivery/third-party" / name, "licenses/Qt"
    for pkg in ("PyInstaller", "PySide6", "PySide6_Essentials", "PySide6_Addons", "shiboken6",
                "numpy", "scipy", "opencv-python", "Pillow", "PyYAML", "requests", "urllib3",
                "certifi", "charset-normalizer", "idna", "packaging"):
        dist = distribution(pkg)
        found = False
        for entry in dist.files or ():
            name = entry.name.lower()
            if (not any(word in name for word in ("license", "copying", "notice"))
                    or entry.suffix.lower() not in ("", ".txt", ".md", ".apache", ".bsd")):
                continue
            source = Path(dist.locate_file(entry)).resolve()
            if not source.is_relative_to(Path(sys.prefix).resolve()) or not source.is_file():
                raise ValueError("Missing or external dependency notice")
            yield source, f"licenses/{pkg}/{entry.parent.as_posix()}"
            found = True
        if not found:
            raise ValueError(f"No installed license text found for {pkg}")


def check_provenance():
    """Permit no arbitrary user directory/file as a freezer input."""
    data = ast.literal_eval((WORK / "build" / NAME / "Analysis-00.toc").read_text(encoding="utf-8"))
    trusted = (Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve(),
               Path(os.environ["SystemRoot"]).resolve())
    qt_notices = {f"docs/delivery/third-party/Qt-{kind}-3.0.txt" for kind in ("GPL", "LGPL")}
    assets = set(public_resources())
    app_sources = set()
    count = 0
    for entries in data:
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, tuple) or len(entry) != 3:
                continue
            target, source, kind = entry
            if kind not in {"PYMODULE", "PYMODULE-1", "PYMODULE-2", "PYSOURCE", "BINARY", "DATA", "EXTENSION"}:
                continue
            if source == "-" and kind == "PYMODULE":  # synthetic namespace package: no file input
                continue
            source = Path(source).resolve()
            count += 1
            if any(source.is_relative_to(prefix) for prefix in trusted):
                continue
            if source == WORK / "build" / NAME / "base_library.zip":
                continue
            if not source.is_relative_to(ROOT):
                raise ValueError(f"Unapproved external input for {target}")
            rel = source.relative_to(ROOT).as_posix()
            if not (rel in qt_notices or rel == "scripts/desktop_entry.py" or rel in assets or
                    (source.suffix == ".py" and source.parent in (ROOT / "looma", ROOT / "xiyuan_mvp", ROOT / "gpt_fusion_mvp"))):
                raise ValueError(f"Unapproved repository input for {target}")
            app_sources.add(rel)
            check_bytes(rel, source.read_bytes())
    required = {"scripts/desktop_entry.py", "looma/__init__.py", "looma/__main__.py", *assets}
    required.update(f"xiyuan_mvp/{m}.py" for m in ENGINE_MODULES)
    if not required <= app_sources:
        raise ValueError(f"Freezer provenance is incomplete: {sorted(required - app_sources)}")
    return {"checked_input_entries": count, "application_sources": sorted(app_sources)}


def audit_zip(path, *, app_sources=()):
    """Fail closed; inspect ZIP members, embedded stdlib and the EXE bytecode."""
    totals = dict(zip_members=0, nested_zip_members=0, exe_members=0, pyz_modules=0, violations=0,
                  reviewed_public_symbols=[])
    bundle = NAME
    expected_code = {
        ("desktop_entry" if rel == "scripts/desktop_entry.py" else
         ".".join(Path(rel).with_suffix("").parts).removesuffix(".__init__")):
        compile((ROOT / rel).read_bytes(), rel, "exec", dont_inherit=True, optimize=0)
        for rel in app_sources if rel.endswith(".py")
    }
    totals["current_source_modules_verified"] = len(expected_code)

    def verify_code(name, data):
        if name in expected_code and marshal.loads(data) != expected_code.pop(name):
            raise ValueError(f"Frozen code does not match current source: {name}")

    def walk(zf, level=0):
        if level > 3:
            raise ValueError("Unexpected nesting")
        seen = set()
        for info in zf.infolist():
            name = info.filename
            check_name(name, outer=level == 0, bundle=bundle)
            mode = info.external_attr >> 16
            if name.lower() in seen or stat.S_ISLNK(mode) or info.flag_bits & 1:
                raise ValueError("Duplicate, symbolic-link or encrypted member")
            seen.add(name.lower())
            if info.is_dir():
                continue
            if info.file_size > 250 * 1024**2:
                raise ValueError("Unexpectedly large release member")
            totals["nested_zip_members" if level else "zip_members"] += 1
            data = zf.read(info)  # verifies decompressed bytes and CRC
            totals["reviewed_public_symbols"].extend(check_bytes(name, data))
            if data.startswith(b"PK\x03\x04") or name.lower().endswith((".zip", ".whl")):
                with ZipFile(io.BytesIO(data)) as nested:
                    walk(nested, level + 1)

    with ZipFile(path) as zf, tempfile.TemporaryDirectory(dir=Path(path).parent, prefix="looma-audit-") as temp:
        # The standalone auditor can also diagnose stale assets in older layouts.
        # Release candidates *always* pass provenance and require the Looma layout.
        if not app_sources and zf.namelist() and all(n.startswith(LEGACY_NAME + "/") for n in zf.namelist()):
            bundle = LEGACY_NAME
        exe_name = f"{bundle}/{bundle}.exe"
        walk(zf)
        if exe_name not in zf.namelist():
            raise ValueError("Missing desktop executable")
        totals["verified_assets"] = {}
        for asset in BUNDLE_ASSETS:
            member = f"{bundle}/_internal/xiyuan_mvp/{asset}"
            if member not in zf.namelist() or zf.read(member) != (ROOT / "xiyuan_mvp" / asset).read_bytes():
                raise ValueError(f"Missing or stale bundle asset: {asset}")
            totals["verified_assets"][asset] = hashlib.sha256(zf.read(member)).hexdigest()
        for rel in public_resources():
            member = f"{bundle}/_internal/{rel}"
            if member not in zf.namelist() or zf.read(member) != (ROOT / rel).read_bytes():
                raise ValueError(f"Missing or stale release resource: {rel}")
        totals["verified_resource_count"] = len(public_resources())
        exe = Path(temp) / f"{NAME}.exe"
        exe.write_bytes(zf.read(exe_name))
        from PyInstaller.archive.readers import CArchiveReader
        reader = CArchiveReader(str(exe))
        for name, entry in reader.toc.items():
            totals["exe_members"] += 1
            check_name(name)
            if entry[-1] == "z":
                pyz = reader.open_embedded_archive(name)
                for module in pyz.toc:
                    check_name(module)
                    totals["pyz_modules"] += 1
                    raw = pyz.extract(module, raw=True)
                    if raw:
                        totals["reviewed_public_symbols"].extend(check_bytes(module, raw))
                        verify_code(module, raw)
            else:
                data = reader.extract(name)
                if data:
                    check_bytes(name, data)
                    verify_code(name, data)
        if not totals["pyz_modules"] or not totals["nested_zip_members"]:
            raise ValueError("Embedded Python archives missing or empty")
        if expected_code:
            raise ValueError("Audited application modules missing from archive")
    return totals


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode_stdout(raw):
    """Redirected streams from a Windows GUI executable may use the system ACP."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        # mbcs follows GetACP() even if the invoking build process uses UTF-8 mode.
        # Do not ignore/replace malformed bytes in the acceptance receipt.
        return raw.decode("mbcs" if sys.platform == "win32" else locale.getpreferredencoding(False))


def pack(archive):
    bundle = DELIVERY / NAME
    # A stale or manually copied file in dist must not enter the public ZIP.
    collect, = ast.literal_eval((WORK / "build" / NAME / "COLLECT-00.toc").read_text(encoding="utf-8"))
    expected = {("_internal/" if kind != "EXECUTABLE" else "") + name.replace("\\", "/")
                for name, _, kind in collect}
    files = sorted(p for p in bundle.rglob("*") if p.is_file())
    if {p.relative_to(bundle).as_posix() for p in files} != expected:
        raise ValueError("Portable directory differs from PyInstaller's explicit collection")
    listing = []
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as zf:
        for file in files:
            name = file.relative_to(DELIVERY).as_posix()
            check_name(name, outer=True)
            if not file.resolve().is_relative_to(bundle.resolve()) or file.is_symlink():
                raise ValueError("Linked release input")
            zf.write(file, name)
            listing.append(f"{file.stat().st_size:12d}  {name}\n")
    return listing


def verify_web(exe, cwd, env):
    """Exercise the real frozen CLI, its dynamic imports, and its packaged HTML over loopback."""
    # Port zero avoids guessing or racing another local listener. The server
    # flushes its bound URL on startup; a file rather than readline imposes a hard timeout.
    log = cwd / "web-start.txt"
    deadline = time.monotonic() + 90
    with log.open("wb") as out:
        process = subprocess.Popen([str(exe), "serve", "--host", "127.0.0.1", "--port", "0"],
                                   cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Standalone Web Studio exited at startup: {process.returncode}")
                ready = re.search(rb"Looma Studio: http://127\.0\.0\.1:(\d+)/", log.read_bytes())
                if ready:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Standalone Web Studio did not announce a port")
            conn = http.client.HTTPConnection("127.0.0.1", int(ready[1]), timeout=120)
            try:
                conn.request("GET", "/api/health")
                response = conn.getresponse()
                health = json.loads(response.read())
                modules = health.get("modules", {})
                if (response.status != 200 or health.get("version") != VERSION or health.get("brand") != "Looma Studio"
                        or health.get("status") != "ok" or not HEALTH_REQUIRED <= modules.keys()
                        or not all(v is True for v in modules.values())):
                    raise RuntimeError(f"Standalone Web Studio is degraded: {health}")
                conn.request("GET", "/")
                response = conn.getresponse()
                html = response.read()
                if response.status != 200 or html != (ROOT / "xiyuan_mvp/web_studio.html").read_bytes():
                    raise RuntimeError("Standalone Web Studio did not serve the packaged page")
                tabs = re.findall(rb'<button role="tab" id="tab-([a-z]+)"', html)
                if tabs != [b"pair", b"multi", b"video", b"quality"]:
                    raise RuntimeError("Standalone Web Studio must expose all four workspaces")
                conn.request("GET", "/api/settings")
                response = conn.getresponse()
                state = json.loads(response.read())
                if response.status != 200 or state.get("configured") is not False or "api_key" in state:
                    raise RuntimeError("Standalone Web Studio must start with a secret-free profile")
                conn.request("GET", "/api/demos")
                response = conn.getresponse()
                demos = [d["id"] for d in json.loads(response.read())["demos"]]
                if response.status != 200 or demos != ["courtyard", "brick", "hdr", "pedestrian", "wide"]:
                    raise RuntimeError("Standalone Web Studio catalog incomplete")
                for demo_id in demos:
                    conn.request("POST", "/api/demo", body=json.dumps({"id": demo_id}),
                                 headers={"Content-Type": "application/json"})
                    response = conn.getresponse()
                    pair = json.loads(response.read())
                    if response.status != 200 or not all(pair.get(k) for k in ("left_b64", "right_b64")):
                        raise RuntimeError("Standalone Web Studio failed to serve a capture pair")
                # Exercise packaged capture assets and native engines, not just
                # module availability. Keep only measurements, never session IDs.
                measured = {}
                def post(route, body):
                    conn.request("POST", "/api/" + route, body=json.dumps(body),
                                 headers={"Content-Type": "application/json"})
                    reply = conn.getresponse()
                    result = json.loads(reply.read())
                    if reply.status != 200:
                        raise RuntimeError(f"Packaged workflow {route}: HTTP {reply.status}")
                    measured[route] = result["metrics"]["elapsed_ms"]
                    return result
                sphere = post("multi-stitch", {"use_demo": True, "mode": "spherical_360"})
                video = post("video-pano", {"use_demo": True})
                tiles = post("mosaic-2d", {"use_demo": True})
                audit = post("audit", {"session_id": tiles["session_id"]})
                if not sphere.get("planet_b64") or not video["keyframes"] or len(audit["scores"]) != 6:
                    raise RuntimeError("Packaged Studio returned incomplete results")
                for route in (sphere["viewer_url"], audit["certificate_url"]):
                    conn.request("GET", route)
                    reply = conn.getresponse()
                    if reply.status != 200 or b"data:image/" not in reply.read():
                        raise RuntimeError("Packaged offline HTML artifact is incomplete")
            finally:
                conn.close()
            return {"command": f"{NAME}.exe serve --host 127.0.0.1 --port 0",
                    "loopback_only": True, "health_http_status": 200, "health": health,
                    "web_tabs": [t.decode("ascii") for t in tabs], "web_html_bytes": len(html),
                    "builtin_demos": demos, "cloud_configured_on_first_launch": False,
                    "workflow_milliseconds": measured}
        finally:
            process.terminate()
            process.wait(20)


def verify_mosaic_and_grade(run, cwd, panorama_png):
    """Shuffled crops of the EXE's own offline render; no repository test data."""
    from PIL import Image, ImageChops

    tiles = cwd / "tiles"
    tiles.mkdir()
    with Image.open(panorama_png) as original:
        w, h = original.size
        for i, (x, y) in enumerate(((w//3, h//3), (0, 0), (0, h//3), (w//3, 0))):
            original.crop((x, y, x+2*w//3, y+2*h//3)).save(tiles / f"frame{i}.png")
    mosaic = run("--cli", "--mosaic-2d", "tiles", "--mosaic-model", "affine", "--output-dir", "mosaic")
    result = json.loads((cwd / "mosaic/mosaic.json").read_text("utf-8"))
    nodes, cycles = len(result["tile_graph"]["nodes"]), result["metrics"]["cycle_rank"]
    if nodes != 4 or cycles < 1 or result["metrics"]["mode"] != "global_multiband":
        raise RuntimeError("Standalone mosaic did not perform loop closure")
    grade = run("--cli", "postprocess", "mosaic/mosaic.png", "--output-dir", "grade",
                "--color-preset", "monochrome_fine")
    with Image.open(cwd / "grade/finished.png") as finished:
        r, g, b = finished.convert("RGB").split()
        if (ImageChops.difference(r, g).getbbox() or ImageChops.difference(r, b).getbbox()
                or r.getextrema()[0] == r.getextrema()[1]):
            raise RuntimeError("Standalone postprocess did not produce a monochrome photograph")
    return {"mosaic": {**mosaic, "tiles": nodes, "cycle_rank": cycles},
            "grade": {**grade, "png_sha256": sha256(cwd / "grade/finished.png")}}


@contextmanager
def acceptance_root(mapped_scratch):
    if not mapped_scratch:
        with tempfile.TemporaryDirectory(prefix="looma-accept-", dir=os.environ.get("LOOMA_ACCEPTANCE_TEMP")
                                         or os.environ.get("XIYUAN_ACCEPTANCE_TEMP")) as scratch:
            root = Path(scratch).resolve()
            if root.is_relative_to(ROOT) or ROOT.is_relative_to(root):
                raise RuntimeError("Verification must be outside the checkout")
            yield root
        return

    # Restricted build hosts: keep every byte in the authorized workspace but
    # expose only the fresh extraction, not a checkout ancestor, on this drive.
    # This is a distinct DOS namespace, not a separate physical volume or VM.
    subst = Path(os.environ["SystemRoot"]) / "System32/subst.exe"
    with tempfile.TemporaryDirectory(dir=WORK, prefix="looma-detached-") as scratch:
        for letter in "ZYXWVUTSRQPONMLKJIHGFED":
            drive = f"{letter}:"
            mapped = Path(drive + "/")
            if mapped.exists():
                continue
            proc = subprocess.run([str(subst), drive, scratch], capture_output=True)
            if proc.returncode == 0:
                break
        else:
            raise RuntimeError("No free drive letter for detached verification")
        try:
            if not mapped.samefile(scratch) or any(mapped.iterdir()):
                raise RuntimeError("Detached drive is not our empty scratch directory")
            yield mapped
        finally:
            if not mapped.samefile(scratch):
                raise RuntimeError("Detached drive mapping changed unexpectedly")
            subprocess.run([str(subst), drive, "/D"], check=True)


def verify_independent(archive, evidence=EVIDENCE, *, mapped_scratch=False):
    """Run only extracted files, with a new home, a clean CWD and OS-only PATH."""
    system = Path(os.environ["SystemRoot"])
    with acceptance_root(mapped_scratch) as root:
        child_cwd = root / "workspace"
        child_cwd.mkdir()
        profile = root / "empty-profile"
        for d in ["Local", "Roaming", "Temp"]:
            (profile / d).mkdir(parents=True)
        with ZipFile(archive) as zf:
            zf.extractall(root)
        exe = root / NAME / f"{NAME}.exe"
        env = {
            "SystemRoot": str(system), "WINDIR": str(system), "PATH": f"{system / 'System32'};{system}",
            "USERPROFILE": str(profile), "HOME": str(profile), "LOCALAPPDATA": str(profile / "Local"),
            "APPDATA": str(profile / "Roaming"), "TMP": str(profile / "Temp"), "TEMP": str(profile / "Temp"),
            "COMSPEC": str(system / "System32/cmd.exe"), "QT_QPA_PLATFORM": "offscreen", "QT_SCALE_FACTOR": "1",
            "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        }
        def run(*flags):
            start = time.perf_counter()
            proc = subprocess.run([str(exe), *flags], cwd=child_cwd, env=env, capture_output=True, timeout=180)
            if proc.returncode:
                crash = child_cwd / "desktop-crash.log"
                reason = crash.read_text(encoding="utf-8").splitlines()[-1] if crash.is_file() else "no diagnostic"
                raise RuntimeError(f"{flags} returned {proc.returncode}: {reason}")
            return dict(command=f"{NAME}.exe {' '.join(flags)}", exit_code=proc.returncode,
                        seconds=round(time.perf_counter() - start, 3), stdout=decode_stdout(proc.stdout).strip())
        version = run("--version")
        if version["stdout"] != f"Looma Studio {VERSION}":
            raise RuntimeError("Wrong or missing version output")
        desktop_preview = child_cwd / "desktop_ux_v31_preview.png"
        board38 = child_cwd / "desktop_settings_and_demos.png"
        check = run("--self-check", "--desktop-preview", desktop_preview.name, "--settings-preview", board38.name)
        result = json.loads((child_cwd / "studio-self-check.json").read_text(encoding="utf-8"))
        if (result["version"] != VERSION or not result["frozen"] or result["status"] != "passed"
                or result["qt_platform"] != "offscreen" or not result["network_guard"]
                or result["window_title"] != f"Looma Studio v{VERSION} — 织幕全景工作室"):
            raise RuntimeError("Incomplete standalone self-check")
        if (result["workspaces"] != ["pair", "multi", "batch", "video"] or result["quad_views"] != 4
                or not result["smart_auto_pro_pair_control"] or not result["smart_auto_pro_toggle_verified"]):
            raise RuntimeError("Not all detached desktop workspaces and Smart Auto-Pro passed")
        from PIL import Image
        with Image.open(board38) as board:
            if board.size != (1280, 1600) or len(result.get("builtin_demos", {})) != 5:
                raise RuntimeError("Missing detached five-demo or settings evidence")
            board.verify()
        with Image.open(desktop_preview) as board:
            if (board.format != "PNG" or board.size != (1280, 1600)
                    or not result["welcome_demo"]["one_click"] or not result["welcome_demo"]["auto_pro"]):
                raise RuntimeError("Incomplete detached welcome/demo acceptance")
            board.verify()
        cli = run("--cli", "--help")
        flags = ("--auto-lens-undistort", "--extreme-matching", "--video", "--spherical-360",
                 "--mosaic-2d", "--export-viewer-html", "--export-tiny-planet", "--auto-pro", "local_sdxl_v2")
        if not all(flag in cli["stdout"] for flag in flags):
            raise RuntimeError("Standalone CLI is missing release flags")
        del cli["stdout"]
        cli["verified_help_flags"] = flags
        web = verify_web(exe, child_cwd, env)
        png = child_cwd / "studio-self-check.png"
        if not png.is_file() or not png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("Missing PNG export")
        rendered = verify_mosaic_and_grade(run, child_cwd, png)
        audit = run("audit", "grade/finished.png", "--output-dir", "audit")
        folder = child_cwd / "audit"
        scores = json.loads((folder / "quality_audit.json").read_text("utf-8"))["scores"]
        if len(scores) != 6 or not all(0 <= v <= 100 for v in scores.values()):
            raise RuntimeError("Standalone audit did not measure six valid axes")
        card = folder / "quality_audit_card.png"
        certificate = folder / "quality_certificate.html"
        if (not card.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
                or "data:image/" not in certificate.read_text("utf-8")):
            raise RuntimeError("Standalone audit card/certificate incomplete")
        audit.update(scores=scores, card_sha256=sha256(card), certificate_sha256=sha256(certificate))
        evidence.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(board38, evidence / board38.name)
        check["settings_preview"] = {"name": board38.name, "sha256": sha256(board38),
                                     "frame_size": [1280, 800], "frames": ["five_demos", "cloud_settings"]}
        shutil.copyfile(desktop_preview, evidence / desktop_preview.name)
        check["desktop_preview"] = {"name": desktop_preview.name, "sha256": sha256(desktop_preview),
                                    "frame_size": [1280, 800], "frames": ["welcome", "stitched_result"]}
        shutil.copyfile(png, evidence / png.name)
        check.update(result=result, png_sha256=sha256(png), png_bytes=png.stat().st_size)
        return dict(extracted_in_new_temp_dir=True, outside_source_tree=not mapped_scratch,
                    launch_namespace="private SUBST root (worktree-backed)" if mapped_scratch else "external temp",
                    outside_checkout_in_launch_namespace=not root.is_relative_to(ROOT),
                    separate_volume=not mapped_scratch and root.drive.casefold() != ROOT.drive.casefold(), venv_activated=False,
                    path="System32;Windows", isolated_user_profile=True, pythonpath_inherited=False,
                    version=version, self_check=check,
                    cli=cli, web=web, audit=audit, **rendered, exe_sha256=sha256(exe), exe_bytes=exe.stat().st_size)


def main(evidence=EVIDENCE, *, mapped_scratch=False):
    if __package__:
        from .audit_v23_release import audit_portable_zip
    else:
        from audit_v23_release import audit_portable_zip
    freeze()
    provenance = check_provenance()
    archive = DELIVERY / ZIP_NAME
    # Work on a candidate; do not leave a failed audit masquerading as the release.
    with tempfile.TemporaryDirectory(dir=WORK, prefix="candidate-") as temp:
        candidate = Path(temp) / ZIP_NAME
        print("Packing explicit freezer collection and verifying provenance…", flush=True)
        listing = pack(candidate)
        audit = audit_zip(candidate, app_sources=provenance["application_sources"])
        print("Exercising the desktop, CLI and loopback service from the extracted ZIP…", flush=True)
        acceptance = verify_independent(candidate, evidence, mapped_scratch=mapped_scratch)
        print("Scanning the decompressed release, including native and frozen dependencies…", flush=True)
        privacy = audit_portable_zip(candidate)
        if privacy["violation_count"]:
            raise ValueError(f"Portable privacy audit failed: {privacy['violations']}")
        digest = sha256(candidate)
        candidate.replace(archive)
    (DELIVERY / "members.txt").write_text("".join(listing), encoding="utf-8", newline="\n")
    (DELIVERY / "SHA256SUMS.txt").write_text(f"{digest}  {archive.name}\n", encoding="ascii", newline="\n")
    shutil.copyfile(DELIVERY / "SHA256SUMS.txt", evidence / "SHA256SUMS.txt")
    report = dict(status="passed", version=VERSION, verified_utc=datetime.now(timezone.utc).isoformat(),
                  zip=archive.relative_to(ROOT).as_posix(), zip_bytes=archive.stat().st_size, sha256=digest,
                  audit={**audit, **provenance}, independent=acceptance, privacy=privacy)
    if evidence.resolve() == EVIDENCE:
        # Same two detached Qt frames on GitHub; quantize colors, not resolution
        # (resizing makes small form labels unnecessarily hard to read).
        from PIL import Image
        showcase = ROOT / "docs/assets/showcase-desktop-studio.png"
        with Image.open(evidence / "desktop_settings_and_demos.png") as frames:
            frames.convert("RGB").quantize(colors=250, dither=Image.Dither.NONE).save(showcase, optimize=True)
        if showcase.stat().st_size >= 650_000:
            raise ValueError("Desktop showcase exceeds its README image budget")
        report["desktop_showcase"] = {"file": showcase.relative_to(ROOT).as_posix(),
                                      "bytes": showcase.stat().st_size, "sha256": sha256(showcase)}
        report["companion_evidence"] = EVIDENCE_INDEX
    (evidence / "release_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Verified {archive.name}: {archive.stat().st_size:,} bytes; SHA-256 {digest}")


def freeze():
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64") or sys.maxsize < 2**32:
        raise RuntimeError("A native 64-bit x86 Windows Python is required")
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Run this builder using the release virtualenv's Python")
    if importlib.util.find_spec("PyInstaller") is None:
        raise RuntimeError("Install PyInstaller 6.x in the release virtualenv before building")
    WORK.mkdir(parents=True, exist_ok=True)
    # Limit LOAD_LIBRARY search paths (do not import unrelated PATH DLLs).
    keys = ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "USERPROFILE",
            "LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
            "PROGRAMDATA", "HOMEDRIVE", "HOMEPATH", "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "PATHEXT")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    system = Path(os.environ["SystemRoot"])
    env["PATH"] = os.pathsep.join(map(str, [PYTHON.parent, Path(sys.base_prefix),
                                           system / "System32", system]))
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env["PYINSTALLER_CONFIG_DIR"] = str(WORK / "cache")
    scratch = WORK / "tmp"
    scratch.mkdir(exist_ok=True)
    env["TMP"] = env["TEMP"] = str(scratch)
    version_file = WORK / "version.txt"
    version_tuple = (*map(int, VERSION.split(".")), 0)
    version_file.write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={version_tuple},prodvers={version_tuple},"
        "mask=63,flags=0,OS=262148,fileType=1,subtype=0,date=(0,0)),"
        "kids=[StringFileInfo([StringTable('040904b0',[StringStruct('ProductName','Looma Studio'),"
        f"StringStruct('FileDescription','织幕全景图像拼接软件 V3.0'),StringStruct('FileVersion','{VERSION}'),"
        f"StringStruct('ProductVersion','{VERSION}'),StringStruct('OriginalFilename','{NAME}.exe')])]),"
        "VarFileInfo([VarStruct('Translation',[1033,1200])])])", encoding="utf-8")
    args = [str(PYTHON), "-m", "PyInstaller", "--clean", "--noconfirm", "--onedir", "--windowed", "--noupx",
            "--name", NAME, "--paths", str(ROOT), "--contents-directory", "_internal",
            "--hidden-import", "looma.__main__",
            "--version-file", str(version_file), "--workpath", str(WORK / "build"),
            "--specpath", str(WORK), "--distpath", str(DELIVERY)]
    for notice, target in runtime_notices():
        args += ["--add-data", f"{notice};{target}"]
    resources = public_resources()
    require_flagship_resources(resources)
    for rel in resources:
        args += ["--add-data", f"{ROOT / rel};{Path(rel).parent.as_posix()}"]
    for module in ENGINE_MODULES:
        args += ["--hidden-import", f"xiyuan_mvp.{module}"]
    for module in EXCLUDED:
        args += ["--exclude-module", module]
    subprocess.run(args + [str(ROOT / "scripts/desktop_entry.py")], cwd=ROOT, check=True, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=EVIDENCE,
                        help="Destination for smoke-test evidence, checksum and release_verification.json")
    parser.add_argument("--mapped-scratch", action="store_true",
                        help="Use a detached drive namespace with worktree-local backing storage")
    args = parser.parse_args()
    main(args.evidence_dir, mapped_scratch=args.mapped_scratch)
