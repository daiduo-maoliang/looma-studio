"""Retrieve a specific private Kaggle version using the authenticated CLI environment.

Signed storage URLs remain in process only. Download only the declared output
roles, atomic per file, with per-file resume and remote SHA-256 verification.
No authentication material is written to the repository or sent to storage.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import requests
from kaggle import api
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

KERNEL = "hunuunnn/xiyuan-order5b-sdxl-20261128"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/order5b-sdxl-eval-20261128"
CASE = r"(?:brick_wall_00[35]|dark_wooden_planks|fine_grained_wood|ges-ges-18-railstation-1-3afa9293|ges-apap-01-garden-b6f9916a|rew-rew-wall-de776f7d)"
METHOD = r"(?:feather|poisson|optimal_seam|old_sd15|sd15_cfg_fixed|sdxl_inpaint_25|sdxl_inpaint_lcm8|gpt26)"
ALLOWED = re.compile(r"(?:(?:run-status|weights|result-sha256)\.json|results/(?:summary\.json|run\.json|master_sdxl_comparison\.csv)|"
                     rf"results/images/{CASE}/{METHOD}\.(?:png|json)|results/evaluation-only/{CASE}/(?:reference|score_mask)\.png)")
MAX_BYTES = 16 << 20


def check(flag, text):
    if not flag:
        raise ValueError(text)


def diagnostic(log):
    # Persist only known stage/progress patterns. Unknown exceptions: class only.
    # Errors can include a URL, signed query string, echoed headers or shell line.
    if isinstance(log, str):
        try:
            parsed = json.loads(log)
        except ValueError:
            items = log.splitlines()
        else:
            items = parsed if isinstance(parsed, list) else [parsed]
    else:
        items = [log]
    lines = []
    for item in items:
        raw = item.get("data", "") if isinstance(item, dict) else str(item)
        for line in raw.splitlines():
            line = re.sub(r"\x1b\[[0-9;]*m", "", line.strip())
            line = re.sub(r"^\d+[.]\d+s\s+\d+\s+", "", line)
            if re.fullmatch(r"staging|installing|weights|gpu_evaluation|complete", line):
                lines.append(line)
            elif re.fullmatch(r"Prefetch [a-zA-Z0-9-]+/[a-zA-Z0-9.-]+ [0-9a-f]{40}|Public weight download: \w+ attempt \d+", line):
                lines.append(line)
            elif re.fullmatch(rf"Loading {METHOD}|Generated {METHOD}/{CASE}: [0-9.]+s, [0-9.]+ MiB, protected=\d+|Scored saved outputs: {CASE}|COMPLETE [0-9a-f]{{64}}", line):
                lines.append(line)
            else:
                for fragment in ("CUDA out of memory", "Unexpected CUDA", "Archived edit grid does not reproduce",
                                 "模型内容检查未通过", "Safety check failed", "No space left on device", "Read timed out",
                                 "No such file or directory", "OutOfMemoryError", "cannot import name",
                                 "does not appear to have a file named", "Public weight download failed"):
                    if fragment in line:
                        lines.append(fragment)
                m = re.match(r"(?:[a-zA-Z_][\w.]*\.)?([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)):", line)
                if m:
                    lines.append(m[1])
    return lines


def retry(fn, label, attempts=7):
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if i == attempts - 1:
                raise RuntimeError(f"{label}: {type(exc).__name__}") from None
            time.sleep(min(2+i*2, 12))


def state(ver):
    resp = retry(lambda: api.kernels_status(f"{KERNEL}/{ver}"), "GetKernelSessionStatus")
    return str(resp.status).split(".")[-1].upper()


def stream(ver):
    label = f"{KERNEL}/{ver}"
    seen = set()
    dest = OUT / f"live-v{ver}.log"
    for _ in range(8):
        try:
            for evt in api.kernels_logs_stream(label):
                for line in diagnostic(evt):
                    if line not in seen:
                        seen.add(line)
                        print(line, flush=True)
                        with dest.open("a", encoding="utf8") as f:
                            f.write(line+"\n")
            return
        except Exception as exc:
            print("Stream reconnect:", type(exc).__name__, flush=True)
            time.sleep(5)
    raise RuntimeError("Log stream unavailable")


def listing(ver):
    files = {}
    parsed_logs = []
    page = ""
    seen_pages = set()
    while True:
        def request():
            with api.build_kaggle_client() as svc:
                q = ApiListKernelSessionOutputRequest()
                q.user_name, q.kernel_slug = KERNEL.split("/")
                q.version_label = api._kernel_version_label(str(ver))
                q.page_size = 200
                if page:
                    q.page_token = page
                return svc.kernels.kernels_api_client.list_kernel_session_output(q)
        r = retry(request, "ListKernelSessionOutput")
        for item in r.files or []:
            if not ALLOWED.fullmatch(item.file_name):
                continue
            check(item.file_name not in files and urlsplit(item.url).scheme == "https", "Invalid output listing")
            files[item.file_name] = item.url
        if r.log:
            parsed_logs.extend(diagnostic(r.log))
        page = r.next_page_token
        if not page:
            break
        check(page not in seen_pages, "Pagination loop")
        seen_pages.add(page)
    return files, parsed_logs


def hashfile(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_file(name, url, folder, expected):
    dest = folder / name
    if expected and dest.is_file() and hashfile(dest) == expected:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix+".part")
    attempts = 0

    def ranged():
        # Some storage/proxy paths stall on a full object even when unexpired
        # signed range GETs succeed. Reassemble the very same remote object.
        block = 131072
        def get(a, b):
            with requests.get(url, timeout=(10, 20), stream=True,
                              headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"}) as r:
                check(r.status_code == 206, "Storage did not honor byte ranges")
                cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                check(cr is not None, "Missing byte range")
                lo, hi, total = map(int, cr.groups())
                check(0 < total <= MAX_BYTES and (lo, hi) == (a, min(b, total-1)), "Incorrect byte range")
                body = r.raw.read(hi-lo+2)
                check(len(body) == hi-lo+1, "Incomplete range")
                return total, body
        total, first = get(0, block-1)
        def chunk(a):
            size, data = get(a, min(a+block, total)-1)
            check(size == total, "Remote object changed")
            return data
        with ThreadPoolExecutor(max_workers=4) as workers:
            rest = workers.map(chunk, range(block, total, block))
            with tmp.open("wb") as f:
                f.write(first)
                for data in rest:
                    f.write(data)

    def download():
        # A failed attempt never overwrites a valid destination file.
        nonlocal attempts
        attempts += 1
        if expected and dest.is_file() and hashfile(dest) == expected:
            return
        if expected and attempts >= 3 and attempts % 2 == 1:
            ranged()
        else:
            single()
        if expected:
            check(hashfile(tmp) == expected, "Payload checksum mismatch")
        if name.endswith(".json"):
            check(isinstance(json.loads(tmp.read_text("utf8")), dict), "Invalid JSON payload")
        if name.endswith(".png"):
            with tmp.open("rb") as f:
                check(f.read(8) == b"\x89PNG\r\n\x1a\n", "Invalid PNG payload")
        tmp.replace(dest)

    def single():
        with requests.get(url, timeout=(12, 60), stream=True, headers={"Accept-Encoding": "identity"}) as resp:
            resp.raise_for_status()
            announced = int(resp.headers.get("Content-Length", 0))
            check(announced <= MAX_BYTES, "Unexpected artifact size")
            size = 0
            with tmp.open("wb") as f:
                for data in resp.iter_content(256*1024):
                    size += len(data)
                    check(size <= MAX_BYTES, "Too much artifact data")
                    f.write(data)
            check(size and (not announced or size == announced), "Partial download")
    retry(download, name, attempts=9)


def fetch(ver, status):
    done = status == "COMPLETE"
    folder = OUT / ("kaggle-out" if done else f"v{ver}-audit/kaggle-out")
    folder.mkdir(parents=True, exist_ok=True)
    version_file = folder / "pinned-version.txt"
    if version_file.exists():
        check(version_file.read_text().strip() == str(ver), "Refusing to mix remote kernel versions")
    version_file.write_text(str(ver), encoding="ascii")
    files, logs = listing(ver)
    (folder / "kernel-sanitized.log").write_text("\n".join(logs)+"\n", encoding="utf8")
    for line in logs[-9:]:
        print("kernel:", line, flush=True)
    index = {}
    if done:
        check("result-sha256.json" in files, "Remote COMPLETE without integrity manifest")
        read_file("result-sha256.json", files.pop("result-sha256.json"), folder, None)
        index = json.loads((folder / "result-sha256.json").read_text())
        check(set(index) == {n for n in files if n.startswith("results/")} and
              all(re.fullmatch(r"[0-9a-f]{64}", v) for v in index.values()), "Integrity manifest coverage failed")
    keys = sorted(files, key=lambda n: (n.endswith(".png"), n))
    print("Accepted output files:", len(files), flush=True)
    def one(n):
        read_file(n, files[n], folder, index.get(n))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(one, keys), 1):
            if i % 15 == 0 or i == len(keys):
                print("Verified files:", i, "/", len(keys), flush=True)
    if done:
        summary = json.loads((folder/"results/summary.json").read_text())
        submission = json.loads((OUT/"submission.json").read_text(encoding="utf8"))
        check(summary["manifest_sha256"] == submission["manifest_sha256"] and
              summary["script_sha256"] == submission["source_sha256"]["scripts/order5b_gpu_eval.py"],
              "Run does not match submitted fixture and source digests")
        check("T4" in summary["device"] and summary["models_receive_reference"] is False and
              summary["lpips_model"]["alexnet_sha256"].startswith("7be5be79"), "Missing T4/LPIPS evidence")
        check(summary["status"] == "complete" and summary["generated"] == 21 and summary["group1_rows"] == 32
              and summary["rows"] == 47 and summary["max_new_protected_changes"] == 0, "Incomplete run")
        check(hashfile(folder/"results/master_sdxl_comparison.csv") == summary["csv_sha256"], "Incorrect CSV")
    print("Retrieved", status, "version", ver, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stream", "fetch", "wait-fetch"))
    parser.add_argument("--version", required=True, type=int)
    args = parser.parse_args()
    check(args.version > 0, "Positive version required")
    if args.mode == "stream":
        return stream(args.version)
    for _ in range(240):
        status = state(args.version)
        print("Pinned version", args.version, status, flush=True)
        if status in {"COMPLETE", "ERROR", "FAILED", "CANCELED", "CANCELLED"}:
            return fetch(args.version, status)
        if args.mode != "wait-fetch":
            raise RuntimeError("Kernel is not terminal; download deferred")
        time.sleep(30)
    raise RuntimeError("Timed out waiting for pinned version")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Fetch error:", type(exc).__name__, str(exc) if type(exc) in (ValueError, RuntimeError) else "", file=sys.stderr)
        sys.exit(1)
