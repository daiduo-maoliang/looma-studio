"""Order 8 masked cloud edits. Inference is restricted to three native inputs.

Execute with --cases <ids/group letters>; re-run to resume. There are at most
one initial attempt + four transient retries per input signature ACROSS runs.
Raw successful replies are committed before postprocessing, so replay is free.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xiyuan_mvp.cloud_seam_repair import MODEL, PROMPT, project_edit, repair_seam, square_window

OUT = ROOT / "outputs/order8-mega-benchmark-20261128"
FX = OUT / "fixtures"
FX3 = ROOT / "outputs/order3-full-eval-20261128/fixtures"
OLD = ROOT / "outputs/order2-gpt26-seam-20261127"
A = ("brick_wall_003", "brick_wall_005", "dark_wooden_planks", "fine_grained_wood")
B = ("brick_wall_003_local_light", "brick_wall_005_local_light", "dark_wooden_planks_local_11", "fine_grained_wood_local_light")
C = ("grass_hard", "gravel_hard", "coffee_hard", "brick03_lit_hard")
R = ("rew-anap-intersection-88514d1e", "ges-ges-18-railstation-1-3afa9293", "rew-apap-railtracks-76259972",
     "ges-apap-01-garden-b6f9916a", "rew-rew-wall-de776f7d", "openpano-example-data-cmu0-ca577bf1",
     "rew-fcase-guardbar-e6936384", "ges-ges-22-wandaindoor-1-e6cdae8f")
GROUPS = {"A": A, "B": B, "C": C, "R": R}
ARCHIVED = A + (R[1], R[3], R[4], R[5])
MAX_ATTEMPTS = 5
KEYS = ("base", "hard", "soft")


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save(p, row):
    atomic(p, (json.dumps(row, indent=2, allow_nan=False) + "\n").encode())


def png(arr):
    ok, data = cv2.imencode(".png", arr)
    need(ok, "PNG encoding failed")
    return data.tobytes()


def decode(raw, gray=False):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    need(im is not None and im.dtype == np.uint8, "invalid PNG")
    return im


def safe_failure(e):
    # Never serialize exception text, raw request, response headers, or credentials.
    s = str(e)
    m = re.search(r"HTTP\s+(\d{3})\b", s)
    status = int(m[1]) if m else None
    net = next((n for n in ("SSLError", "ChunkedEncodingError", "ReadTimeout", "ConnectTimeout", "ConnectionError", "Timeout") if n in s), None)
    return dict(kind=type(e).__name__, http_status=status, network=net,
                preflight="preflight" in s,
                retryable=bool(net or status in (408, 425, 429) or status and 500 <= status < 600))


@contextmanager
def lock(p):
    # Advisory lock automatically released if the process dies.
    with p.open("a+b") as fh:
        if sys.platform == "win32":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def inputs(cid):
    # During early submission only Order 3 inputs whose bytes are pinned can be used.
    use3 = cid in A+B or cid in (R[1], R[3], R[4])
    inp = FX / "inputs" / cid
    if use3 and not all((inp / (k+".png")).exists() for k in KEYS):
        inp = FX3 / "inputs" / cid
    data = {k:(inp / (k+".png")).read_bytes() for k in KEYS}
    hashes = {k:digest(v) for k,v in data.items()}
    frozen8 = FX / "cases" / (cid + ".json")
    if frozen8.exists() or not use3:
        row8 = load(frozen8)
        need(row8["id"] == cid and
             all(row8["sha256"][f"inputs/{cid}/{k}.png"] == hashes[k] for k in KEYS),
             "Order 8 frozen input digest mismatch")
    if use3:
        rec = next(c for c in load(FX3 / "manifest.json")["cases"] if c["id"] == cid)
        for k in KEYS:
            need(hashes[k] == rec["sha256"][f"inputs/{cid}/{k}.png"], "Order 3 frozen input digest mismatch")
    return [decode(data[k], k != "base") for k in KEYS], hashes


def verify_pixels(out, base, hard, soft):
    need(out.shape == base.shape and hard.shape == soft.shape == base.shape[:2], "canvas shape mismatch")
    protect = (hard == 0) | (soft == 0)
    diff = np.any(out != base, axis=2)
    need(not diff[protect].any(), "non-zero protected change")
    need(diff.any(), "empty repair")
    return int(diff.sum())


def archive(cid, arrays):
    base, hard, soft = arrays
    d = OLD / "cases" / cid
    row = load(d / "result.json")
    receipt = load(d / "api_receipt.json")
    need(receipt == load(OLD / "attempts" / f"{receipt['attempt']:02d}.json") and receipt["status"] == "returned", "historical journal mismatch")
    need(row["reference_sent"] is False and row["model_input_roles"] == ["square_base_crop","binary_alpha_mask"] and
         row["request_sha256"] == receipt["request_sha256"] and row["case_id"] == cid and row["model"] == MODEL, "invalid historical receipt")
    need(digest((d / "api_return_1024.png").read_bytes()) == receipt["return_sha256"], "historical raw digest mismatch")
    sys.path.insert(0, str(OLD))
    import run_order2 as original
    inp = original.inputs(cid)
    for k, sha in row["input_sha256"].items():
        need(digest(inp[k].read_bytes()) == sha, "historical input digest mismatch")
    fullbase = decode(inp["base"].read_bytes())
    fullhard = decode(inp["hard"].read_bytes(), True)
    win = square_window(fullhard)
    need(win.describe() == row["metrics"]["window"], "historical native window mismatch")
    bcut, hcut = win.cut(fullbase, reflect=True), win.cut(fullhard)
    if cid in A:
        need(np.array_equal(fullbase, base) and np.array_equal(fullhard, hard) and
             np.array_equal(decode(inp["soft"].read_bytes(), True), soft), "native historical texture mismatch")
    else:
        ramp = np.rint(255*np.clip(cv2.distanceTransform((hcut>0).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)/8,0,1)).astype(np.uint8)
        need(np.array_equal(bcut,base) and np.array_equal(hcut,hard) and np.array_equal(ramp,soft), "historical real crop/weights mismatch")
    grid = cv2.resize(bcut, (1024,1024), interpolation=cv2.INTER_LANCZOS4)
    alpha = 255-cv2.resize(hcut, (1024,1024), interpolation=cv2.INTER_NEAREST_EXACT)
    prompt = PROMPT + (" Scene detail: "+inp["hint"] if inp["hint"] else "")
    need(digest(grid.tobytes()+alpha.tobytes()+prompt.encode()) == row["request_sha256"], "original request grid mismatch")
    raw = (d/"gpt26_repaired.png").read_bytes()
    need(digest(raw) == row["repair_sha256"], "historical repaired PNG mismatch")
    if cid not in A:
        # The protected reflected padding is not part of the original canvas.
        # Reflect the original base ONCE; never mirror changed pixels into pad.
        cropped = base.copy()
        x, y, r, b = win.valid
        win.interior(cropped)[:] = decode(raw)[y:b,x:r]
        raw = png(cropped)
    return raw, dict(source="SHA-verified Order2 reply", source_result_sha256=digest((d/"result.json").read_bytes()),
                     elapsed_s=receipt["api_elapsed_s"], request_sha256=receipt["request_sha256"],
                     response_sha256=receipt["return_sha256"], original_canvas_repair_sha256=row["repair_sha256"])


def fresh(cid, arrays, d):
    rawp = d / "response.zip"
    journal = d / "attempts.json"
    outcome = {}
    def editor(image, alpha, prompt):
        sig = digest(image.tobytes()+alpha.tobytes()+prompt.encode())
        if rawp.exists():
            with zipfile.ZipFile(rawp) as z:
                rec = json.loads(z.read("receipt.json"))
                raw = z.read("reply.png")
            need(rec["request_sha256"] == sig and rec["response_sha256"] == digest(raw) and rec["requested_model"] == MODEL, "cached reply mismatch")
            outcome.update(rec)
            return decode(raw)
        attempts = load(journal) if journal.exists() else []
        need(all(a["request_sha256"] == sig for a in attempts), "attempt journal grid mismatch")
        if attempts and not attempts[-1].get("retryable", True):
            raise RuntimeError("nonretryable recorded failure")
        while len(attempts) < MAX_ATTEMPTS:
            rec = dict(request_sha256=sig, attempt=len(attempts)+1, started_utc=datetime.now(timezone.utc).isoformat(), status="started")
            attempts.append(rec)
            save(journal, attempts)
            start, info = perf_counter(), {}
            try:
                arr = project_edit(image, alpha, prompt, response_info=info)
            except Exception as e:
                rec.update(safe_failure(e), status="failed", elapsed_s=perf_counter()-start)
                save(journal, attempts)
                if rec["retryable"] and len(attempts) < MAX_ATTEMPTS:
                    sleep(min(60, 3*2**(len(attempts)-1)))
                    continue
                raise RuntimeError("provider attempt failed; see sanitized attempts") from None
            elapsed = perf_counter()-start
            need(info.get("response_model_matches") is not False, "provider model mismatch")
            raw = png(arr)
            rec.update(info, response_sha256=digest(raw), status="returned", elapsed_s=elapsed)
            dst = io.BytesIO()
            with zipfile.ZipFile(dst,"w") as z:
                z.writestr("receipt.json", json.dumps(rec, allow_nan=False))
                z.writestr("reply.png", raw)
            atomic(rawp, dst.getvalue())
            save(journal, attempts)
            outcome.update(rec)
            return arr
        raise RuntimeError("persistent attempt budget exhausted")
    base, hard, soft = arrays
    result, met = repair_seam(base, hard, soft, editor=editor, precropped=cid in R)
    return png(result), dict(source="Order8 project_edit", request_sha256=outcome["request_sha256"],
                 response_sha256=outcome["response_sha256"], elapsed_s=outcome["elapsed_s"],
                 http_status=outcome["http_status"], attempt=outcome["attempt"],
                 window=met["window"], diagnostics={k:v for k,v in met.items() if k!="api_elapsed_s"})


def run(cid):
    d = OUT / "cloud" / cid
    d.mkdir(parents=True, exist_ok=True)
    with lock(d / ".processing"):
        arr, hashes = inputs(cid)
        out = d / "gpt26.png"
        receipt = d / "result.json"
        if receipt.exists():
            rec = load(receipt)
            raw = out.read_bytes()
            need(rec["input_sha256"] == hashes and rec["repair_sha256"] == digest(raw), "completed result mismatch")
            verify_pixels(decode(raw), *arr)
        else:
            raw, rec = archive(cid, arr) if cid in ARCHIVED else fresh(cid, arr, d)
            changed = verify_pixels(decode(raw), *arr)
            rec.update(case_id=cid, model=MODEL, reference_sent=False,
                       model_input_roles=["square_base_crop", "binary_alpha_mask"], input_sha256=hashes,
                       repair_sha256=digest(raw), protected_changed_pixels=0, editable_changed_pixels=changed,
                       timing_scope="successful remote request wall seconds; provider's GPU/VRAM unobservable")
            atomic(out, raw)
            save(receipt, rec)
        atomic(FX / "eval" / cid / "gpt26.png", raw)
    return rec["source"]


def verify_all():
    """Offline score-free audit. Never sends a request or writes an image."""
    cases = []
    for cid in sum(GROUPS.values(), ()):
        d = OUT / "cloud" / cid
        arr, hashes = inputs(cid)
        rec = load(d / "result.json")
        raw = (d / "gpt26.png").read_bytes()
        need(rec["case_id"] == cid and rec["model"] == MODEL and rec["reference_sent"] is False and
             rec["input_sha256"] == hashes and rec["repair_sha256"] == digest(raw) ==
             digest((FX / "eval" / cid / "gpt26.png").read_bytes()), "audit result/input mismatch " + cid)
        changed = verify_pixels(decode(raw), *arr)
        need(changed == rec["editable_changed_pixels"] and rec["protected_changed_pixels"] == 0, "audit lock failure")
        if cid in ARCHIVED:
            old_raw, old = archive(cid, arr)
            need(raw == old_raw and old["response_sha256"] == rec["response_sha256"] and
                 old["request_sha256"] == rec["request_sha256"], "historical replay mismatch")
        else:
            with zipfile.ZipFile(d / "response.zip") as z:
                receipt = json.loads(z.read("receipt.json"))
                need(receipt["status"] == "returned" and receipt["http_status"] == 200 and
                     receipt["response_sha256"] == rec["response_sha256"] == digest(z.read("reply.png")),
                     "raw response verification failed")
            base, hard, _ = arr
            if cid not in R:
                w = square_window(hard)
                base, hard = w.cut(base, reflect=True), w.cut(hard)
            grid = cv2.resize(base,(1024,1024),interpolation=cv2.INTER_LANCZOS4)
            alpha = 255-cv2.resize(hard,(1024,1024),interpolation=cv2.INTER_NEAREST_EXACT)
            need(digest(grid.tobytes() + alpha.tobytes() + PROMPT.encode()) ==
                 rec["request_sha256"] == receipt["request_sha256"], "request signature mismatch")
        cases.append({k:rec[k] for k in ("case_id","source","input_sha256","repair_sha256","request_sha256",
                     "response_sha256","elapsed_s","protected_changed_pixels","editable_changed_pixels")})
    report = dict(cases=cases, completed_cases=len(cases), protected_changed_pixels=sum(c["protected_changed_pixels"] for c in cases),
                  model=MODEL, independent_reference_sent=False, draws_reused=len(ARCHIVED))
    save(OUT / "cloud" / "manifest.json", report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cases", nargs="+", choices=list(GROUPS)+list(sum(GROUPS.values(), ())))
    mode.add_argument("--verify", action="store_true", help="offline: check all frozen inputs, raw replies, request signatures and pixel locks")
    p.add_argument("--workers", type=int, default=3, choices=range(1,9))
    args=p.parse_args()
    cv2.setNumThreads(1)
    if args.verify:
        report = verify_all()
        print(f"Verified {report['completed_cases']} cloud edits; {report['protected_changed_pixels']} protected pixel changes.")
        return 0
    ids=list(dict.fromkeys(c for k in args.cases for c in GROUPS.get(k,(k,))))
    failed=False
    with ThreadPoolExecutor(args.workers) as pool:
        jobs={pool.submit(run,c):c for c in ids}
        for job in as_completed(jobs):
            cid=jobs[job]
            try:
                print(cid, job.result(), flush=True)
            except Exception as e:
                # Never echo arbitrary provider messages or tracebacks.
                print(cid, "FAILED", type(e).__name__, flush=True)
                failed=True
    return int(failed)


if __name__=="__main__":
    raise SystemExit(main())
