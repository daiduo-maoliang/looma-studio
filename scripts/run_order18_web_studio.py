"""Order 18 field trial. Run from the worktree with PYTHONPATH set to its root.

The first run fetches only the six SHA-256-pinned photos from the repository's
research manifest. Use --offline for a cache-only repeat. Native research photos
are never included in published projects; the project/HTTP fixture is CC0.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xiyuan_mvp.interactive_seam import (
    UserBrushConstraints, prepare_brush_cache, stitch_with_user_brushes,
)
from xiyuan_mvp.project_io import (
    MASK_NAMES, XiyuanProject, load_xiyuan_project, png_bytes, save_xiyuan_project,
)
from xiyuan_mvp.web_server import create_server

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".work/order18-cache"
OUT = ROOT / "outputs/order18-interactive-web-studio-20261128"
PROJECT = OUT / "demo_project.xiyuan"
FIGURE = OUT / "interactive_brush_steering_overview.png"
REPORT = OUT / "web_studio_report.json"
# Reviewed fixed strokes in the 768px-input canvas, NOT an optimization loop
# over reported results. Source A/B names denote upload order, not screen x.
SCENES = (
    ("ges_ges_22_wandaindoor_1_e6cdae8f", "Shopping gallery", "keep_left",
     "Remove the walker at the shutter using frame A.", [(391, 435), (390, 459), (394, 485), (400, 518)], 27,
     (235, 344, 552, 553)),
    ("ges_apap_01_garden_b6f9916a", "Garden facade", "keep_right",
     "Select the facade and window columns from frame B.", [(397, 249), (406, 267), (414, 307), (417, 345)], 31,
     (284, 157, 626, 382)),
    ("ges_ges_18_railstation_1_3afa9293", "Railway platform", "avoid_seam",
     "Keep the cut off the blue station nameplate.", [(387, 279), (410, 280), (443, 280)], 19,
     (280, 177, 571, 368)),
)
COLORS = dict(keep_left=(75, 242, 163), keep_right=(97, 178, 255), avoid_seam=(255, 213, 76))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(im):
    return sha(np.ascontiguousarray(im).tobytes())


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def decode(raw):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    check(img is not None, "Invalid input")
    return img


def load_camera(file, offline):
    dest = (CACHE / file["local_source"]).resolve()
    check(dest.is_relative_to(CACHE.resolve()), "Invalid manifest path")
    if not dest.is_file():
        check(not offline, "Missing cached source. Run once without --offline.")
        with urllib.request.urlopen(file["url"], timeout=40) as response:
            raw = response.read(32 << 20)
        check(sha(raw) == file["sha256"], "Downloaded photo does not match pinned SHA-256")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    raw = dest.read_bytes()
    check(sha(raw) == file["sha256"], "Invalid cached source hash")
    image = decode(raw)
    h, w = image.shape[:2]
    k = min(1.0, 768 / max(h, w))
    return cv2.resize(image, (round(w*k), round(h*k)), interpolation=cv2.INTER_AREA), [w, h]


def raster(path, shape):
    mask = np.zeros(shape, np.uint8)
    x, y = np.asarray(path).T
    mask[y, x] = 255
    return mask


def stroke(shape, points, width):
    m = np.zeros(shape, np.uint8)
    return cv2.polylines(m, [np.array(points, np.int32)], False, 255, width, cv2.LINE_8)


def score(kind, brush, result, axis):
    painted = brush != 0
    if kind == "avoid_seam":
        hits = painted & (raster(result.new_path, brush.shape) != 0)
        rows = np.count_nonzero(np.any(painted, axis=axis))
        return 1.0 - np.count_nonzero(np.any(hits, axis=axis)) / rows
    owned = result.owns_left if kind == "keep_left" else ~result.owns_left
    return np.count_nonzero(owned & painted) / np.count_nonzero(painted)


def source_scene(spec, case, offline):
    cid, name, kind, intent, points, width, crop = spec
    sources = [load_camera(f, offline) for f in case["files"]]
    c = prepare_brush_cache(*(x[0] for x in sources))
    auto = stitch_with_user_brushes(c)
    brush = stroke(c.mask_a.shape, points, width)
    common = (c.mask_a & c.mask_b) != 0
    check(np.all(common[brush != 0]), f"Canvas drift in {cid}: stroke fell outside overlap")
    constraints = UserBrushConstraints(**{kind + "_mask": brush})
    timings = []
    for _ in range(5):
        guided = stitch_with_user_brushes(c, constraints)
        timings.append(guided.metrics["recut_ms"])
    shape = brush.shape
    basepath, newpath = [raster(r.new_path, shape) for r in (auto, guided)]
    dist = cv2.distanceTransform(np.uint8(newpath == 0), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    scores = [score(kind, brush, r, 0 if c.transpose else 1) for r in (auto, guided)]
    exact = None if kind == "avoid_seam" else np.mean(np.all(
        guided.stitched_bgr[brush != 0] == (c.canvas_a if kind == "keep_left" else c.canvas_b)[brush != 0],
        axis=1)).item()
    overlap_view = auto.stitched_bgr.copy()
    overlap_view[common] = cv2.addWeighted(c.canvas_a, .5, c.canvas_b, .5, 0)[common]
    nonoverlap = ((c.mask_a | c.mask_b) != 0) & ~common
    wrong_source = np.zeros_like(nonoverlap)
    for valid, canvas in ((c.mask_a, c.canvas_a), (c.mask_b, c.canvas_b)):
        exclusive = nonoverlap & (valid != 0)
        wrong_source[exclusive] = np.any(guided.stitched_bgr[exclusive] != canvas[exclusive], axis=1)
    record = dict(
        id=cid, name=name, kind=kind, intent=intent, source_repository=case["repository"],
        source_revision=case["revision"], license_note=case["license"],
        source_files=[dict(url=f["url"], sha256=f["sha256"], original_wh=src[1], working_wh=src[0].shape[1::-1])
                      for f, src in zip(case["files"], sources)],
        registration=c.registration, registration_metrics=c.metrics,
        brush_points=points, brush_width=width, figure_roi_xyxy=crop,
        painted_px=cv2.countNonZero(brush), default_compliance=scores[0], guided_compliance=scores[1],
        exact_source_agreement_on_keep=exact, metrics=guided.metrics,
        default_path_points_in_stroke=int(np.count_nonzero(basepath & brush)),
        guided_path_points_in_stroke=int(np.count_nonzero(newpath & brush)),
        max_old_to_new_seam_distance_px=float(dist[basepath != 0].max()),
        changed_ownership_px=int(np.count_nonzero(auto.owns_left != guided.owns_left)),
        nonoverlap_valid_px=int(nonoverlap.sum()),
        nonoverlap_different_from_source_px=int(wrong_source.sum()),
        nonoverlap_changed_px=int(np.count_nonzero(np.any(auto.stitched_bgr != guided.stitched_bgr, axis=2) & nonoverlap)),
        recut_ms_samples=timings, recut_ms_median=float(np.median(timings)), recut_ms_max=max(timings),
        before_pixel_sha256=digest(auto.stitched_bgr), after_pixel_sha256=digest(guided.stitched_bgr),
    )
    # Four honest views: input overlay; actual 0/255 brush; updated ownership
    # boundary; final full canvas. No generative images or retouching.
    patch = np.s_[crop[1]:crop[3], crop[0]:crop[2]]
    rgb = lambda bgr: np.ascontiguousarray(bgr[:, :, ::-1])
    old = rgb(overlap_view[patch])
    old[cv2.dilate(basepath[patch], np.ones((2, 2), np.uint8)) != 0] = (255, 75, 100)
    edit = rgb(auto.stitched_bgr[patch])
    mark = brush[patch] != 0
    edit[mark] = (.40 * edit[mark] + .60 * np.array(COLORS[kind])).astype(np.uint8)
    new = rgb(guided.stitched_bgr[patch])
    new[cv2.dilate(newpath[patch], np.ones((2, 2), np.uint8)) != 0] = (255, 75, 100)
    record["met_targets"] = bool(scores[1] >= .98 and scores[0] < scores[1]
                                 and max(timings) < 500 and record["nonoverlap_changed_px"] == 0 and not wrong_source.any()
                                 and record["changed_ownership_px"] and (exact is None or exact == 1.))
    return record, [Image.fromarray(img) for img in (old, edit, new, rgb(guided.stitched_bgr))]


def draw_figure(records, panels):
    W, H = 2000, 1460
    art = Image.new("RGB", (W, H), "#111923")
    d = ImageDraw.Draw(art)
    def label(pos, s, size=24, color="#e5edf3"):
        d.text(pos, s, font=ImageFont.load_default(size=size), fill=color)
    label((48, 28), "XIYUAN   /   IMAGING LAB", 21, "#8be3d1")
    label((48, 61), "Steering the panorama seam", 52)
    label((49, 132), "Three photographic pairs  /  identical registration before and after  /  red = measured ownership boundary", 25, "#adbecb")
    titles = ["01    INPUT OVERLAP + AUTO CUT", "02    REQUESTED BRUSH", "03    GUIDED CUT", "04    FINAL PANORAMA"]
    xlist = [48, 527, 1006, 1485]
    for x, title in zip(xlist, titles):
        label((x, 207), title, 21, "#8be3d1")
    for i, (r, imgs) in enumerate(zip(records, panels)):
        y = 257 + i * 385
        d.line((48, y, W-48, y), fill="#3b4655", width=2)
        label((48, y+14), f'{i+1:02d}   {r["name"]}', 31)
        kind = r["kind"]
        label((530, y+22), r["intent"], 25, COLORS[kind])
        for x, im in zip(xlist, imgs):
            xw, yh = 459, 245
            d.rounded_rectangle((x, y+67, x+xw, y+67+yh), 6, fill="#070c12")
            ratio = min(xw/im.width, yh/im.height)
            thumb = im.resize((max(1, round(im.width*ratio)), max(1, round(im.height*ratio))), Image.Resampling.LANCZOS)
            art.paste(thumb, (x+(xw-thumb.width)//2, y+67+(yh-thumb.height)//2))
        label((48, y+325), f'Baseline: {r["default_compliance"]:.1%} compliant', 24)
        label((527, y+325), f'{kind.upper()}   /   {r["painted_px"]:,} px', 23, COLORS[kind])
        label((1006, y+325), f'Guided: {r["guided_compliance"]:.1%}   /   {r["recut_ms_median"]:.1f} ms', 24)
        label((1485, y+325), f'Non-overlap drift: {r["nonoverlap_changed_px"]} px', 24)
    d.line((48, 1410, W-48, 1410), fill="#3b4655", width=2)
    label((48, 1420), "Photographs: GES-GSP-Stitching research set  |  Insets use identical coordinates across columns 1-3.  |  Time = median of five cached CPU recuts; no HTTP/encoding.", 19, "#b4c1cb")
    art.save(FIGURE)


def brick_pair():
    return [decode((ROOT / f"examples/brick_wall_005_local_11/{f}.png").read_bytes()) for f in "ab"]


def demo_masks(shape, old_path):
    # In this demo, place a stroke directly over the auto-cut at three distinct
    # row positions. This CC0 engineering fixture is not counted as a real pair.
    masks = {}
    for name, fraction in zip(MASK_NAMES, (.35, .65, .5)):
        path = np.array(old_path, dtype=int)
        index = np.abs(path[:, 1] - round(shape[0]*fraction)).argmin()
        x, y = path[index]
        masks[name] = stroke(shape, [(x-8, y-6), (x+8, y+6)], 19)
    return masks


def save_demo():
    a, b = brick_pair()
    c = prepare_brush_cache(a, b)
    constraints = UserBrushConstraints(**{n+"_mask": m for n, m in demo_masks(c.mask_a.shape, c.old_path).items()})
    result = stitch_with_user_brushes(c, constraints)
    save_xiyuan_project(PROJECT, XiyuanProject(a, b, c.registration, constraints,
                                              preview_bgr=result.stitched_bgr, metrics=result.metrics))
    return digest(result.stitched_bgr)


def fresh_render_digest():
    p = load_xiyuan_project(PROJECT)
    c = prepare_brush_cache(p.left_bgr, p.right_bgr, registration=p.registration)
    return digest(stitch_with_user_brushes(c, p.constraints).stitched_bgr)


def roundtrip():
    before = save_demo()
    # New interpreter: cannot reuse any writer-session cache or in-memory image.
    after = subprocess.check_output([sys.executable, __file__, "--verify-demo"], cwd=ROOT, text=True).strip()
    return dict(input=["examples/brick_wall_005_local_11/a.png", "examples/brick_wall_005_local_11/b.png"],
                source_license="CC0-1.0, Poly Haven brick_wall_005, controlled overlapping crops",
                method="SHA256 of contiguous full-resolution uint8 BGR bytes; loaded/re-rendered by a new Python interpreter",
                file=PROJECT.name, archive_bytes=PROJECT.stat().st_size, archive_sha256=sha(PROJECT.read_bytes()),
                before_pixel_sha256=before, reloaded_pixel_sha256=after, exact=before == after)


@contextmanager
def loopback():
    with create_server(port=0) as srv:
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            yield "http://127.0.0.1:%d" % srv.server_port
        finally:
            srv.shutdown()
            thread.join()


def live_http():
    events = []
    def send(route, obj=None, concurrent=False):
        body = None if obj is None else json.dumps(obj).encode("utf8")
        req = urllib.request.Request(base + route, data=body, headers={"Content-Type":"application/json"})
        # Never send local pictures via system proxies.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        t = perf_counter()
        with opener.open(req, timeout=40) as res:
            raw = res.read()
            row = dict(method=req.get_method(), path=route, status=res.status,
                       latency_ms=(perf_counter()-t)*1000, concurrent=concurrent,
                       request_body_bytes=len(body or b""), response_bytes=len(raw))
        return row, (json.loads(raw) if route != "/" else raw)

    def step(*args):
        event, payload = send(*args)
        events.append(event)
        return payload

    def b64(img):
        return base64.b64encode(png_bytes(img)).decode("ascii")

    with loopback() as base:
        html = step("/")
        health = step("/api/health")
        a, b = brick_pair()
        r = step("/api/stitch", dict(left_b64=b64(a), right_b64=b64(b)))
        sid = r["session_id"]
        baseline = decode(base64.b64decode(r["stitched_b64"]))
        base_sha = digest(baseline)
        shape = baseline.shape[:2]
        m = {n: b64(arr) for n, arr in demo_masks(shape, r["old_path"]).items()}
        brush = dict(session_id=sid, masks=m)
        cut = step("/api/seam-brush", brush)
        saved = step("/api/project/save", dict(session_id=sid))
        loaded = step("/api/project/load", saved)
        final_sha = digest(decode(base64.b64decode(cut["stitched_b64"])))
        load_sha = digest(decode(base64.b64decode(loaded["stitched_b64"])))
        # Concurrent same-session replay must not mix photos/masks from another revision.
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(send, url, body, True) for url, body in (
                ("/api/seam-brush", brush), ("/api/seam-brush", dict(session_id=sid, masks={})),
                ("/api/project/save", dict(session_id=sid)), ("/api/health", None))]
            batch = [f.result() for f in futures]
        events.extend(x[0] for x in batch)
        match = final_sha != base_sha and all(
            digest(decode(base64.b64decode(x[1]["stitched_b64"]))) == expected
            for x, expected in zip(batch[:2], (final_sha, base_sha)))
        replay_masks = all(np.array_equal(cv2.imdecode(np.frombuffer(base64.b64decode(loaded["masks"][n]), np.uint8), 0),
                                          cv2.imdecode(np.frombuffer(base64.b64decode(m[n]), np.uint8), 0))
                           for n in MASK_NAMES)
    return dict(transport="actual TCP loopback HTTP on ephemeral port", events=events,
                title_present=b"Xiyuan" in html, health_at_start=health,
                brush_pixel_sha256=final_sha, loaded_pixel_sha256=load_sha, restored_masks_equal=replay_masks,
                same_session_concurrent_brush_and_erase_match_expected=match, default_pixel_sha256=base_sha,
                met_targets=bool(match and replay_masks and final_sha == load_sha and b"Xiyuan" in html))


def main(offline):
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {c["id"]:c for c in json.loads((ROOT/"data/research-cases.json").read_bytes())["cases"]}
    rows, sheets = [], []
    for spec in SCENES:
        row, images = source_scene(spec, cases[spec[0]], offline)
        rows.append(row)
        sheets.append(images)
    draw_figure(rows, sheets)
    archive, http = roundtrip(), live_http()
    data = dict(protocol_version=1, cv2_version=cv2.__version__, cv2_threads=cv2.getNumThreads(),
                numpy_version=np.__version__, python_version=sys.version.split()[0],
                protocol={"A":"Six independent photographs from three fixed-revision research pairs, resized to <=768px long edge before SIFT/homography. Strokes are fixed in each working canvas.",
                          "keep_compliance":"fraction of painted pixels owned by requested source",
                          "avoid_compliance":"fraction of painted scanlines not intersected by the measured ownership boundary",
                          "nonoverlap":"valid exclusive support only; count pixels with any BGR channel changed",
                          "latency":"A: five full cached recuts; excludes registration, transport, PNG and UI. C: wall time including loopback HTTP and transfer (excludes client serialize/parse)."},
                experiment_a=rows, experiment_b=archive, experiment_c=http, figure=FIGURE.name)
    data["passed"] = all(row["met_targets"] for row in rows) and archive["exact"] and http["met_targets"]
    REPORT.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
    print(REPORT.relative_to(ROOT), "PASS" if data["passed"] else "CHECK GATES")
    return 0 if data["passed"] else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline", action="store_true", help="require the hash-verified cached research photos")
    cli.add_argument("--verify-demo", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.verify_demo:
        print(fresh_render_digest())
    else:
        raise SystemExit(main(args.offline))
