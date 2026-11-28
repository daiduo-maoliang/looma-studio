"""Package the frozen Order 1–3 evidence as a standalone file:// showcase.

Usage: .venv/Scripts/python scripts/build_final_showcase.py
Copies the original 300-DPI charts; all comparison images are unscaled, equally
cropped, lossless RGB PNGs. Does not run a model or make network calls.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
O1 = ROOT / "outputs/order1-seam-cut-20261127"
O2 = ROOT / "outputs/order2-gpt26-seam-20261127"
O3 = ROOT / "outputs/order3-full-eval-20261128"
OUT = ROOT / "deliverables/final-showcase"
MID = ROOT / "outputs/midterm-survey"
GHOST = [
    ("rail", "rew-apap-railtracks-76259972", "铁轨吊车", "看吊车钢架和远处楼体的细线：是否还留有第二道轮廓？"),
    ("wanda", "ges-ges-22-wandaindoor-1-e6cdae8f", "万达室内人物", "看人物与商场背景的交界：轮廓是否重叠，背景纹理是否连续？"),
    ("posts", "rew-fcase-guardbar-e6936384", "弯道隔离桩", "沿隔离桩和路面边线移动分割线，比较弯道里多重轮廓的变化。"),
    ("tiles", "ges-ges-18-railstation-1-3afa9293", "站台盲道砖", "顺着盲道纹理观察拼接带，比较沟槽和砖边的方向。"),
    ("cup", "lpc-cup-e95e0f77", "庭院杯子", "看杯沿与杯柄的外轮廓，判断边缘是否被叠成两层。"),
]
TEXTURES = [
    ("brick03", "brick_wall_003", "红砖灰缝", "沿浅色灰缝横穿编辑带，比较连续性，以及是否仍保有原来的走向。"),
    ("brick05", "brick_wall_005", "深砖砂浆", "看浅色砂浆与粗糙砖面的交界，区分线条接通和纹理真实这两件事。"),
    ("planks", "dark_wooden_planks", "深色木板", "追踪深色板缝在接缝两端的高度，留意中间是否出现弯折。"),
    ("grain", "fine_grained_wood", "细密木纹", "从保护区域沿细木纤维向内观察，对照中间区域的密度与清晰度。"),
]
STREETS = [
    ("platform", "ges-ges-18-railstation-1-3afa9293", "站台金属台沿"),
    ("garden", "ges-apap-01-garden-b6f9916a", "花园黄线"),
    ("stone", "rew-rew-wall-de776f7d", "石墙砖缝"),
    ("cmu", "openpano-example-data-cmu0-ca577bf1", "CMU 树影楼顶"),
]
CHARTS = [
    ("chart_lpips_ssim", "质量指标", "LPIPS 与 SSIM", "硬断缝与局部光照 / 形变分别取组内均值。LPIPS 越低越好，SSIM 越高越好。"),
    ("chart_ablation", "消融对照", "配对消融实验", "每个散点对应一个样本，菱形为平均差。观察条件分支、步数与门控改变时的样本间差异。"),
    ("chart_speed_quality", "速度与质量", "耗时与感知质量", "横轴为对数秒数。传统 CPU、本地 T4 热态与云端请求的计时边界不同。"),
    ("chart_vram_scaling", "显存扩展", "4K 分块显存", "固定 512 px 原生分块，重叠 128 px。画布从 512 扩至 4096 × 2304，增加的是分块数与总耗时。"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build():
    assets = OUT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    sources = {}
    data = {"groups": [[], [], []], "charts": []}

    def copies(stem, images, rect):
        paths = {}
        sizes = set()
        x, y, r, b = rect
        for method, src in images.items():
            dst = assets / f"{stem}-{method}.png"
            with Image.open(src) as im:
                sizes.add(im.size)
                if not (0 <= x < r <= im.width and 0 <= y < b <= im.height):
                    raise ValueError(f"ROI outside {src.name}: {rect}")
                im.crop(rect).convert("RGB").save(dst, compress_level=7)
            key = dst.relative_to(OUT).as_posix()
            sources[key] = {"file": src.relative_to(ROOT).as_posix(),
                            "sha256": sha(src), "xyxy": rect}
            paths[method] = key
        if len(sizes) != 1:
            raise ValueError(f"Comparison frames differ for {stem}")
        return paths

    order1 = read(O1 / "summary.json")
    rows = {row["case_id"]: row for row in order1["rows"]}
    a = order1["aggregate"]
    data["aggregate"] = {k: a[k] for k in ["cases", "ghost_clear", "ghost_optimal"]}
    for stem, cid, title, note in GHOST:
        row = rows[cid]
        x, y, w, h = (row[k] for k in ["roi_x", "roi_y", "roi_w", "roi_h"])
        paths = copies(stem, {
            "feather": MID / cid / "06_traditional.png",
            "clear": MID / cid / "06_initial.png",
            "seam": O1 / "cases" / cid / "08_optimal_multiband.png",
        }, (x, y, x+w, y+h))
        data["groups"][0].append(dict(id=cid, title=title, note=note, size=[w, h],
            paths=paths, metrics={k: row[v] for k,v in [
                ("feather", "ghost_feather"), ("clear", "ghost_clear"), ("seam", "ghost_optimal")]}))

    order3 = {(r["case_id"], r["method"]): r for r in csv_rows(O3 / "master_metrics.csv")
              if r["group"] == "1"}
    for stem, cid, title, note in TEXTURES:
        rows3 = {k: order3[cid, m] for k,m in [("poisson","poisson"),("sd","sd15_canny_ctx_lcm8"),("cloud","gpt26")]}
        # A native 4:3 window includes context on both sides of the score strip.
        l, t, r, b = json.loads(rows3["poisson"]["eval_xyxy"])
        cx, cy = (l + r) // 2, (t + b) // 2
        rect = (cx - 192, cy - 144, cx + 192, cy + 144)
        paths = copies(stem, {k: O3 / v["image_path"] for k,v in rows3.items()}, rect)
        data["groups"][1].append(dict(id=cid, title=title, note=note, size=[384, 288], paths=paths,
            metrics={k: {m: float(v[m]) for m in ["lpips","ssim","mae"]} for k,v in rows3.items()},
            pixels=int(rows3["poisson"]["score_pixels"])))

    real = read(O2 / "real_inputs.json")
    review = read(O2 / "visual_qc.json")["cases"]
    backfill = {c["verification"]["case_id"]: c["verification"]
                for c in read(O3 / "order2_backfill.json")["cases"]}
    for stem, cid, title in STREETS:
        case = O2 / "cases" / cid
        frozen = read(case / "result.json")
        final = case / "gpt26_repaired.png"
        if sha(final) != frozen["repair_sha256"] or frozen["case_id"] != cid:
            raise ValueError(f"Unverified cloud output: {cid}")
        q = review[cid]
        if q["review_status"] == "no_return":
            assert backfill[cid]["protected_changed_pixels"] == 0
            note = "此例为后续补跑的实拍成图。沿树冠与楼顶暗部轮廓，对比纹理延续和色调变化。"
        else:
            assert q["repair_sha256"] == sha(final)
            note = q["observation"]
        rect = real[cid]["zoom_xyxy"]
        paths = copies(stem, {"seam": ROOT / real[cid]["base"], "refine": final}, rect)
        m = frozen["metrics"]
        data["groups"][2].append(dict(id=cid, title=title, note=note, size=[rect[2]-rect[0],rect[3]-rect[1]],
            paths=paths, edits=m["editable_changed_pixels"], locked=m["protected_changed_pixels"]))

    for name, label, title, note in CHARTS:
        src, dst = O3 / "charts" / (name + ".png"), assets / (name + ".png")
        shutil.copyfile(src, dst)
        with Image.open(dst) as im:
            assert all(abs(d - 300) < .01 for d in im.info["dpi"])
        key = dst.relative_to(OUT).as_posix()
        sources[key] = {"file": src.relative_to(ROOT).as_posix(), "sha256": sha(src)}
        data["charts"].append(dict(path=key, title=title, label=label, note=note))
    scaling = csv_rows(O3 / "vram_scaling.csv")
    if len({r["peak_vram_mb"] for r in scaling}) != 1:
        raise ValueError("Peak allocation is no longer constant; review exhibit copy.")
    last = next(r for r in scaling if (r["width"], r["height"]) == ("4096", "2304"))
    data["stress"] = {k: float(last[k]) for k in ("tiles","elapsed_s","peak_vram_mb")}
    target = OUT / "interactive_showcase.html"
    template = Path(__file__).with_name("final_showcase.html.in").read_text("utf8")
    target.write_text(template.replace("__EXHIBIT_DATA__", json.dumps(data, ensure_ascii=False,
                        separators=(",", ":")).replace("<", r"\u003c")), "utf8")
    (OUT / "provenance.json").write_text(json.dumps({
        "note": "原始资产路径相对于项目根目录；SHA-256 对应裁切前源文件。页面独立离线，不需访问来源目录。",
        "measurements": [(p.relative_to(ROOT).as_posix()) for p in [
            O1 / "summary.json", O2 / "visual_qc.json", O3 / "order2_backfill.json",
            O3 / "master_metrics.csv", O3 / "vram_scaling.csv"]],
        "assets": sources}, indent=2, ensure_ascii=False), "utf8")
    print(f"{len(sources)} verified assets → {target}")


if __name__ == "__main__":
    build()

