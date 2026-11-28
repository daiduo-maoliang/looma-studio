"""Package the frozen measurement evidence as a standalone file:// showcase.

Usage: .venv/Scripts/python scripts/build_final_showcase.py
Copies the original 300-DPI charts; all comparison images are unscaled, equally
cropped, lossless RGB PNGs. Does not run a model or make network calls.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

if __package__:
    from .showcase_flagship import render as render_flagship
else:  # direct invocation documented in README
    from showcase_flagship import render as render_flagship

ROOT = Path(__file__).resolve().parents[1]
O1 = ROOT / "outputs/order1-seam-cut-20261127"
O2 = ROOT / "outputs/order2-gpt26-seam-20261127"
O3 = ROOT / "outputs/order3-full-eval-20261128"
O5A = ROOT / "outputs/order5a-apap-20261128"
O5B = ROOT / "outputs/order5b-sdxl-eval-20261128"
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


def build(require_order5b=False):
    assets = OUT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    sources = {}
    data = {"groups": [[], [], []], "charts": []}
    measurements = [O1 / "summary.json", O2 / "visual_qc.json", O3 / "order2_backfill.json",
                    O3 / "master_metrics.csv", O3 / "vram_scaling.csv", O5A / "summary.json"]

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

    def pack_frames(stem, item, methods, columns):
        """One lossless PNG per comparison set; switch frames without fetching on each click."""
        w, h = item["size"]
        rows = (len(methods)+columns-1)//columns
        sheet = Image.new("RGB", (columns*w, rows*h))
        path = assets/(stem+"-atlas.png")
        rel = path.relative_to(OUT).as_posix()
        frames, display = {}, item.setdefault("frames", {})
        originals = []
        for i, method in enumerate(methods):
            old = item["paths"][method]
            original = OUT/old
            x, y = i%columns, i//columns
            with Image.open(original) as im:
                if im.size != (w,h):
                    raise ValueError("Mismatched comparison frame: "+old)
                sheet.paste(im.convert("RGB"), (x*w,y*h))
            frames[method] = dict(**sources.pop(old), atlas_xyxy=(x*w,y*h,(x+1)*w,(y+1)*h))
            display[method] = [x,y,columns,rows]
            item["paths"][method] = rel
            originals.append(original)
        sheet.save(path, compress_level=7)
        sources[rel] = {"frames":frames, "sha256":sha(path)}
        # Only remove intermediate crops produced by copies() in this build.
        for original in originals:
            if original.resolve().parent != assets.resolve():
                raise ValueError("Unexpected crop path")
            original.unlink()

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
    # Order 5A froze side-by-side 672x420 views of identical native-A windows.
    # Extract the exact image panels, excluding captions and secondary views.
    apap = read(O5A / "summary.json")
    data["apap"] = []
    for stem, cid, title in [
        ("intersection", "rew-anap-intersection-88514d1e", "路口红砖楼 · 屋脊"),
        ("railplatform", STREETS[0][1], "站台 · 金属台沿"),
    ]:
        row = next(c for c in apap["rows"] if c["case_id"] == cid)
        detail = next(c for c in apap["details"] if c["case_id"] == cid)
        src = O5A/"figures"/(cid+".png")
        if sha(src) != detail["visual_artifact_sha256"]["figures/"+src.name]:
            raise ValueError("APAP source hash mismatch: " + cid)
        paths = {}
        for i, key in [(1, "globalH"), (2, "apap")]:
            rect = (672*i, 130, 672*(i+1), 550)
            paths.update(copies(stem, {key:src}, rect))
        data["apap"].append(dict(id=cid, title=title, note=detail["visual_qc"], size=[672,420],
                                 paths=paths, metrics=row))

    summary5 = O5B/"summary.json"
    if require_order5b or summary5.exists():
        summary = read(summary5)
        csv5 = O5B / "master_sdxl_comparison.csv"
        if summary["status"] != "complete" or sha(csv5) != summary["csv_sha256"] or summary["generated"] != 21:
            raise ValueError("Incomplete SDXL experiment")
        measurements.extend([summary5, csv5])
        review5 = O5B / "visual_review.json"
        notes = {}
        if review5.exists():
            frozen = read(review5)
            if frozen["csv_sha256"] == summary["csv_sha256"]:
                notes = frozen["cases"]
                measurements.append(review5)
        results = O5B/"kaggle-out/results"
        records = {(r["case_id"], r["method"]):r for r in csv_rows(csv5)}
        for section, groups in [(1, TEXTURES), (2, STREETS[:3])]:
            for item, (stem, cid, *_) in zip(data["groups"][section], groups):
                if cid in notes:
                    item.update(note=notes[cid], reviewed5b=True)
                names = {"xl":"sdxl_inpaint_25", "lcm":"sdxl_inpaint_lcm8"}
                if section == 1:
                    names.update(old="old_sd15", seam="optimal_seam", cfg="sd15_cfg_fixed")
                    rect = sources[item["paths"]["poisson"]]["xyxy"]
                else:
                    # Frozen real fixtures are the materialized 512-square, not a panorama.
                    x, y = read(O2/"cases"/cid/"result.json")["metrics"]["window"]["xyxy"][:2]
                    l,t,r,b = real[cid]["zoom_xyxy"]
                    rect = (l-x,t-y,r-x,b-y)
                    # Prove local-to-global registration against both frozen comparison views.
                    for key, method in [("seam","optimal_seam"),("refine","gpt26")]:
                        with Image.open(results/records[cid,method]["image_path"]) as image, Image.open(OUT/item["paths"][key]) as frozen:
                            if image.crop(rect).convert("RGB").tobytes() != frozen.convert("RGB").tobytes():
                                raise ValueError("Misregistered real evidence: "+cid)
                    item["locks"] = {"seam": 0, "refine": item["locked"]}
                for key, method in names.items():
                    row = records[cid, method]
                    src = results/row["image_path"]
                    if sha(src) != row["png_sha256"]:
                        raise ValueError("SDXL asset hash mismatch "+cid)
                    item["paths"].update(copies(stem+"-5b", {key:src}, rect))
                    if section == 1:
                        item["metrics"][key] = {k:float(row[k]) for k in ("lpips","ssim","mae")}
                    else:
                        item["locks"][key] = int(row["protected_changed_pixels"])
                if section == 1:
                    for key, method in [("cloud","gpt26"), ("poisson","poisson")]:
                        item["metrics"][key] = {k:float(records[cid,method][k]) for k in ("lpips","ssim","mae")}
        chart = O5B/"charts/chart_local_upgrade_lpips.png"
        key = "assets/"+chart.name
        shutil.copyfile(chart, OUT/key)
        sources[key] = {"file":chart.relative_to(ROOT).as_posix(), "sha256":sha(chart)}
        data["charts"].append(dict(path=key, title="八种方法 · 感知距离与显存", label="本地扩散升级",
            note="同一块 T4 重评硬断缝四例。分配显存不是整卡占用；未测的 CPU 或云端显存不计为零。", order5b=True))
        data["upgrade"] = summary["group1_means"]
    for item, (stem,*_) in zip(data["groups"][1], TEXTURES):
        methods = list(item["paths"]) if "upgrade" in data else ["poisson", "sd"]
        pack_frames(stem, item, methods, 4 if "upgrade" in data else 2)
    if "upgrade" in data:
        for item, (stem,*_) in zip(data["groups"][2], STREETS[:3]):
            pack_frames(stem+"-5b", item, ["xl","lcm"], 2)
    scaling = csv_rows(O3 / "vram_scaling.csv")
    if len({r["peak_vram_mb"] for r in scaling}) != 1:
        raise ValueError("Peak allocation is no longer constant; review exhibit copy.")
    last = next(r for r in scaling if (r["width"], r["height"]) == ("4096", "2304"))
    data["stress"] = {k: float(last[k]) for k in ("tiles","elapsed_s","peak_vram_mb")}
    target = OUT / "interactive_showcase.html"
    template = Path(__file__).with_name("final_showcase.html.in").read_text("utf8")
    render_flagship(template, json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c"))
    (OUT / "provenance.json").write_text(json.dumps({
        "note": "原始资产路径相对于项目根目录；SHA-256 对应裁切前源文件。页面独立离线，不需访问来源目录。",
        "measurements": [p.relative_to(ROOT).as_posix() for p in measurements],
        "assets": sources}, indent=2, ensure_ascii=False), "utf8")
    print(f"{len(sources)} verified assets → {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-order5b", action="store_true")
    build(**vars(parser.parse_args()))

