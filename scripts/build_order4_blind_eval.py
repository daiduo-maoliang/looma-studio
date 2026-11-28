"""Rebuild the anonymous, lossless image pairs from the frozen Order 1–3 runs."""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
FIRST = OUTPUTS / "order1-seam-cut-20261127"
SECOND = OUTPUTS / "order2-gpt26-seam-20261127"
THIRD = OUTPUTS / "order3-full-eval-20261128"
DEST = ROOT / "deliverables" / "final-blind-eval"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pairs():
    metrics = {r["case_id"]: r for r in read(FIRST / "summary.json")["rows"]}
    for case in ("rew-apap-railtracks-76259972", "ges-ges-22-wandaindoor-1-e6cdae8f",
                 "rew-fcase-guardbar-e6936384", "ges-ges-18-railstation-1-3afa9293"):
        r = metrics[case]
        x, y, w, h = (r["roi_" + k] for k in ("x", "y", "w", "h"))
        yield ("实拍去重影", case, (x, y, x+w, y+h),
               ("传统羽化", OUTPUTS / "midterm-survey" / case / "06_traditional.png"),
               ("避障切缝＋多频段", FIRST / "cases" / case / "08_optimal_multiband.png"))

    box = tuple(read(SECOND / "visual_qc_textured.json")["inspected_baseline_crop_xyxy"])
    for case, method in (("brick_wall_003", "gpt26"), ("brick_wall_005", "sd15_canny_ctx_lcm8"),
                         ("dark_wooden_planks", "gpt26"), ("fine_grained_wood", "sd15_canny_ctx_lcm8")):
        src = THIRD / "kaggle-out" / "results" / "images" / case
        model = "GPT-Image-2.6" if method == "gpt26" else "SD1.5＋Canny＋LCM8"
        yield ("硬断缝纹理", case, box, ("传统泊松", src / "poisson.png"),
               (model, src / (method + ".png")))

    real = read(SECOND / "real_inputs.json")
    for case in ("ges-ges-18-railstation-1-3afa9293", "ges-apap-01-garden-b6f9916a",
                 "rew-rew-wall-de776f7d", "openpano-example-data-cmu0-ca577bf1"):
        yield ("实拍局部修缝", case, tuple(real[case]["zoom_xyxy"]),
               ("避障切缝＋多频段", ROOT / real[case]["base"]),
               ("切缝＋GPT-Image-2.6", SECOND / "cases" / case / "gpt26_repaired.png"))


def build():
    images = DEST / "images"
    images.mkdir(parents=True, exist_ok=True)
    key, public = {}, []
    for index, (group, case, box, base, new) in enumerate(pairs(), start=1):
        qid = f"q{index:02d}"
        entry = key[qid] = {"group": group, "case": case, "crop_xyxy": box, "images": {}}
        canvas = None
        for role, (method, source) in (("baseline", base), ("candidate", new)):
            with Image.open(source) as im:
                if canvas not in (None, im.size) or not (
                    0 <= box[0] < box[2] <= im.width and 0 <= box[1] < box[3] <= im.height
                ):
                    raise ValueError(f"{qid}: unaligned or invalid crop")
                canvas = im.size
                crop = im.crop(box).convert("RGB")
            crop.info.clear()  # no method, EXIF, or other identifying metadata
            buf = io.BytesIO()
            crop.save(buf, "PNG")
            blob = buf.getvalue()
            name = f"images/{hashlib.sha256(blob).hexdigest()[:16]}.png"
            if name in entry["images"]:
                raise ValueError(f"{qid}: identical comparison images")
            (DEST / name).write_bytes(blob)
            entry["images"][name] = {"method": method, "role": role,
                                     "source": source.relative_to(ROOT).as_posix()}
        # Sorting hashes avoids encoding a method in array order.
        public.append({"id": qid, "images": sorted(entry["images"])})
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    payload = {"edition": digest, "questions": public}
    html = DEST / "index.html"
    text, count = re.subn(r'(<script id="deck" type="application/json">).*?(</script>)',
                          lambda m: m[1] + json.dumps(payload, separators=(",", ":")) + m[2],
                          html.read_text(encoding="utf-8"), flags=re.S)
    if count != 1:
        raise ValueError("missing or duplicate deck")
    html.write_text(text, encoding="utf-8")
    (DEST / "answer_key.json").write_text(json.dumps(
        {"schema": 1, "edition": digest, "questions": key}, ensure_ascii=False, indent=2
    ) + "\n", encoding="utf-8")
    print(f"{len(key)} pairs / {len(public)*2} native PNG crops; edition {digest}")


if __name__ == "__main__":
    build()
