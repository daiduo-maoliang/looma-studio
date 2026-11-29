"""Optional recapture of manual illustrations: actual four-tab UI, no retouching.

Invoke with PYTHONPATH set to the repository root. Source PNGs are transient;
each JPEG is a rectangular crop of the named capture. Only the audit detail
is a crop of a native-resolution application output (not a screenshot).
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "scripts/order34_assets"
RAW = ROOT / ".work/order34/manual/web-current"


def illustrations():
    from xiyuan_mvp.web_workflows import run_workflow

    ASSETS.mkdir(exist_ok=True)
    crops = [
        ("tab1_pair_brush", "web_pair", (52, 85, 1534, 992)),
        ("tab1_pair_brush", "web_save", (1152, 117, 1534, 171)),
        ("tab1_pair_brush", "web_finish", (1161, 666, 1534, 889)),
        ("tab2_multi_360", "web_sphere", (56, 363, 1153, 780)),
        ("tab2_multi_360", "web_sphere_modes", (1177, 208, 1543, 354)),
        ("tab1_pair_brush", "web_geometry", (1162, 205, 1529, 374)),
        ("tab3_video_pano", "web_video", (54, 84, 1545, 934)),
        ("tab3_video_pano", "sweep_detail", (100, 377, 1110, 593)),
        ("tab4_mosaic_audit", "web_grid", (55, 85, 749, 739)),
        ("tab4_mosaic_audit", "web_tabs", (250, 1, 760, 70)),
    ]
    for stem, name, box in crops:
        with Image.open(RAW / (stem + ".png")) as im:
            if im.size != (1600, 1000):
                raise ValueError(f"Unexpected capture size: {im.size}")
            im.crop(box).convert("RGB").save(ASSETS / (name + ".jpg"), quality=95, subsampling=0)
    # Render the same example using the actual web path. Exclude the title
    # banner, keep the diagnostic pixels, radar and individual readings.
    mosaic = run_workflow("/api/mosaic-2d", {"use_demo": True})
    card = run_workflow("/api/audit", {"session_id": "local"}, source=mosaic.image)
    with Image.open(io.BytesIO(base64.b64decode(card.response["card_b64"]))) as im:
        im.crop((29, 170, 1410, 790)).convert("RGB").save(
            ASSETS / "audit_detail.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    from scripts.smoke_order30_web_v3 import run

    run(RAW)
    illustrations()
