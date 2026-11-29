"""Prespecified Order 29 pairs. Never import this module from the stitcher."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import tarfile
from urllib.request import Request, urlopen

import cv2
import numpy as np

from order20.data import ROOT, _fetch, read
from order20.geometry import Condition, views


SEED = 2901
COURT = "data/order23/urban_courtyard_3k.jpg"
HILL = "data/order23/kloofendal_1536.jpg"
BRICK = "data/neural-validation/sources/brick_wall_005.jpg"
GARDEN = "ges_apap_01_garden_b6f9916a"
STATION = "ges_ges_18_railstation_1_3afa9293"
BUILDING = "ges_ges_04_building_4_071ae930"
MALL = "ges_ges_22_wandaindoor_1_e6cdae8f"
SQUARE = "ges_cave_04_times_square_3d73aa8a"
FIELD = "openpano_0.1_myself"
# Fixed Order 13 field exposures (digests from the upstream release).
FIELD_FILES = {
    "medium01.jpg": "1cdd2581c32cb039c87612d668f02adf31f4e567cf4974e27eb5170445a11a33",
    "medium02.jpg": "c30125c49f3efcef944b0fc81075f5ee5b9aa29c102c3e8e7ef7e09986f6dc4b",
}


@dataclass(frozen=True)
class Spec:
    name: str
    title: str
    source: str
    recipe: str
    expected: tuple[str, ...]


CASES = (
    Spec("courtyard", "庭院 · 干净平移", COURT, "crop", ()),
    Spec("hills", "山坡 · 干净平移", HILL, "crop", ()),
    Spec("station", "站台 · 真实视差", STATION, "native", ("parallax",)),
    Spec("building", "建筑 · 真实视差", BUILDING, "native", ("parallax",)),
    Spec("mall", "商场 · 移动行人", MALL, "native", ("dynamic_ghost_cleaner",)),
    Spec("athlete", "操场 · 两次姿态", FIELD, "native", ("dynamic_ghost_cleaner",)),
    Spec("warm", "砖墙 · 暖调欠曝", BRICK, "warm", ("hdr_color_harmony",)),
    Spec("cool", "街景 · 冷调欠曝", SQUARE, "cool", ("hdr_color_harmony",)),
    Spec("barrel", "花园 · 桶形镜头", GARDEN, "barrel", ("auto_lens_undistort",)),
    Spec("night", "广场 · 极暗噪声", SQUARE, "night", ("extreme_matching", "hdr_color_harmony")),
)


def _release_archive():
    # Range requests avoid restarting an entire 54 MB gzip after interrupted
    # transfers. The two extracted members are individually SHA256 pinned.
    url = "https://api.github.com/repos/ppwwyyxx/OpenPano/releases/assets/1947246"
    size, chunk = 54_350_617, 1_048_576
    def request(target,start,end):
        headers = {"Accept":"application/octet-stream","Range":f"bytes={start}-{end}"}
        for _ in range(4):
            try:
                with urlopen(Request(target,headers=headers),timeout=45) as r:
                    if r.getheader("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError("Missing or wrong release range")
                    b = r.read(end-start+2)
                    if len(b) != end-start+1:
                        raise OSError("Truncated release range")
                    return b,r.url
            except OSError:
                continue
        raise OSError("Cannot fetch the pinned OpenPano release range; retry with --fetch.")
    _,signed = request(url,0,20)
    def part(start):
        return request(signed,start,min(size,start+chunk)-1)[0]
    with ThreadPoolExecutor(max_workers=6) as pool:
        return BytesIO(b"".join(pool.map(part,range(0,size,chunk))))


def _field(fetch):
    parent = ROOT / "data/gpt-fusion-library/originals/openpano/example-data/myself"
    paths = [parent / name for name in FIELD_FILES]
    if not all(p.is_file() and sha256(p.read_bytes()).hexdigest() == FIELD_FILES[p.name] for p in paths):
        if not fetch:
            raise FileNotFoundError("Missing pinned athlete photos; run with --fetch.")
        parent.mkdir(parents=True, exist_ok=True)
        with _release_archive() as f, tarfile.open(fileobj=f, mode="r|gz") as archive:
            for member in archive:
                for path in paths:
                    if (member.name.lstrip("./") == "example-data/myself/"+path.name
                            and member.isfile() and 0 < member.size < 10_000_000):
                        data = archive.extractfile(member).read()
                        if sha256(data).hexdigest() != FIELD_FILES[path.name]:
                            raise ValueError("OpenPano source digest mismatch")
                        path.write_bytes(data)
                if all(p.exists() and sha256(p.read_bytes()).hexdigest() == FIELD_FILES[p.name] for p in paths):
                    break
        if not all(p.is_file() and sha256(p.read_bytes()).hexdigest() == FIELD_FILES[p.name] for p in paths):
            raise ValueError("Release did not include both pinned exposures")
    return paths


def _sources(spec: Spec, fetch: bool):
    if spec.source.startswith("data/"):
        return [ROOT/spec.source], "Checked-in CC0 photographic fixture (see data source manifest)."
    if spec.source == FIELD:
        return _field(fetch), "ppwwyyxx/OpenPano release 0.1; examples have no standalone data license."
    rec = next(r for r in json.loads((ROOT/"data/research-cases.json").read_text("utf8"))["cases"]
               if r["id"] == spec.source)
    files = rec["files"][:2] if spec.recipe == "native" else [rec["files"][-1 if spec.recipe == "night" else 0]]
    return [_fetch(f, fetch) for f in files], f"{rec['repository']}@{rec['revision']} / {rec['license']}"


def materialize(spec: Spec, fetch=False):
    paths, credit = _sources(spec, fetch)
    received = [read(path, 1000 if spec.recipe == "native" else 1500) for path in paths]
    diag = {"credit": credit, "files":[{"path":p.relative_to(ROOT).as_posix(), "encoded_sha256":sha256(p.read_bytes()).hexdigest(),
             "original_wh":size} for p, (_,size) in zip(paths, received)], "recipe":spec.recipe}
    truth = {}  # Never passed into the controller or the default stitcher.
    im = received[0][0]
    if spec.recipe == "native":
        a, b = [x[0] for x in received]
        diag["resize"] = "Native exposure pair; downscale each long edge to at most 1000 px, no crop."
    elif spec.recipe in ("barrel","night"):
        condition = Condition("barrel") if spec.recipe == "barrel" else Condition("night", .08, noise_sd=1.4)
        k = -.28 if spec.recipe == "barrel" else 0.
        a,b,H,clean,_ = views(im,condition,k,SEED)
        diag.update(k1=k, condition=vars(condition), seed=SEED)
        truth.update(H=H, k=k, clean=clean)
    else:
        h,w = im.shape[:2]
        height,width = min(h,480), min(w*2//3,640)
        offset = width//3
        y,x = (h-height)//2,(w-width-offset)//2
        a = im[y:y+height,x:x+width].copy()
        b = im[y:y+height,x+offset:x+offset+width].copy()
        diag["xywh_offset"] = [x,y,width,height,offset]
        truth.update(H=np.array([[1.,0,offset],[0,1.,0],[0,0,1.]]),
                     strip=im[y:y+height,x:x+width+offset].copy(), k=0.)
        if spec.recipe in ("warm","cool"):
            gains = [.54,.74,1.23] if spec.recipe == "warm" else [1.22,.76,.50]
            diag["b_bgr_encoded_gain"] = gains
            b = np.clip(np.rint(b*gains),0,255).astype("uint8")
    a,b = np.ascontiguousarray(a),np.ascontiguousarray(b)
    diag["input_wh"] = [list(im.shape[1::-1]) for im in (a,b)]
    diag["bgr_pixel_sha256"] = [sha256(im.tobytes()).hexdigest() for im in (a,b)]
    return a,b,diag,truth
