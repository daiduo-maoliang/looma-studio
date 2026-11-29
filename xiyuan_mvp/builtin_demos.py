"""The five playable pairs. Only observations (never poses or a target) reach a solver.

All photography is from the three shipped CC0 plates. The exposure, moving
silhouette and lens are controlled capture conditions, not claims of field data.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .image_io import write_image
from .web_demos import _photo


@dataclass(frozen=True)
class Demo:
    id: str
    title: str
    tag: str
    description: str


DEMOS = (
    Demo("courtyard", "经典庭院双图", "推荐入门", "拼起两侧的建筑，拖动分界线看细节。"),
    Demo("brick", "错位砖墙硬缝", "展示光流", "看局部光流把错开的砖缝重新对齐。"),
    Demo("hdr", "极端光比明暗差", "展示 HDR", "一张偏暖、一张偏暗，让天空的颜色接起来。"),
    Demo("pedestrian", "移动路人重影", "展示去鬼影", "两次快门，两个位置；让接缝绕开行人。"),
    Demo("wide", "广角畸变风景", "展示去畸变", "两幅山景都向外鼓，让自动镜头校正找回宽幅视野。"),
)


def _walker(image, x, foot):
    """Original anonymous graphic; two exposures move one subject across the overlap."""
    def points(coords):
        return np.array(coords, np.int32) + [x, foot]

    def fill(coords, color):
        cv2.fillPoly(image, [points(coords).astype(np.int32)], color, cv2.LINE_AA)

    # Ground shadow, trailing leg, leading leg, shoes, ochre coat and profile.
    cv2.ellipse(image, (x-14, foot), (30, 4), 5, 0, 360, (66, 66, 73), -1, cv2.LINE_AA)
    fill([(-7,-49),(4,-49),(0,-26),(-16,-5),(-22,-7),(-10,-31)], (52,54,62))
    fill([(-3,-50),(9,-48),(15,-27),(17,-4),(11,-3),(8,-24)], (72,75,82))
    fill([(-23,-9),(-16,-6),(-17,-1),(-26,-2)], (35,33,33))
    fill([(10,-6),(18,-6),(23,-2),(22,0),(10,-1)], (35,33,33))
    fill([(-7,-85),(2,-87),(13,-74),(9,-62),(13,-47),(2,-43),(-14,-47),(-11,-67)], (40,127,190))
    fill([(-3,-83),(3,-82),(6,-70),(17,-63),(14,-58),(0,-66)], (44,104,153))
    cv2.ellipse(image, (x,foot-92), (7,10), -10, 0, 360, (132,169,192), -1, cv2.LINE_AA)
    cv2.ellipse(image, (x-2,foot-96), (7,6), -10, 0, 360, (51,56,66), -1, cv2.LINE_AA)


def _wide_pair():
    # Two yawed pinhole cameras with a Brown barrel lens. Unproject each
    # *distorted* sensor cell before sampling the spherical landscape, so the
    # capture station has no black corners or mirrored borders to fit against.
    photo = _photo("kloofendal")
    h, w = 440, 672
    y, x = np.indices((h, w), dtype=np.float64)
    x -= (w-1)/2
    y -= (h-1)/2
    r2 = (x*x+y*y)/(.75*np.hypot(w-1,h-1))**2
    factor = np.ones_like(r2)
    for _ in range(8):
        factor -= (factor - .28*r2*factor**3 - 1)/(1 - .84*r2*factor**2)
    u, v = x*factor/500, y*factor/500
    pitch = np.deg2rad(-6)
    dy = np.cos(pitch)*v - np.sin(pitch)
    dz = np.sin(pitch)*v + np.cos(pitch)
    lat = np.arctan2(dy, np.hypot(u, dz))
    return tuple(cv2.remap(photo,
                           ((.5 + (np.deg2rad(yaw)+np.arctan2(u, dz))/(2*np.pi))*photo.shape[1]-.5).astype("f"),
                           ((.5 + lat/np.pi)*photo.shape[0]-.5).astype("f"),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for yaw in (-105, -82))


def load_demo_pair(demo_id="courtyard") -> tuple[np.ndarray, np.ndarray]:
    if demo_id == "wide":
        return _wide_pair()
    if demo_id == "brick":
        photo = _photo("masonry")
        y, x = np.indices((410, 510), dtype=np.float32)
        # Local vertical parallax: rigid homography cannot align the entire wall.
        offset = 11*np.exp(-((x-170)/108)**2 - ((y-210)/106)**2)
        return photo[100:510, 35:545].copy(), cv2.remap(photo, x+275, y+100+offset,
                                                       cv2.INTER_LINEAR)
    if demo_id == "hdr":
        photo = _photo("kloofendal")
        left, right = (photo[190:590, x:x+580] for x in (220, 470))
        def expose(frame, gains):
            return np.clip(frame * np.array(gains), 0, 255).astype("uint8")
        return expose(left, (.90, 1.04, 1.13)), expose(right, (.74, .50, .35))
    if demo_id not in ("courtyard", "pedestrian"):
        raise ValueError("示例不存在，请从示例库重新选择。")
    photo = _photo("courtyard")
    if demo_id == "courtyard":
        return tuple(photo[96:672, x:x+688].copy() for x in (78, 510))
    left, right = (photo[260:678, x:x+598].copy() for x in (615, 885))
    _walker(left, 401, 328)
    _walker(right, 201, 328)
    return left, right


def write_demo_pair(folder: Path, demo_id="courtyard") -> tuple[Path, Path]:
    frames = load_demo_pair(demo_id)
    title = next(d.title for d in DEMOS if d.id == demo_id)
    paths = tuple(Path(folder) / f"{title} · {side}.png" for side in ("左图", "右图"))
    for path, image in zip(paths, frames):
        write_image(path, image)
    return paths
