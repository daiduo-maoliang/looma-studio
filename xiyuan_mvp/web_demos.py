"""Capture fixtures made from packaged CC0 photos. Never used as output shortcuts.

Courtyard and Kloofendal: Greg Zaal / Poly Haven (see data/order23/SOURCES.md).
Brick Wall 005: Poly Haven (see data/neural-validation/sources.json).
No poses, original panoramas or tile offsets are passed to the stitching solvers.
"""
from pathlib import Path

import cv2
import numpy as np

from ._video_keyframes import MemoryClip


def _photo(name: str) -> np.ndarray:
    # Names come only from the fixed fixtures below, never from an HTTP field.
    raw = Path(__file__).with_name("web_demo").joinpath(name + ".jpg").read_bytes()
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def _pinhole(photo, yaw_deg, pitch_deg=0., width=464, height=400, fov=94.):
    yy, xx = np.indices((height, width), dtype=np.float32)
    focal = .5*width/np.tan(np.deg2rad(fov*.5))
    x, y = (xx-(width-1)/2)/focal, (yy-(height-1)/2)/focal
    pitch = np.deg2rad(pitch_deg)
    dy = np.cos(pitch)*y - np.sin(pitch)
    dz = np.sin(pitch)*y + np.cos(pitch)
    lon = np.deg2rad(yaw_deg) + np.arctan2(x, dz)
    lat = np.arctan2(dy, np.hypot(x, dz))
    ph, pw = photo.shape[:2]
    return cv2.remap(photo, ((.5+lon/(2*np.pi))*pw-.5).astype('f'),
                     np.clip((.5+lat/np.pi)*ph-.5, 0, ph-1).astype('f'),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def demo_views(spherical: bool):
    photo = _photo("courtyard")
    if not spherical:
        chart = photo[285:640, 80:1180]
        return [chart[:, x:x+500].copy() for x in (205, 600, 0, 401)]
    # A full azimuth ring plus supplementary downward and upward looks. Order the
    # first/last as neighbouring level cameras so endpoint drift is measurable.
    angles = [(0, 0), (45, 0), (90, 0), (90, -58), (135, 0), (180, 0),
              (180, 56), (225, 0), (270, 0), (270, -58), (0, 56), (315, 0)]
    return [_pinhole(photo, yaw-90, pitch) for yaw, pitch in angles]


def demo_sweep():
    photo = _photo("kloofendal")
    frames = []
    for index, offset in enumerate(np.linspace(0, 755, 64)):
        # A translated field of view with a small hand-held vertical bob and
        # several focus slips. The selector has to rediscover these from pixels.
        x, y = 240+round(offset), 248+round(2*np.sin(index/7.))
        frame = photo[y:y+262, x:x+412].copy()
        if index in (10, 11, 28, 29, 30, 52, 53):
            frame = cv2.GaussianBlur(frame, (15, 15), 3)
        frames.append(frame)
    return MemoryClip(frames, 24.)


def demo_mosaic():
    photo = _photo("masonry")
    return [photo[y:y+365, x:x+502].copy() for x, y in ((330, 259), (0, 35), (0, 259), (330, 35))]
