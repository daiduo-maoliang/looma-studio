"""Read-only photographic sources and independent pinhole simulator for Order 16.

Only the longitude collar is crossfaded to make an environment for novel
views. No feature tracks, poses, gain values or source pixels are supplied
to the estimator. These worlds are *not* native spherical photographs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from xiyuan_mvp.image_io import read_image

ROOT = Path(__file__).resolve().parents[1]
RINGS = {"garden8": ("garden", 8, 1608), "building12": ("building", 12, 1612)}
CAPTURES = {
    "santamaria": ("NISwGSP-02_SantaMaria-all", [f"{i:02d}.jpg" for i in range(1, 9)]),
    "building": ("GES-04_Building-4", [f"{i}.jpg" for i in range(6)]),
}


def source(root: Path, relative: Path) -> tuple[np.ndarray, dict]:
    """Load by logical source ID; never serialize private absolute paths or EXIF."""
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing benchmark input: {relative.as_posix()}; see --source-root")
    image = read_image(path)
    return image, {"path": relative.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "width": image.shape[1], "height": image.shape[0]}


def longitude_texture(photo: np.ndarray) -> np.ndarray:
    """Convert a native cropped panorama to a longitude-periodic texture without mirroring."""
    k = max(2, photo.shape[1] // 16)
    alpha = np.linspace(0., 1., k, dtype='f')[None, :, None]
    alpha *= alpha * (3 - 2 * alpha)  # smoothstep
    strip = np.rint((1-alpha)*photo[:, -k:] + alpha*photo[:, :k]).astype(np.uint8)
    return np.concatenate((strip, photo[:, k:-k]), axis=1)


def virtual_ring(photo: np.ndarray, count: int, seed: int, *, frame_wh=(960, 900),
                 hfov: float = 86., noise_dn: float = 1.4) -> tuple[list[np.ndarray], dict]:
    """Render a static longitude/latitude radiance field with independently perturbed pinholes.

    Pixel centers are integer camera coordinates. Texture latitude uses square
    angular texels, clamping beyond the photographed strip (not reflected at
    the poles). The synthetic chart collar is near the middle of the sweep,
    not the evaluated first/last closure meridian.
    """
    rng = np.random.default_rng(seed)
    tex = longitude_texture(photo)
    h, w = tex.shape[:2]
    fw, fh = frame_wh
    focal = .5*fw/np.tan(np.deg2rad(hfov)/2)
    y, x = np.indices((fh, fw), dtype='f')
    rays = np.stack(((x-(fw-1)*.5)/focal, (y-(fh-1)*.5)/focal, np.ones_like(x)), axis=-1).astype('f')
    rolls = rng.uniform(-4, 4, count)
    pitches = rng.uniform(-3.5, 3.5, count)
    yaws = np.arange(count)*360/count + rng.uniform(-1.5, 1.5, count)
    r = Rotation.from_euler('YXZ', np.c_[yaws, pitches, rolls], degrees=True).as_matrix()
    gains = rng.uniform(.87, 1.13, count)
    images = []
    for rot, gain in zip(r, gains):
        d = rays @ rot.T.astype('f')
        u = (np.arctan2(d[..., 0], d[..., 2])/(2*np.pi)+.5)*w-.5
        v = (h-1)*.5 + np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2]))*(w/(2*np.pi))
        image = cv2.remap(tex, u, np.clip(v, 0., h-1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        image = gain*image.astype('f') + rng.normal(0., noise_dn, image.shape).astype('f')
        images.append(np.uint8(np.clip(np.rint(image), 0, 255)))
    return images, {"seed": seed, "frame_wh": list(frame_wh), "hfov_deg": hfov,
                    "focal_px": focal, "noise_sigma_dn": noise_dn, "chart_wh": [w, h],
                    "exposures": gains.tolist(), "camera_to_world_truth": r.tolist()}


def load_virtual(root: Path, name: str) -> tuple[list[np.ndarray], dict]:
    scene, count, seed = RINGS[name]
    relative = Path("outputs/order7-multi-pano-20261128/scenes")/scene/"final.png"
    photo, record = source(root, relative)
    frames, truth = virtual_ring(photo, count, seed)
    return frames, {"sources": [record], **truth}


def load_real(root: Path, name: str) -> tuple[list[np.ndarray], dict]:
    directory, names = CAPTURES[name]
    base = Path("data/gpt-fusion-library/originals/ges/Dataset") / directory
    items = [source(root, base / file) for file in names]
    return [i[0] for i in items], {"sources": [i[1] for i in items]}
