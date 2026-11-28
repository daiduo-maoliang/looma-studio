"""Bounded low-frequency tint correction on *paired* bright neutral flat surfaces."""
import cv2
import numpy as np


def neutral_flatfield_lab(base_lab, gen_lab, hard):
    """Operate on float OpenCV Lab (L 0..100), returning corrected candidate.

    Smooth the *color residual*, not either photograph. Both observations must
    support a bright achromatic surface locally. Variance and single-pixel
    photometric gates stop a moved line/tree/facade from being painted back in.
    """
    def blur(v, sigma):
        return cv2.GaussianBlur(v, (0, 0), sigma)

    def confidence(lab, min_light, max_chroma):
        L = lab[..., 0]
        mu = blur(L, 2.)
        sigma = np.sqrt(np.maximum(0, blur(L*L, 2.) - mu*mu))
        bright = np.clip((L-min_light)/6., 0., 1.)
        neutral = np.clip((max_chroma-np.hypot(lab[...,1],lab[...,2]))/6., 0., 1.)
        flat = np.clip((4.5-sigma)/3., 0., 1.)
        return bright*neutral*flat

    eligible = confidence(base_lab, 86., 12.) * confidence(gen_lab, 78., 19.)
    if not np.any((eligible>0) & (hard!=0)):
        return gen_lab
    limits = np.array([10.,6.,6.],np.float32)
    residual = np.clip(base_lab - gen_lab, -limits, limits)
    mass = blur(eligible, 8.)
    delta = blur(eligible[...,None]*residual, 8.) / np.maximum(mass[...,None],1.e-6)
    amount = eligible * np.clip((mass-.12)/.36,0.,1.) * (hard!=0)
    return gen_lab + delta*amount[...,None]
