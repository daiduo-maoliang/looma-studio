"""Extra spatial validation for automatic, not manually requested, rectification."""
import cv2
import numpy as np

from .lens_geometry import forward, frame, undistort_points_radial
from .lens_undistort import _pair_split


def _project(p, h):
    return cv2.perspectiveTransform(p[:, None], h)[:, 0]


def _cells(points, shape, e0, e1, floor):
    uv = points / np.array(shape[1::-1])
    bins = np.minimum(3, (uv * 4).astype(int))
    labels = bins[:, 0] + 4*bins[:, 1]
    results, gained = [], []
    for label in np.unique(labels):
        keep = labels == label
        if keep.sum() < 3:
            continue
        before, after = (float(np.median(e[keep])) for e in (e0, e1))
        good = bool(before - after >= max(.20*before, floor/3))
        results.append(dict(cell=int(label), count=int(keep.sum()), before_median_px=before,
                            after_median_px=after, improved=good))
        if good:
            gained.append(np.median(uv[keep], axis=0))
    span = np.quantile(uv, .95, axis=0) - np.quantile(uv, .05, axis=0)
    # A few sparse corners can't validate calibration of a mostly textureless
    # frame. Gains on many points in one thin facade strip aren't global either.
    gain_span = np.ptp(gained, axis=0) if gained else np.zeros(2)
    ok = (min(span) >= .24 and len(gained) >= max(4, .55*len(results))
          and min(gain_span) >= .20)
    return bool(ok), dict(span_90_fraction=span.tolist(), gain_span_fraction=gain_span.tolist(),
                          sampled_cells=len(results), improved_cells=len(gained), cells=results)


def broad_lens_support(shape_a, shape_b, pa, pb, fit):
    """Does a common lens explain dispersed validation sites in BOTH sensors?

    Replay the calibrator's exact train/validation split so none of its
    coefficient-training sites count as validation. Refit H on training sites
    in each chart. Score on the original sensor, with no residual trimming
    conditioned on the radial candidate. Includes a competing pinhole-depth
    check: a tight native epipolar constraint plus structured off-plane error
    left after correction favors parallax over rectifying both whole frames.
    """
    pa, pb, val, train = _pair_split(pa, pb, shape_a, shape_b)
    floor = max(.8, float(.0009*np.hypot(*shape_a[:2])))
    info = dict(heldout_sites=len(val), tight_error_px=float(floor))
    if len(val) < 12:
        return False, {**info, "reason": "few_spatial_holdouts"}
    ua = undistort_points_radial(pa, shape_a, fit.k1, fit.k2)
    ub = undistort_points_radial(pb, shape_b, fit.k1_b, fit.k2_b)
    h0, h1 = (cv2.findHomography(b[train], a[train], cv2.USAC_MAGSAC, 3*floor)[0]
              for a, b in ((pa, pb), (ua, ub)))
    if any(h is None or not np.isfinite(h).all() for h in (h0, h1)):
        return False, {**info, "reason": "no_validation_chart"}
    c, s = frame(shape_a)
    sensor_prediction = c + s*forward((_project(ub[val], h1)-c)/s, fit.k1, fit.k2)
    e1 = np.linalg.norm(sensor_prediction-pa[val], axis=1)
    e0 = np.linalg.norm(_project(pb[val], h0)-pa[val], axis=1)
    # Gross descriptor mismatches can exist in either model. Select reasonable
    # sites using ONLY uncorrected geometry; never drop a bad corrected estimate.
    valid = e0 <= .055*np.hypot(*shape_a[:2])
    e0, e1, val = e0[valid], e1[valid], val[valid]
    info.update(plausible_heldout_sites=len(val))
    if len(val) < 12 or not np.isfinite(e1).all():
        return False, {**info, "reason": "few_plausible_holdouts"}
    ok_a, cells_a = _cells(pa[val], shape_a, e0, e1, floor)
    ok_b, cells_b = _cells(pb[val], shape_b, e0, e1, floor)
    info.update(sensor_a=cells_a, sensor_b=cells_b, corrected_p80_px=float(np.quantile(e1, .8)))
    if not ok_a or not ok_b:
        return False, {**info, "reason": "localized_validation_gain"}
    if info["corrected_p80_px"] > 1.5*floor:
        return False, {**info, "reason": "unexplained_nonplanar_residual"}

    # Distinct depths can imitate radial displacement along the epipolar
    # direction. Unlike an H, F predicts only a line, so demand *much* tighter
    # line errors and meaningful remaining point error before rejecting.
    f, _ = cv2.findFundamentalMat(pb[train], pa[train], cv2.USAC_MAGSAC, floor, .999, 2500)
    if f is not None and f.shape == (3, 3) and np.isfinite(f).all() and np.linalg.matrix_rank(f) >= 2:
        ah, bh = (np.column_stack((p[val], np.ones(len(val)))) for p in (pa, pb))
        la, lb = bh @ f.T, ah @ f
        den = np.minimum(np.linalg.norm(la[:, :2], axis=1), np.linalg.norm(lb[:, :2], axis=1))
        epi = np.abs((ah*la).sum(axis=1)) / np.maximum(1e-12, den)
        informative = e0 > floor
        conflicted = informative & (e1 > max(.5, .5*floor)) & (e1 > 3*epi) & (epi < .3*floor)
        info["pinhole_depth_conflict_fraction"] = float(np.mean(conflicted))
        info["pinhole_depth_informative_sites"] = int(informative.sum())
        if conflicted.sum() >= max(12, .1*len(val), .38*informative.sum()):
            return False, {**info, "reason": "pinhole_depth_alternative"}
    return True, {**info, "reason": "distributed_camera_evidence"}
