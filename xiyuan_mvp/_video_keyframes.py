"""Two-pass, bounded-raster-memory keyframe selection for handheld sweeps."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .errors import CancelledError, StitchError
from .multi_input import MAX_SOURCE_PIXELS, MAX_SOURCE_SIDE, MAX_TOTAL_PIXELS


@dataclass
class KeyframeSelection:
    frames: list[np.ndarray]   # Original BGR pixels, in decode order.
    indices: list[int]         # Zero-based decoded-frame indices.
    diagnostics: dict


@dataclass
class MemoryClip:
    """A decoded clip for offline producer pipelines. Both passes see identical frames."""
    frames: Sequence[np.ndarray]
    fps: float


@dataclass(frozen=True)
class DecodeBudget:
    frame_pixels: int
    frames: int
    total_pixels: int

    def check(self, width, height, count):
        if (min(width, height) < 16 or max(width, height) > 8192 or
                width*height > self.frame_pixels or count > self.frames or
                width*height*count > self.total_pixels):
            raise StitchError("视频超过帧数或解码像素预算。")


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise CancelledError("已取消视频全景。")


def _open_video(path, budget=None):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG if budget else cv2.CAP_ANY)
    if not cap.isOpened():
        cap.release()
        raise StitchError(f"无法打开视频：{path}")
    return cap


def _downsample(frame, limit):
    h, w = frame.shape[:2]
    if max(w, h) <= limit:
        return frame
    s = limit / max(w, h)
    return cv2.resize(frame, (max(1, round(w*s)), max(1, round(h*s))), interpolation=cv2.INTER_AREA)


def _features(gray):
    # Exclude features right on crop edges: these disappear even on a slow pan.
    h, w = gray.shape
    mask = np.zeros_like(gray)
    dx, dy = max(2, w//30), max(2, h//30)
    mask[dy:-dy, dx:-dx] = 255
    return cv2.goodFeaturesToTrack(gray, 96, 0.012, 5, mask=mask, blockSize=5)


def _translation(ref, cur, points, hann):
    """Image point motion, in tracking pixels, relative to the same anchor."""
    h, w = cur.shape
    if points is not None and len(points) >= 6:
        new, status, _ = cv2.calcOpticalFlowPyrLK(
            ref, cur, points, None, winSize=(19, 19), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, .035))
        if new is not None:
            pts, dest = points.reshape(-1, 2), new.reshape(-1, 2)
            ok = status.ravel().astype(bool) & (dest[:, 0] > 1) & (dest[:, 0] < w-2)
            ok &= (dest[:, 1] > 1) & (dest[:, 1] < h-2)
            delta = dest[ok] - pts[ok]
            if len(delta) >= 6:
                med = np.median(delta, axis=0)
                # Robust against moving objects, lost points and camera roll.
                good = np.linalg.norm(delta - med, axis=1) <= 1.7 + .065*np.linalg.norm(med)
                if good.sum() >= max(6, .48*len(delta), .16*len(pts)):
                    return np.median(delta[good], axis=0)
    # Few stable corners (e.g. defocus, sky) can still have a translation peak.
    shift, score = cv2.phaseCorrelate(np.float32(ref), np.float32(cur), hann)
    if (score >= .17 and abs(shift[0]) <= .4*w and abs(shift[1]) <= .4*h
            and np.isfinite(shift).all()):
        return np.array(shift)
    return None


def _scan(path, progress, cancel, budget=None):
    cap = None if isinstance(path, MemoryClip) else _open_video(path, budget)
    try:
        raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) if cap else len(path.frames)
        expected = int(raw_count) if np.isfinite(raw_count) else 0
        if budget and cap:
            budget.check(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         max(1, expected))
        fps = float(cap.get(cv2.CAP_PROP_FPS) if cap else path.fps)
        fps = fps if np.isfinite(fps) and fps > 0 else 0.
        positions, scores, tracked = [], [], []
        anchor = None
        last_percent = -1
        while True:
            _check_cancel(cancel)
            i = len(scores)
            if cap:
                ok, frame = cap.read()
                if not ok:
                    break
            elif i < len(path.frames):
                frame = path.frames[i]
            else:
                break
            h, w = frame.shape[:2]
            if budget:
                budget.check(w, h, i+1)
            if i == 0:
                width, height = w, h
                if min(w, h) < 16 or max(w, h) > MAX_SOURCE_SIDE or w*h > MAX_SOURCE_PIXELS:
                    raise StitchError(f"不支持的视频帧尺寸：{w}×{h}")
            elif (w, h) != (width, height):
                raise StitchError("视频中途变更帧尺寸，请先统一画幅。")

            thumb = cv2.cvtColor(_downsample(frame, 896), cv2.COLOR_BGR2GRAY)
            # Laplacian variance; scale out a multiplicative exposure change so
            # a bright blurred observation cannot outscore a dark crisp one.
            mean = float(cv2.mean(thumb)[0])
            _, deviation = cv2.meanStdDev(cv2.Laplacian(thumb, cv2.CV_32F))
            sharpness = float((deviation[0, 0]*128/max(24., mean))**2)
            scores.append(sharpness)
            cur = cv2.equalizeHist(_downsample(thumb, 432))
            if anchor is None:
                th, tw = cur.shape
                if min(th, tw) < 8:
                    raise StitchError("画幅过窄，无法估计相邻帧位移。")
                scale = np.array([w/tw, h/th])
                hann = cv2.createHanningWindow((tw, th), cv2.CV_32F)
                pos = np.zeros(2)
                verified = refresh = True
            else:
                motion = _translation(anchor, cur, features, hann)
                verified = motion is not None
                pos = anchor_pos - motion*scale if verified else positions[-1]
                # Never integrate 300 independent subpixel measurements. Reuse
                # a crisp anchor until it has travelled ~6% of the picture.
                moved = verified and np.max(np.abs(motion)/[tw, th]) >= .06
                # A first frame taken mid-whip is a poor reference: distinct
                # sharp corners can match different positions along its smear.
                regained_focus = sharpness > 1.75*scores[anchor_i]
                refresh = verified and (moved or i-anchor_i >= 25 or regained_focus)
                refresh &= sharpness >= .56*np.median(scores[-13:])
                if not verified and i <= 5 and not any(tracked[1:]):
                    refresh = True   # Opening fade / lens cap.
            positions.append(pos)
            tracked.append(verified)
            if refresh:
                anchor, anchor_pos, anchor_i, features = cur, pos, i, _features(cur)
            if progress and (i % 12 == 0):
                p = min(80, int(80*(i+1)/max(1, expected))) if expected > 0 else 0
                if p != last_percent:
                    progress(f"分析视频锐度与相机位移 · 第 {i+1} 帧", p)
                    last_percent = p
        if len(scores) < 2:
            raise StitchError("视频中没有足够的可解码帧。")
        return np.asarray(positions), np.asarray(scores), np.array(tracked), (width, height), fps
    finally:
        if cap:
            cap.release()


def _blur_mask(scores, fps):
    # A temporal upper quantile follows texture changes as the field of view
    # changes. A global threshold would mistake a clean sky for a blurred tree.
    radius = int(np.clip(round((fps or 30)*.40), 4, 24))
    width = min(2*radius+1, len(scores))
    windows = np.lib.stride_tricks.sliding_window_view(scores, width)
    # Chunk the percentile: NumPy sorts a copy of its input.
    level = np.empty(len(windows))
    for j in range(0, len(windows), 2048):
        level[j:j+2048] = np.percentile(windows[j:j+2048], 80, axis=1)
    index = (np.arange(len(scores)) - width//2).clip(0, len(level)-1)
    return scores < .47*level[index]


def _bridge_smears(positions, reliable, fps):
    """Infer short low-confidence gaps from clear neighbouring observations.

    A blurred edge describes a *range* of positions (sometimes tens of pixels),
    not a single well-localised endpoint. Never extrapolate a long whip-pan.
    """
    good = np.flatnonzero(reliable)
    fixed = np.zeros(len(positions), bool)
    if len(good) < 2:
        return positions, fixed
    result = positions.copy()
    max_gap = int(np.clip(round((fps or 30)*.25), 2, 12))
    breaks = np.flatnonzero(np.diff(np.r_[False, ~reliable, False])).reshape(-1, 2)
    for start, stop in breaks:
        if stop-start > max_gap:
            continue
        if start == 0:
            left, right = good[:2]
        elif stop == len(result):
            left, right = good[-2:]
        else:
            left, right = start-1, stop
        # Do not extrapolate from observations separated by a long outage.
        if right-left > max_gap+1:
            continue
        velocity = (positions[right] - positions[left])/(right-left)
        result[start:stop] = positions[left] + (np.arange(start, stop)-left)[:, None]*velocity
        fixed[start:stop] = True
    return result-result[0], fixed


def _choose(positions, scores, usable, size, target, low, high):
    """A bounded path search. Every edge is an actual in-band overlap.

    Using both ends (rather than greedily committing the next frame) avoids
    losing the tail of the sweep when the final greedy step would be too short.
    """
    pool = np.flatnonzero(usable)
    if len(pool) < 2:
        raise StitchError("视频中可追踪且清晰的帧不足。")
    norm = positions / size
    span = np.ptp(norm[pool], axis=0)
    axis = int(span.argmax())
    axis_pos = norm[:, axis]
    # Pick the temporal direction of the widest sweep, including right-to-left.
    if pool[axis_pos[pool].argmin()] > pool[axis_pos[pool].argmax()]:
        axis_pos = -axis_pos
    s = axis_pos - axis_pos[pool].min()
    travel = float(span[axis])
    end_slack = min(.075, travel*.12)
    if travel > 7*(1-low) + 2*end_slack:
        raise StitchError("横扫跨度超过 8 张关键帧的覆盖范围，请拆分视频或降低目标重叠率。")

    # Collapse repeated views to a sub-1%-of-frame spatial grid, keeping the
    # sharpest representative (plus the temporal extremes per cell, for turns).
    # This bounds the fit even for minutes spent stationary at each endpoint.
    cells = {}
    for i in pool:
        cell = int(s[i]/.009)
        if cell not in cells:
            cells[cell] = [i, i, i]
        else:
            c = cells[cell]
            if scores[i] > scores[c[1]]:
                c[1] = i
            c[2] = i
    ids = np.unique([i for c in cells.values() for i in c])
    q, xy = s[ids], norm[ids]
    merit = np.clip(np.log((scores[ids] + 1e-3)/(np.median(scores[pool])+1e-3)), -4., 4.)
    # Relative area of two translated rectangles, accounting for vertical bob.
    dx = np.abs(xy[:, None, 0] - xy[None, :, 0])
    dy = np.abs(xy[:, None, 1] - xy[None, :, 1])
    overlap = np.maximum(0, 1-dx)*np.maximum(0, 1-dy)
    legal = (overlap >= low) & (overlap <= high)
    legal &= (q[:, None] > q[None, :]) & (ids[:, None] > ids[None, :])
    # Prefer the sharpest admissible observations; mild centering avoids
    # balances on the exact threshold where image-flow uncertainty matters.
    edge = np.where(legal, -.13*((overlap-target)/(high-low)*2)**2, -np.inf)
    previous = np.where(q <= end_slack, merit - 45*q, -np.inf)
    parents, best, solution = [], -np.inf, None
    cols = np.arange(len(ids))
    ideal_steps = max(1, round(travel/(1-target)))
    for steps in range(1, 8):
        options = edge + previous[None, :]
        parent = options.argmax(axis=1)
        previous = options[cols, parent] + merit
        parents.append(parent)
        end = np.where(q >= travel-end_slack, previous-45*(travel-q), -np.inf)
        at = int(end.argmax())
        value = end[at]/(steps+1) - .16*abs(steps-ideal_steps)
        if value > best:
            best = value
            back = [at]
            for row in reversed(parents):
                back.append(int(row[back[-1]]))
            solution = ids[back[::-1]]
    if solution is None:
        raise StitchError("没有可覆盖横扫范围的连续重叠清晰帧；请调整目标重叠率或使用更平稳、更长的横扫。")
    return solution.tolist()


def extract_panorama_keyframes(
    video_path: str | Path | MemoryClip, *, target_overlap: float = .57, reject_blur: bool = True,
    progress=None, cancel=None, on_keyframe=None, decode_budget: DecodeBudget | None = None,
) -> KeyframeSelection:
    """Measure every decoded frame, select sharp overlapping views, then re-decode.

    `target_overlap` is a fraction in [.35, .80]. `progress(message, percent)`
    and `cancel() -> bool` run on the caller thread. During the second pass
    `on_keyframe(zero_based_frame_index, original_bgr)` receives selected
    frames immediately. The two passes never retain the full decoded clip.
    """
    target = float(target_overlap)
    if not np.isfinite(target) or not .35 <= target <= .80:
        raise StitchError("目标重叠率必须在 35%–80% 之间。")
    path = video_path if isinstance(video_path, MemoryClip) else Path(video_path)
    _check_cancel(cancel)
    positions, scores, tracked, size, fps = _scan(path, progress, cancel, decode_budget)
    low, high = round(target-.12, 6), round(target+.11, 6)
    weak = _blur_mask(scores, fps)
    positions, bridged = _bridge_smears(positions, tracked & ~weak, fps)
    blur = weak if reject_blur else np.zeros(len(scores), bool)
    ids = _choose(positions, scores, tracked & ~blur, size, target, low, high)
    if len(ids)*size[0]*size[1] > MAX_TOTAL_PIXELS:
        raise StitchError("所选视频关键帧超出拼接的 240 MP 总像素预算。")
    cap = None if isinstance(path, MemoryClip) else _open_video(path, decode_budget)
    frames = []
    try:
        for i in range(ids[-1]+1):
            _check_cancel(cancel)
            # Sequential decode counts real frames, not often-inaccurate seek
            # timestamps in B-frame / variable-frame-rate phone recordings.
            if cap and not cap.grab():
                raise StitchError("第二次读取视频时提前结束。")
            if i != ids[len(frames)]:
                continue
            ok, frame = cap.retrieve() if cap else (True, path.frames[i])
            if not ok or frame is None or frame.shape[1::-1] != size:
                raise StitchError(f"无法读取原尺寸关键帧 {i}。")
            frames.append(frame)
            if on_keyframe:
                on_keyframe(i, frame)
            if progress:
                progress(f"提取高清关键帧 {len(frames)}/{len(ids)}", 80+20*len(frames)//len(ids))
    finally:
        if cap:
            cap.release()
    # Area overlap relative to the most recent previously selected frame.
    ref = np.searchsorted(ids, np.arange(len(scores)), side="left") - 1
    delta = np.abs(positions-positions[np.array(ids)[ref.clip(min=0)]]) / size
    overlaps = np.prod(np.maximum(0., 1.-delta), axis=1)
    diagnostics = dict(
        frame_count=len(scores), fps=fps, frame_width=size[0], frame_height=size[1],
        target_overlap=target, overlap_range=[low, high], reject_blur=bool(reject_blur),
        sharpness_metric="exposure_normalized_laplacian_variance",
        sharpness_curve=scores.round(5).tolist(), displacement_curve=positions[:, 0].round(3).tolist(),
        displacement_y_curve=positions[:, 1].round(3).tolist(),
        overlap_curve=overlaps.round(6).tolist(),
        rejected_blur_count=int(blur.sum()), rejected_blur_indices=np.flatnonzero(blur).tolist(),
        untracked_indices=np.flatnonzero(~tracked).tolist(),
        interpolated_motion_indices=np.flatnonzero(bridged).tolist(), selected_indices=ids,
        selected_overlaps=overlaps[ids[1:]].round(6).tolist(),
    )
    return KeyframeSelection(frames, ids, diagnostics)
