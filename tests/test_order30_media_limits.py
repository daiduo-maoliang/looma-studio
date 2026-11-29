"""Limits applied before raster/codec allocations on the offline workbench paths."""
import cv2
import numpy as np
import pytest

from xiyuan_mvp import web_workflows as web
from xiyuan_mvp.errors import StitchError
from xiyuan_mvp.web_codec import encode_b64


def _box(tag, body):
    return (len(body)+8).to_bytes(4, "big") + tag + body


def _table(tag, entry):
    return _box(tag, bytes(4) + (1).to_bytes(4, "big") + entry)


def _track(width=640, height=360, frames=64, self_contained=True):
    ref = _box(b"url ", int(self_contained).to_bytes(4, "big"))
    sample = bytearray(78)
    sample[6:8] = (1).to_bytes(2, "big")  # dref index
    sample[24:28] = width.to_bytes(2, "big") + height.to_bytes(2, "big")
    stsd = _table(b"stsd", _box(b"mp4v", bytes(sample)))
    stsz = _box(b"stsz", bytes(8) + frames.to_bytes(4, "big"))
    tables = _box(b"dinf", _table(b"dref", ref)) + _box(b"stbl", stsd+stsz)
    return _box(b"trak", _box(b"mdia", _box(b"hdlr", bytes(8)+b"vide") + _box(b"minf", tables)))


@pytest.mark.parametrize("extra", [
    _track(self_contained=False), _track(width=8192, height=1024),
    _track(frames=1201), _box(b"trak", b""),
])
def test_each_track_checked_before_native_decode(extra):
    raw = _box(b"ftyp", b"isom"+bytes(4)) + _box(b"mdat", b"data") + _box(b"moov", _track()+extra)
    with pytest.raises((ValueError, StitchError)):
        web._validate_mp4(raw)


def test_aggregate_cap_precedes_first_raster_allocation(monkeypatch):
    monkeypatch.setattr(web, "MAX_TOTAL_PIXELS", 480_000)
    monkeypatch.setattr(web, "decode_image", lambda *_: pytest.fail("decoded before finishing header preflight"))
    png = cv2.imencode(".png", np.zeros((400,400,3), np.uint8))[1]
    with pytest.raises(ValueError, match="Combined"):
        web._photos([encode_b64(png)]*4, 4, 9)


def test_decode_budget_checks_decoded_work_not_only_frame_count():
    # 1080p and 200 frames *individually* fit; their product does not.
    web.VIDEO_BUDGET.check(1920, 1080, 192)
    with pytest.raises(StitchError):
        web.VIDEO_BUDGET.check(1920, 1080, 200)


def test_twelve_shuffled_views_keep_full_width_and_offer_nonperiodic_viewer():
    # Every photo is necessary: adjacent tiles overlap, endpoints do not.
    scene = np.random.default_rng(3001).integers(0, 255, (176, 2000, 3), np.uint8)
    tiles = [scene[:, x:x+240] for x in range(0, 1761, 160)]
    order = np.random.default_rng(3002).permutation(12)
    encoded = [encode_b64(cv2.imencode(".png", tiles[i])[1]) for i in order]
    result = web.run_workflow("/api/multi-stitch", {"images_b64": encoded})
    assert result.response["metrics"]["image_count"] == 12
    assert result.image.shape == scene.shape
    assert result.viewer and b'data-kind="flat"' in result.viewer
    # A cut is not a geometric loop. No invented angular error is returned.
    assert result.response["metrics"]["loop_error_deg"] is None
