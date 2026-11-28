"""Offline cloud-grid, lock, journal and bounded-resume contracts for Order 8."""
import cv2
import numpy as np
import pytest

from scripts import run_order8_cloud as runner
from xiyuan_mvp.cloud_seam_repair import repair_seam


def sample(side=97):
    yy, xx = np.indices((side, side))
    base = np.stack([xx*2, yy*2, (xx+yy)%255], axis=-1).astype("uint8")
    hard = np.zeros(base.shape[:2], "uint8")
    hard[13:34, 15:36] = 255
    return base, hard, hard.copy()


def test_precropped_uses_whole_offcenter_window_without_reframing():
    base, hard, soft = sample()
    def editor(img, alpha, _):
        assert np.array_equal(img, cv2.resize(base, (1024,1024), interpolation=cv2.INTER_LANCZOS4))
        assert np.array_equal(alpha, 255-cv2.resize(hard, (1024,1024), interpolation=cv2.INTER_NEAREST_EXACT))
        return 255-img
    out, met = repair_seam(base, hard, soft, editor=editor, precropped=True)
    assert met['window']['xyxy'] == [0,0,97,97]
    assert not np.any(base[hard==0] != out[hard==0])
    with pytest.raises(ValueError, match="square"):
        repair_seam(base[:70], hard[:70], soft[:70], editor=lambda *_: pytest.fail(), precropped=True)


def test_retry_cap_persists_across_restart_and_logs_no_transport_secrets(tmp_path, monkeypatch):
    def fail(*args, **kw):
        raise RuntimeError("HTTP 429 test-SECRET")
    monkeypatch.setattr(runner, "project_edit", fail)
    monkeypatch.setattr(runner, "sleep", lambda _:None)
    arr = sample()
    for _ in range(2):
        with pytest.raises(RuntimeError):
            runner.fresh(runner.R[0], arr, tmp_path)
    j = tmp_path/'attempts.json'
    assert "SECRET" not in j.read_text()
    attempts = runner.load(j)
    assert len(attempts) == 5
    assert all(a["retryable"] and a["http_status"] == 429 for a in attempts)
    assert runner.safe_failure(RuntimeError("HTTP 401"))["retryable"] is False


def test_replay_raw_transaction_and_no_duplicate_call(tmp_path, monkeypatch):
    def allowed(im, mask, prompt, response_info):
        response_info.update(requested_model=runner.MODEL, http_status=200, response_model_matches=None)
        return 255-im
    monkeypatch.setattr(runner, "project_edit", allowed)
    arr = sample()
    p1, info1 = runner.fresh(runner.R[0], arr, tmp_path)
    monkeypatch.setattr(runner, "project_edit", lambda *a, **kw: pytest.fail("billed again"))
    p2, info2 = runner.fresh(runner.R[0], arr, tmp_path)
    assert p1 == p2 and info1 == info2
    assert len(runner.load(tmp_path/'attempts.json')) == 1
