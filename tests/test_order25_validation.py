"""Evidence-accounting regressions: never reward ties or attach a similarly named render."""
import pytest

from scripts.run_order25_quality_audit import attach_reference, ranking


def row(scene, method, score, loss):
    return dict(scene=scene, method=method, score=score, reference_loss=loss)


def test_quality_rank_uses_negative_loss_and_never_compares_different_scenes():
    # The absolute scale is deliberately reversed between scenes. Each ordering is perfect.
    rows = [row("A","a",100,10), row("A","b",90,11), row("B","a",3,3), row("B","b",2,4)]
    stats = ranking(rows, "score")
    assert stats["mean_within_scene_rho"] == pytest.approx(1)
    assert stats["pooled_rho_scene_confounded"] < 0
    assert stats["concordant"] == stats["pairs"] == 2


def test_quality_rank_retains_joint_single_ties_and_nulls():
    rows = [row("A","a",12,2), row("A","b",12,1), row("B","a",2,5), row("B","b",2,5),
            row("C","a",3,2), row("C","b",2,2)]
    stats = ranking(rows, "score")
    assert stats["mean_within_scene_rho"] is None
    assert stats["agreement_among_nonties"] is None
    assert stats["rho_defined_scenes"] == stats["strict_win_fraction"] == 0
    assert stats["nr_only_ties"] == stats["joint_ties"] == stats["target_only_ties"] == 1


def test_quality_rank_rejects_replicate_with_duplicate_case_method():
    with pytest.raises(ValueError, match="Duplicate"):
        ranking([row("A","a",7,1),row("A","a",7,1)],"score")


def test_historical_loss_join_verifies_candidate_identity():
    table = {("A","a"):{"lpips":.7,"png_sha256":"expected"}}
    candidate = dict(scene="A", method="a", source=dict(parent_png_sha256="unrelated"))
    with pytest.raises(ValueError, match="identity mismatch"):
        attach_reference(candidate, table)
    assert "reference_loss" not in candidate
    candidate["source"]["parent_png_sha256"] = "expected"
    attach_reference(candidate, table)
    assert candidate["reference_loss"] == .7
