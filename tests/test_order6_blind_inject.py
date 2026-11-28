"""Anonymous fixtures exist only within the test directory, never in the final report."""
import json
from pathlib import Path

import pytest

from scripts import inject_blind_eval_to_report as delivery


def ballot(tmp, name, votes=("candidate", "baseline", "tie", "neither")):
    key = json.loads(delivery.KEY.read_text(encoding="utf-8"))
    data = dict(schema=1, edition=key["edition"], responses=[])
    for i, (qid, q) in enumerate(key["questions"].items()):
        sides = list(q["images"])
        if i % 2:
            sides.reverse()
        choice = votes[i % len(votes)]
        vote = next((side for side, asset in zip(("left", "right"), sides)
                     if q["images"][asset]["role"] == choice), choice)
        data["responses"].append(dict(id=qid, left=sides[0], right=sides[1], vote=vote))
    path = tmp / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_real_builders_inject_native_group_tables_and_keep_ballots_private(tmp_path):
    """End-to-end under an isolated destination: no fake evidence in published files."""
    a = ballot(tmp_path, "fixture-a.json")
    b = ballot(tmp_path, "fixture-b.json", ("tie",))
    dest = tmp_path / "package"
    result = delivery.inject([a, b], output_root=dest)
    total = result["overall"]
    assert (result["ballots"], total["n"], total["candidate_wins"], total["baseline_wins"],
            total["ties"], total["neither"]) == (2, 24, 3, 3, 15, 3)
    assert total["candidate_win_rate"] == 3 / 24
    assert total["candidate_score"] == 3 + 15 / 2
    assert len(result["groups"]) == 3
    delivery.check_filled(dest, result)
    assert json.loads((dest / "盲评汇总/blind_eval_summary.json").read_text(encoding="utf-8")) == result
    assert sorted(p.name for p in dest.rglob("*.json")) == ["blind_eval_summary.json"]
    assert not (dest / "03-财务日志").exists()
    # Re-run with a new snapshot: do not silently append old votes.
    changed = delivery.inject([b], output_root=dest)
    assert changed["ballots"] == 1 and changed["overall"]["ties"] == 12
    delivery.check_filled(dest, changed)
    with pytest.raises(ValueError, match="汇总不一致"):
        delivery.check_filled(dest, result)


@pytest.mark.parametrize("bad", ["edition", "missing", "repeat_path"])
def test_bad_ballots_do_not_replace_published_material(tmp_path, bad):
    dest = tmp_path / "package"
    doc = dest / delivery.REPORT / delivery.DOCX
    doc.parent.mkdir(parents=True)
    doc.write_bytes(b"keep")
    p = ballot(tmp_path, "fixture.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    if bad == "edition":
        data["edition"] = "wrong"
    elif bad == "missing":
        data["responses"].pop()
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        delivery.inject([p, p] if bad == "repeat_path" else [p], output_root=dest)
    assert doc.read_bytes() == b"keep"
    assert not (dest / delivery.DECK).exists()
    assert not (dest / "盲评汇总").exists()


def test_publisher_rolls_back_if_office_has_a_file_open(tmp_path, monkeypatch):
    old = tmp_path / "dest"
    old.mkdir()
    (old / "report").write_bytes(b"original")
    files = []
    for name in ("report", "new_chart", "locked_ppt"):
        p = tmp_path / name
        p.write_bytes(b"replacement")
        files.append((p, old/name))
    real_replace = delivery.os.replace

    def locked(src, dst):
        if Path(dst).name == "locked_ppt":
            raise PermissionError("Office file lock")
        return real_replace(src, dst)

    monkeypatch.setattr(delivery.os, "replace", locked)
    with pytest.raises(PermissionError):
        delivery.publish(files, tmp_path / "backup")
    assert (old / "report").read_bytes() == b"original"
    assert not (old / "new_chart").exists()
