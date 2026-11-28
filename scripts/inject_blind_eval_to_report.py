"""Offline, idempotent ballot → unblinding → Markdown/Word/PowerPoint publication.

Run from the repository root:
  .venv/Scripts/python.exe scripts/inject_blind_eval_to_report.py blind_eval_results.json

Supply ALL complete ballots for this edition in each run (snapshot, not append).
Only aggregates are retained; no ballots, names or API calls enter the deliverables.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PACKAGE = ROOT / "docs/结题交付大礼包"
CACHE = ROOT / "outputs/order6-delivery"
KEY = ROOT / "deliverables/final-blind-eval/answer_key.json"
REPORT = "01-结题研究报告"
DECK = "02-结题答辩材料"
MD = "曦源结题研究报告-v1.0.md"
DOCX = "复旦曦源结题研究报告-v1.0.docx"
PPTX = "复旦曦源结题答辩-v1.0.pptx"
SPEECH = "8分钟答辩逐字讲稿.md"
QA = "评委与导师高频QA25题.md"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def run(script: str, *args: object) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)], cwd=ROOT,
        capture_output=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "QT_QPA_PLATFORM": "offscreen"},
    )
    if proc.returncode:
        raise ValueError(f"{script}: {(proc.stderr or proc.stdout).strip()}")


def check_filled(stage: Path, summary: dict) -> None:
    """Check the visible Word/PPT tables, not metadata, notes or hidden text."""
    for folder, name in [(REPORT, MD), (DECK, SPEECH), (DECK, QA)]:
        if not (stage / folder / name).read_text(encoding="utf-8-sig").strip():
            raise ValueError(f"空交付物：{name}")
    rows = [*summary["groups"].items(), ("合计", summary["overall"])]
    expected = [[g, *(str(c[k]) for k in ("n", "candidate_wins", "baseline_wins", "ties", "neither")),
                 f"{c['candidate_win_rate']:.1%}"] for g, c in rows]
    md = (stage / REPORT / MD).read_text(encoding="utf-8")
    md_rows = [[v.strip() for v in r.strip().strip("|").split("|")]
               for r in md.splitlines() if r.startswith("|")]
    if not all(row in md_rows for row in expected):
        raise ValueError("报告 Markdown 分组统计与揭盲汇总不一致")
    for folder, name, ns in [(REPORT, DOCX, W), (DECK, PPTX, A)]:
        with ZipFile(stage / folder / name) as z:
            if z.testzip():
                raise ValueError(f"损坏的 Office 文件：{name}")
            xmls = (["word/document.xml"] if ns == W else
                    [p for p in z.namelist() if p.startswith("ppt/slides/slide") and p.endswith(".xml")])
            if ns == A and len(xmls) != 16:
                raise ValueError("回填不得改变 16 页答辩结构")
            tables = (tbl for p in xmls for tbl in ET.fromstring(z.read(p)).iter(ns + "tbl"))
            for tbl in tables:
                actual = [["".join(node.text or "" for node in cell.iter(ns+"t"))
                           for cell in row.findall(ns+"tc")] for row in tbl.findall(ns+"tr")]
                if all(row in actual for row in expected):
                    break
            else:
                raise ValueError(f"{name} 分组统计与揭盲汇总不一致")


def publish(files: list[tuple[Path, Path]], backup: Path) -> None:
    """Do not leave a mix of old and new material on a build error or Office file lock."""
    backup.mkdir()
    history = []
    try:
        for i, (src, dst) in enumerate(files):
            dst.parent.mkdir(parents=True, exist_ok=True)
            previous = None
            if dst.exists():
                previous = backup / str(i)
                shutil.copy2(dst, previous)
            os.replace(src, dst)
            history.append((dst, previous))
    except OSError:
        for dst, previous in reversed(history):
            if previous is None:
                dst.unlink()
            else:
                os.replace(previous, dst)
        raise


def inject(ballots: list[Path], *, output_root: Path = PACKAGE, answer_key: Path = KEY) -> dict:
    dest = output_root.resolve()
    cache = CACHE if dest == PACKAGE.resolve() else dest / "盲评汇总"
    paths = [p.resolve(strict=True) for p in ballots]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("请传入本轮全部答卷路径，同一路径不可重复")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A sibling has the same relative link depth as the final package. Work is staged on
    # the destination volume so Word and PPT can both finish before anything is replaced.
    with TemporaryDirectory(dir=dest.parent, prefix=".order6-") as tmp:
        stage = Path(tmp)
        agg = stage / "aggregate"
        run("summarize_blind_eval.py", "--results", *paths, "--key", answer_key.resolve(), "--output-dir", agg)
        evidence = agg / "blind_eval_summary.json"
        summary = json.loads(evidence.read_text(encoding="utf-8"))
        for name, folder in [("build_final_report.py", REPORT), ("build_defense_deck.py", DECK)]:
            run(name, "--blind-summary", evidence, "--output-dir", stage / folder)
        check_filled(stage, summary)
        files = [(p, dest / p.relative_to(stage)) for d in [stage / REPORT, stage / DECK]
                 for p in sorted(d.rglob("*")) if p.is_file()]
        files.extend((p, cache / p.name) for p in [evidence, agg / "blind_eval_summary.md"])
        publish(files, stage / "backup")
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ballots", type=Path, nargs="*", help="本轮全部匿名答卷；默认为当前目录 blind_eval_results.json")
    parser.add_argument("--output-root", type=Path, default=PACKAGE, help="交付根目录；非默认路径为独立沙盒，不更新正式汇总")
    args = parser.parse_args()
    try:
        s = inject(args.ballots or [Path("blind_eval_results.json")], output_root=args.output_root)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"回填失败：{exc}\n")
    print(f"已更新报告与答辩材料：{s['ballots']} 份答卷，{s['overall']['n']} 个有效题次。")


if __name__ == "__main__":
    main()
