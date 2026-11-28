"""Offline unblinding. Pass one or more complete downloaded ballots as arguments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_KEY = Path(__file__).resolve().parents[1] / "deliverables/final-blind-eval/answer_key.json"
RULE = ("分母为全部有效题次（含平局与都不好）。胜方 1 分、负方 0 分；"
        "打平双方各 0.5 分；都不好双方各 0 分，不计作平局。")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def counters():
    return dict(candidate_wins=0, baseline_wins=0, ties=0, neither=0)


def score(c):
    n = sum(c.values())
    return {**c, "n": n, "candidate_win_rate": c["candidate_wins"] / n,
            "baseline_win_rate": c["baseline_wins"] / n, "tie_rate": c["ties"] / n,
            "candidate_score": c["candidate_wins"] + .5 * c["ties"],
            "baseline_score": c["baseline_wins"] + .5 * c["ties"]}


def summarize(key, ballots):
    questions = key["questions"]
    if key["schema"] != 1 or not questions or not ballots:
        raise ValueError("需要有效题库和至少一份完整答卷")
    counts = {q["group"]: counters() for q in questions.values()}
    matchups = {}
    total = counters()
    for idx, ballot in enumerate(ballots, 1):
        if ballot["schema"] != 1 or ballot["edition"] != key["edition"]:
            raise ValueError(f"第 {idx} 份：题库版本不匹配")
        rows = ballot["responses"]
        if (not isinstance(rows, list) or len(rows) != len(questions)
                or {r["id"] for r in rows} != set(questions)):
            raise ValueError(f"第 {idx} 份：漏答、重复或未知题号")
        for row in rows:
            q = questions[row["id"]]
            assets = q["images"]
            if (len(assets) != 2 or {a["role"] for a in assets.values()} != {"candidate", "baseline"}
                    or {row["left"], row["right"]} != set(assets)):
                raise ValueError(f"第 {idx} 份 / {row['id']}：左右素材与揭盲映射不符")
            vote = row["vote"]
            if vote in ("left", "right"):
                outcome = assets[row[vote]]["role"] + "_wins"
            elif vote in ("tie", "neither"):
                outcome = "ties" if vote == "tie" else "neither"
            else:
                raise ValueError(f"第 {idx} 份 / {row['id']}：无效选项")
            counts[q["group"]][outcome] += 1
            names = {a["role"]: a["method"] for a in assets.values()}
            pair = (q["group"], names["candidate"], names["baseline"])
            if pair not in matchups:
                matchups[pair] = counters()
            matchups[pair][outcome] += 1
            total[outcome] += 1
    return {"edition": key["edition"], "ballots": len(ballots), "scoring": RULE,
            "groups": {k: score(v) for k, v in counts.items()}, "overall": score(total),
            "comparisons": [{"group": g, "candidate": c, "baseline": b, **score(v)}
                            for (g, c, b), v in sorted(matchups.items())]}


def markdown(summary):
    rows = [
        f"匿名盲评（{summary['ballots']} 份完整答卷）",
        "",
        "| 分组 | 题次 | 候选胜 | 对照胜 | 打平 | 都不好 | 候选胜率 | 对照胜率 | 平局率 | 候选总分 | 对照总分 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in [*summary["groups"].items(), ("合计", summary["overall"])]:
        rows.append(f"| {name} | {c['n']} | {c['candidate_wins']} | {c['baseline_wins']} "
                    f"| {c['ties']} | {c['neither']} | {c['candidate_win_rate']:.1%} "
                    f"| {c['baseline_win_rate']:.1%} | {c['tie_rate']:.1%} "
                    f"| {c['candidate_score']:g} | {c['baseline_score']:g} |")
    rows += ["", RULE, "", "按实际方法揭盲（同一批答卷的细分，不重复计入合计）：", "",
             "| 分组 | 候选 / 对照 | 题次 | 候选胜率 | 平局率 | 候选 / 对照得分 |",
             "|---|---|---:|---:|---:|---:|"]
    for c in summary["comparisons"]:
        rows.append(f"| {c['group']} | {c['candidate']} / {c['baseline']} | {c['n']} "
                    f"| {c['candidate_win_rate']:.1%} | {c['tie_rate']:.1%} "
                    f"| {c['candidate_score']:g} / {c['baseline_score']:g} |")
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ballots", type=Path, nargs="*", help="下载的答卷，默认为 blind_eval_results.json")
    parser.add_argument("--results", type=Path, nargs="+", help="显式指定一或多份答卷")
    parser.add_argument("--answer-key", "--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="默认当前目录")
    args = parser.parse_args()
    inputs = args.ballots + (args.results or []) or [Path("blind_eval_results.json")]
    if len({p.resolve() for p in inputs}) != len(inputs):
        parser.error("同一答卷路径不可重复统计")
    try:
        summary = summarize(read(args.answer_key), [read(p) for p in inputs])
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    table = markdown(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "blind_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "blind_eval_summary.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
