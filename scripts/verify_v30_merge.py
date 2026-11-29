"""Check the v3.0 merge against both pinned parents without a checkout.

Run as python -m scripts.verify_v30_merge [final-source-revision].
Print a JSON inventory; fail on a missing path, output, test module or default.
"""
from __future__ import annotations

import json
import subprocess
import sys

import yaml

from scripts.verify_merge_preservation import ROOT, blob, digest, flatten, git, tests as test_asts, tree

FIRST = "9120f7adb7f2825475b3f387f4f42e3de3134e66"
ORDER28 = "02381554ffeb89d1a55d80cb28470d9b30f754fd"
MERGE = "880fbf7b981cff66b0c20bad241d32eb84bbd0bf"
SHARED_EDITS = {
    ".gitignore", "configs/default.yaml", "xiyuan_mvp/default.yaml", "xiyuan_mvp/config.py",
    "xiyuan_mvp/cli.py", "xiyuan_mvp/gui.py", "xiyuan_mvp/pipeline.py", "xiyuan_mvp/video_panorama.py",
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def inventory(final="HEAD"):
    final = git("rev-parse", "--verify", final + "^{commit}").decode().strip()
    check(git("show", "-s", "--format=%P", MERGE).decode().split() == [FIRST, ORDER28], "Wrong parents")
    subprocess.run(["git", "merge-base", "--is-ancestor", MERGE, final], cwd=ROOT, check=True)
    base_ref = git("merge-base", FIRST, ORDER28).decode().strip()
    base, left, right, merged, release = map(tree, (base_ref, FIRST, ORDER28, MERGE, final))
    union = left.keys() | right.keys()
    check(union <= merged.keys() and union <= release.keys(), "A parent path is missing")
    shared_changes = set()
    for path in union:
        l, r, old = left.get(path), right.get(path), base.get(path)
        if l == r or r == old:
            expected = l
        elif l == old:
            expected = r
        else:
            shared_changes.add(path)
            continue
        check(merged[path] == expected, f"Merge changed single-sided content: {path}")
    check(shared_changes == SHARED_EDITS, "Unreviewed overlapping edits")
    archives = {p for p in union if p.startswith("outputs/")}
    check(all(release[p] == merged[p] for p in archives), "Frozen output changed")
    docs = {p for p in right if p.startswith("scripts/order28/")}
    tests = {p for p in union if p.startswith("tests/") and p.endswith(".py")}
    o28_tests = {p for p in tests if right.get(p) != base.get(p)}
    check(all(release[p] == right[p] for p in docs | o28_tests), "Order 28 tools or tests changed")
    # Assert inherited CLI-independent config leaves, including their typed values.
    config_counts = {}
    for path in sorted(p for p in union if (p.startswith("configs/") and p.endswith(".yaml"))
                       or p == "xiyuan_mvp/default.yaml"):
        newest = dict(flatten(yaml.safe_load(blob(release[path]))))
        for side in (left, right):
            if path in side:
                prev = dict(flatten(yaml.safe_load(blob(side[path]))))
                check(prev.items() <= newest.items(), f"Changed inherited YAML leaf in {path}")
        config_counts[path] = len(newest)
    check(release["configs/default.yaml"] == release["xiyuan_mvp/default.yaml"], "Default YAML drift")
    changed_tests = sorted(p for p in tests if merged[p] != release[p])
    reviewed_tests = {
        "tests/test_order4_gui_v1.py": "test_offline_resources_and_blinding",
        "tests/test_v24_grand_release.py": "test_all_classic_comparisons_and_flagship_engines_are_exhibited",
        "tests/test_v30_integration.py": "test_public_version_and_probes",
        "tests/test_kaggle_notebook.py": "test_bundled_sources_run_without_repository_files",
    }
    check(set(changed_tests) <= reviewed_tests.keys(),
          "Unreviewed inherited test module changed")
    for path in changed_tests:
        before, after = (test_asts(blob(t[path])) for t in (merged, release))
        check(before.keys() <= after.keys(), f"Removed inherited test: {path}")
        check(all(before[n] == after[n] for n in before if n != reviewed_tests[path]),
              f"Changed unreviewed regression: {path}")
    return dict(status="passed", merge_base=base_ref, first_parent=FIRST, order28_parent=ORDER28,
                no_ff_merge=MERGE, final_source=final, union_paths=len(union),
                paths_unique_to_order28=len(right.keys() - left.keys()),
                unchanged_or_single_sided_blobs_at_merge=len(union)-len(shared_changes),
                reviewed_three_way_integrations=sorted(shared_changes),
                archived_output_files_unchanged=len(archives),
                archived_manifest_sha256=digest(p + "\t" + release[p] for p in archives),
                yaml_leaf_counts=config_counts, packaged_defaults_identical=True,
                inherited_test_modules=len(tests), inherited_test_modules_updated=changed_tests,
                test_updates="Extended exact gallery count/order, standalone Kaggle module origins, and live health checks.",
                order28_test_and_tool_files_identical=sorted(docs | o28_tests),
                prior_orders_receipt="outputs/v30-homepage-merge-20261129/preservation.json")


if __name__ == "__main__":
    print(json.dumps(inventory(*sys.argv[1:]), indent=2, ensure_ascii=False))
