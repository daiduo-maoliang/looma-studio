"""Compare the checked-out v2.4 release to its three frozen inputs (no checkout)."""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import yaml

from scripts.verify_merge_preservation import ROOT, blob, digest, flatten, git, tests, tomllib, tree

SOURCES = {"order12_base": "d2df4b3dbfa2d8e3ff60cc8779a9bfd38314e61e",
           "v23_nine_engines": "59872b4b05910020cf0b66cbdd53ab29ebced156",
           "order25_audit": "191af8dc2d0476d1b2eaf703ba3d374084f9dd20"}


def diff(ref, *paths):
    return sorted(filter(None, git("diff", "--name-only", "--diff-filter=DMTR", "-z",
                                   ref, "--", *paths).decode().split("\0")))


@lru_cache(None)
def parser_options(source, route):
    # Execute trusted declarations only. Capture before parsing args or opening files.
    code = ast.parse(source)
    name = "_audit_main" if route == "audit" else "main"
    fun, = [f for f in code.body if isinstance(f, ast.FunctionDef) and f.name == name]
    ns = dict(argparse=argparse, Path=Path, sys=sys, __package__="xiyuan_mvp",
              __version__="probe", COLOR_PRESETS={})
    exec(compile(ast.Module(body=[fun], type_ignores=[]), "<parser>", "exec"), ns)

    class Captured(Exception):
        pass

    def capture(parser, *args, **kwargs):
        raise Captured(frozenset(opt for act in parser._actions for opt in act.option_strings))

    try:
        with patch.object(argparse.ArgumentParser, "parse_args", capture), \
                patch.object(argparse.ArgumentParser, "parse_intermixed_args", capture):
            ns[name](["serve"] if route == "serve" else [])
    except Captured as captured:
        return captured.args[0]
    raise RuntimeError("No parser reached: " + route)


def cli(read):
    src = read("xiyuan_mvp/cli.py")
    out = {"stitch": parser_options(src, "stitch")}
    for route in ("serve", "audit", "postprocess"):
        if f'["{route}"]' in src:
            parser = read("xiyuan_mvp/finish_cli.py") if route == "postprocess" else src
            out[route] = parser_options(parser, route)
    return out


def observe():
    inputs, expected_paths, old_tests, new_cli = {}, set(), defaultdict(set), defaultdict(set)
    working = lambda p: (ROOT / p).read_text("utf-8-sig")
    files = set(filter(None, git("ls-files", "-z").decode().split("\0")))
    options = cli(working)
    scripts = tomllib.loads(working("pyproject.toml"))["project"]["scripts"]
    failures = []
    for label, ref in SOURCES.items():
        entries = tree(ref)
        expected_paths.update(entries)
        missing = sorted(p for p in entries if p not in files or not (ROOT / p).is_file())
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", ref, "HEAD"], cwd=ROOT).returncode == 0
        if not ancestor or missing:
            failures.append(f"{label}: missing path or ancestry")
        def read(p):
            return blob(entries[p])

        archive = {p: oid for p, oid in entries.items() if p.startswith("outputs/")}
        changed_evidence = diff(ref, "outputs")
        changed_docs = diff(ref, ":(glob)**/*.md", "docs")
        if changed_evidence or set(changed_docs) - {"README.md", "CHANGELOG.md"}:
            failures.append(f"{label}: frozen output or historical documentation changed")
        test_names = []
        for p in entries:
            if p.startswith("tests/") and p.endswith(".py"):
                for k, fingerprint in tests(read(p)).items():
                    name = p + "::" + k
                    test_names.append(name)
                    old_tests[name].add(fingerprint)
        yamls = {}
        for p in entries:
            if (p.startswith("configs/") or p == "xiyuan_mvp/default.yaml") and p.endswith((".yml", ".yaml")):
                old = dict(flatten(yaml.safe_load(read(p))))
                current = dict(flatten(yaml.safe_load(working(p))))
                absent = sorted(old.keys() - current.keys())
                changed = sorted(k for k in old.keys() & current.keys() if old[k] != current[k])
                yamls[p] = dict(original_leaves=len(old), current_leaves=len(current),
                                missing=absent, changed=changed)
                if absent or changed:
                    failures.append(f"{label}: changed YAML contract: {p}")
        expected = cli(read)
        for route, flags in expected.items():
            new_cli[route].update(flags)
            if not flags <= options.get(route, set()):
                failures.append(f"{label}: flags missing for {route}")
        if not tomllib.loads(read("pyproject.toml"))["project"]["scripts"].items() <= scripts.items():
            failures.append(f"{label}: console entry point mismatch")
        inputs[label] = dict(commit=ref, ancestor=ancestor, tracked_paths=len(entries),
                             missing_paths=missing, tests=len(test_names), tests_sha256=digest(test_names),
                             experiment_files=len(archive), experiment_files_changed=changed_evidence,
                             experiment_manifest_sha256=digest(p + "\t" + o for p, o in archive.items()),
                             docs_changed=changed_docs, yaml=yamls,
                             cli_option_counts={k:len(v) for k,v in expected.items()})
    current_tests = {p.relative_to(ROOT).as_posix() + "::" + k: fp
                     for p in (ROOT / "tests").rglob("*.py")
                     for k, fp in tests(p.read_text("utf-8-sig")).items()}
    missing = sorted(old_tests.keys() - current_tests.keys())
    changed = sorted(k for k in old_tests.keys() & current_tests.keys() if current_tests[k] not in old_tests[k])
    if missing:
        failures.append("Missing test definitions")
    # Review against the newest nine-engine release, rather than silently allowing
    # arbitrary edits to legacy tests whose version assertions are being bumped.
    v23 = tree(SOURCES["v23_nine_engines"])
    extended = "tests/test_kaggle_notebook.py::test_bundled_sources_run_without_repository_files"
    reviews = {}
    for q in changed:
        p, k = q.split("::")
        if p in v23 and tests(blob(v23[p]).replace("2.3.0", "2.4.0")).get(k) == current_tests[q]:
            reviews[q] = "Only 2.3.0 -> 2.4.0 version literals changed."
        elif q == "tests/test_order4_gui_v1.py::test_offline_resources_and_blinding" and tests(
            blob(v23[p]).replace("validate_page(*PAGES[0]) == 39", "validate_page(*PAGES[0]) == 39 + 11")
        )[k] == current_tests[q]:
            reviews[q] = "Exactly 11 additional local image references required; blinded page unchanged."
        elif q == extended:
            previous = blob(v23[p])
            current = working(p)
            # Historical v2.3 assertions remain; the additional isolated audit
            # subprocess, output-file assertion and return-code check come from Order 25.
            prior_test = lambda t: next(f for f in ast.parse(t).body if getattr(f, "name", "") == k)
            old_body, body = (prior_test(t).body for t in (previous, current))
            audit_body = prior_test(blob(tree(SOURCES["order25_audit"])[p])).body
            appended = body[len(old_body):]
            if (appended and [ast.dump(s) for s in body[:len(old_body)]] == [ast.dump(s) for s in old_body]
                    and [ast.dump(s) for s in appended] == [ast.dump(s) for s in audit_body[-len(appended):]]):
                reviews[q] = "All v2.3 test statements followed by Order 25's isolated audit statements."
            else:
                failures.append("Unexpected Kaggle bundle probe change")
        else:
            failures.append("Unreviewed test AST change: " + q)
    return dict(scope="Tracked input paths; all pre-existing outputs/ files compared by Git blob identity "
                      "(SHA-256 manifests cover sorted path<TAB>Git blob ID lines). Git-normalized content, "
                      "not untracked runs. Tests are named function/method ASTs, not parametrized items. "
                      "All config YAML leaf keys and defaults, registered console targets, argparse option "
                      "spellings/negative aliases for stitch, audit, postprocess and serve; not a semantic proof.",
                sources=inputs, path_union=len(expected_paths), path_union_sha256=digest(expected_paths),
                docs_review="docs/ and archived Markdown unchanged. README replaces the active version, ZIP "
                            "and receipt guidance, retains previous workflow instructions and adds release sections; "
                            "CHANGELOG adds a new v2.4 release entry.",
                tests=dict(original_union=len(old_tests), current=len(current_tests), missing=missing,
                           changed_tests=reviews),
                console_targets=scripts, cli={k:dict(available=sorted(v), missing=sorted(new_cli[k] - v))
                                              for k,v in options.items()}, failures=failures, passed=not failures)


if __name__ == "__main__":
    receipt = observe()
    out = ROOT / "outputs/v24-grand-release-20261128/merge_preservation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(dict(passed=receipt["passed"], failures=receipt["failures"])))
    raise SystemExit(not receipt["passed"])
