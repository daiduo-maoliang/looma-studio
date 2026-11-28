"""Verify v2.3 merge provenance without checking out any source branch.

Run at the release worktree root with the project interpreter:
  python scripts/verify_merge_preservation.py [path/to/merge_preservation.json]
Reads Git objects (never writes Git state). Exits nonzero on a missing contract.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import yaml
try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "v2.2 baseline": "026d14b2df486fbcdc0702ffbaf7c1e9f7dfd1fb", "order13": "44bca7d86f81676c5e529dd6bba2c95078d09047", "order14": "2af79ac30b766f4156811f003f724d0ea38dc5b7",
    "order15": "88453f53a2bf03673b4c3a91d75c75f8b71517ee", "order16": "e4c5dbbc81fc9cbbe278073e95f06aa46326c567", "order17": "34aade9ed44e380d3a164f261a8c5acae1de73ca",
    "order18": "edc01ddbe67a726f0b5e8fc0e40249d3530b018b", "order20": "7af8e5281b6391c0b4a2855f421f733ca07c5eac", "order22": "a8b42a609724c7c3de3459272417adff01fbc3a3", "order23": "807924b2c1dcb4a9b8a9b3d8a0127f4c7c14f56e",
}
# The only four updated legacy test ASTs were reviewed against the v2.2 baseline.
REVIEWED = {
    "tests/test_kaggle_notebook.py::test_bundled_sources_run_without_repository_files": [
        "af43ac0d71eb3115b45082a3cc3abcf98280039e5f0b1ebf27865ba6db4a80eb",
        "Extend the existing detached Kaggle source probe from six to nine engines."
    ],
    "tests/test_order11_v2_studio.py::test_modes_and_actual_qthread_queue": [
        "ed98a2b17bc2e0b0f9fd51fee0f99af01145d96022d4358be920d8ff36c7c144",
        "Update the existing current-version assertion from 2.2.0 to 2.3.0."
    ],
    "tests/test_order4_gui_v1.py::test_flagship_selectors_and_legacy_defaults": [
        "15b5eae5cb3ea7045a17cadef3ac508f9331c4404f55d63547d79680e8386290",
        "Update the existing current-version assertion from 2.2.0 to 2.3.0."
    ],
    "tests/test_v22_mega_integration.py::test_health_reports_live_package_version_and_all_six_engines": [
        "4ac5329db41d7fe31cdba0b5d47ceae7f8c27c4fd280a796783596f9b019fd78",
        "Update the existing current-version assertion from 2.2.0 to 2.3.0."
    ]
}
DEFAULTS = ("configs/default.yaml", "xiyuan_mvp/default.yaml")
CLI = "xiyuan_mvp/cli.py"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


@lru_cache(maxsize=None)
def blob(oid):
    return git("cat-file", "blob", oid).decode("utf-8-sig")


def tree(commit):
    items = git("ls-tree", "-rz", commit).decode("utf-8").split("\0")
    result = {}
    for item in filter(None, items):
        header, name = item.split("\t", 1)
        mode, kind, oid = header.split()
        if kind != "blob":
            raise ValueError(f"Unmeasured entry ({kind}): {name}")
        result[name] = oid
    return result


def digest(lines):
    return sha256("".join(k + "\n" for k in sorted(lines)).encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def tests(text):
    result = {}
    def visit(body, prefix=""):
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                name = prefix + node.name
                if name in result:
                    raise ValueError(f"Duplicate test definition: {name}")
                result[name] = sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    visit(ast.parse(text).body)
    return result


def flatten(mapping, prefix=""):
    for k, v in mapping.items():
        name = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and v:
            yield from flatten(v, name)
        else:
            # Canonical JSON distinguishes booleans from 1/0 and includes typed lists.
            yield name, json.dumps(v, sort_keys=True, ensure_ascii=False)


@lru_cache(maxsize=None)
def cli_flags(source, entry="stitch"):
    # Run only the trusted, pinned argument-declaration code in main; stop at
    # the parse boundary, before file reads, pipeline work or serving a socket.
    # This measures argparse's generated negative aliases and loop-built flags.
    module = ast.parse(source)
    main, = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    ns = {"argparse": argparse, "__version__": "probe", "Path": Path, "sys": sys,
          "__package__": "xiyuan_mvp"}
    exec(compile(ast.Module(body=[main], type_ignores=[]), "<pinned-cli>", "exec"), ns)
    class Captured(Exception):
        pass
    def capture(parser, *a, **kw):
        raise Captured({f for action in parser._actions for f in action.option_strings})
    try:
        with patch.object(argparse.ArgumentParser, "parse_args", capture), \
                patch.object(argparse.ArgumentParser, "parse_intermixed_args", capture):
            ns["main"](["serve"] if entry == "serve" else [])
    except Captured as result:
        return result.args[0]
    raise ValueError("Parser was not captured")


def observe():
    failures, report = [], {}
    old_paths, old_tests, keysets, options = set(), defaultdict(set), defaultdict(set), defaultdict(set)
    entrypoints, receipts = {}, []
    current_tests = {}
    current_cli = (ROOT / CLI).read_text("utf-8")
    raw_yaml = {p: dict(flatten(yaml.safe_load((ROOT / p).read_text("utf-8")))) for p in DEFAULTS}
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["scripts"]
    for label, short in SOURCES.items():
        commit = git("rev-parse", short + "^{commit}").decode().strip()
        entries = tree(commit)
        paths = set(entries)
        old_paths |= paths
        entry = report[label] = {"commit": commit, "tracked_paths": len(paths),
                                 "ancestor_of_HEAD": subprocess.run(
                                     ["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=ROOT).returncode == 0}
        if not entry["ancestor_of_HEAD"]:
            failures.append(label + ": not an ancestor")
        defs = set()
        for path, oid in entries.items():
            if path.startswith("tests/") and path.endswith(".py"):
                for name, fingerprint in tests(blob(oid)).items():
                    qname = f"{path}::{name}"
                    old_tests[qname].add(fingerprint)
                    defs.add(qname)
        entry["test_definitions"] = len(defs)
        entry["test_names_sha256"] = digest(defs)
        for p in DEFAULTS:
            for key, val in flatten(yaml.safe_load(blob(entries[p]))):
                keysets[p, key].add(val)
        source = blob(entries[CLI])
        routes = ["stitch", "serve"] if '["serve"]' in source else ["stitch"]
        entry["cli_option_counts"] = {}
        for route in routes:
            flags = cli_flags(source, route)
            options[route] |= flags
            entry["cli_option_counts"][route] = len(flags)
        for key, value in tomllib.loads(blob(entries["pyproject.toml"]))["project"]["scripts"].items():
            if key in entrypoints and entrypoints[key] != value:
                failures.append(f"{label}: console target conflict {key}")
            entrypoints[key] = value
        if label.startswith("order"):
            prefix = f"outputs/{label}-"
            folders = {"/".join(p.split("/")[:2]) for p in paths if p.startswith(prefix)}
            if len(folders) != 1:
                failures.append(label + ": expected exactly one dated experiment directory")
            for folder in sorted(folders):
                expected = git("rev-parse", f"{commit}:{folder}").decode().strip()
                observed = git("rev-parse", f"HEAD:{folder}").decode().strip()
                dirty = git("diff", "--name-only", "HEAD", "--", folder).decode().splitlines()
                receipt = {"order": label, "path": folder,
                           "files": sum(p.startswith(folder + "/") for p in paths),
                           "tip_tree": expected, "release_tree": observed, "working_tree_changes": dirty}
                receipts.append(receipt)
                if expected != observed or dirty:
                    failures.append(label + ": committed experiment tree does not match release")
    tracked = set(filter(None, git("ls-files", "-z").decode().split("\0")))
    missing = sorted(p for p in old_paths if p not in tracked or not (ROOT / p).is_file())
    if missing:
        failures.append("expected tracked paths absent")
    for path in sorted((ROOT / "tests").rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        for definition, fp in tests(path.read_text("utf-8-sig")).items():
            current_tests[f"{name}::{definition}"] = fp
    missing_tests = sorted(set(old_tests) - current_tests.keys())
    if missing_tests:
        failures.append("expected test definitions absent")
    edited_tests = sorted(k for k, f in current_tests.items() if k in old_tests and f not in old_tests[k])
    reviews = []
    for test in edited_tests:
        actual = current_tests[test]
        expected, summary = REVIEWED.get(test, (None, "Unreviewed AST change"))
        if expected != actual:
            failures.append("edited historical test requires review: " + test)
        reviews.append({"test": test, "review": summary, "matches_reviewed_ast": expected == actual})
    yaml_receipt = {}
    for p in DEFAULTS:
        keys = {k: vs for (path, k), vs in keysets.items() if path == p}
        missing_keys = sorted(keys.keys() - raw_yaml[p].keys())
        changed = sorted(k for k, vs in keys.items() if k in raw_yaml[p] and vs != {raw_yaml[p][k]})
        if changed or missing_keys:
            failures.append(f"{p}: historical keys/defaults differ")
        yaml_receipt[p] = {"expected_leaf_keys": len(keys), "release_leaf_keys": len(raw_yaml[p]),
                           "expected_keys_sha256": digest(keys), "missing": missing_keys,
                           "default_value_differences": changed}
    cli_receipt = {}
    for route, wanted in options.items():
        actual = cli_flags(current_cli, route)
        absent = sorted(wanted - actual)
        cli_receipt[route] = {"expected_union": sorted(wanted), "release_new": sorted(actual - wanted), "missing": absent}
        if absent:
            failures.append("historical CLI options missing: " + route)
    if not entrypoints.items() <= scripts.items():
        failures.append("console script names/targets differ")
    source_revision = git("log", "-1", "--format=%H", "HEAD", "--", "xiyuan_mvp", "tests", "configs",
                          "pyproject.toml").decode().strip()
    return {"release_app_revision": source_revision, "scope": "Pinned v2.2 baseline and all nine accepted tips vs release worktree. "
            "Path inclusion, not byte identity, for all files. For experiments, compare recursive Git "
            "tree IDs and require clean tracked working copies. Git cannot attest to untracked historical files. "
            "Test functions/methods (decorators included in AST comparison), not parametrized pytest item counts. "
            "CLI comparison covers primary stitch/serve parser option spellings including argparse aliases, "
            "not option semantics. YAML comparison covers raw per-file leaf paths, types and values.",
            "sources": report, "paths": {"expected_union": len(old_paths), "expected_paths_sha256": digest(old_paths),
                                        "missing_or_untracked": missing},
            "tests": {"expected_union": len(old_tests), "expected_names_sha256": digest(old_tests),
                      "release": len(current_tests), "missing": missing_tests,
                      "not_AST_identical_to_any_input": reviews},
            "console_script_targets": entrypoints, "cli": cli_receipt, "yaml": yaml_receipt,
            "experiment_trees": receipts, "failures": failures, "passed": not failures}


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument("output", type=Path, nargs="?")
    args = argparser.parse_args()
    value = observe()
    data = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data)
    raise SystemExit(0 if value["passed"] else 1)
