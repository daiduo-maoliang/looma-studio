"""Build the front/back deposit from one ordered, complete Python source volume.

The order groups modules for a reader; it is not an execution trace. There is
no filtering by the content of a code line and no truncation or renaming.
Numbering is assigned before the two excerpts are selected.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import tokenize
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "xiyuan_mvp"
ROWS = 52
HALF = 30 * ROWS

# Entry point and package initialization, followed by pairwise geometry.
OPENING = (
    "__main__.py", "__init__.py", "auto_pro_geometry.py", "_auto_pro_lens_guard.py",
    "apap_registration.py", "local_flow_align.py", "_flow_geometry.py",
    "hard_seam_snap.py", "auto_pro_appearance.py", "hdr_exposure_fusion.py",
)
# Other modules (including UI, workflow, offline and system modules) occupy
# the middle in repository-relative lexical order. End with the multi-image
# path, quality measurement, and the complete top-level Smart Auto-Pro driver.
CLOSING = (
    "mosaic_2d.py", "mosaic_2d_geometry.py", "mosaic_2d_compose.py",
    "spherical_features.py", "spherical_pose.py", "spherical_render.py",
    "spherical_blend.py", "spherical_pano.py", "pano_quality_audit.py",
    "smart_auto_pro.py",
)


@dataclass(frozen=True)
class SourceLine:
    module: str       # relative to the package
    number: int       # original one-based physical line number
    text: str         # original line minus comments/docstrings and trailing space
    ordinal: int      # one-based position in the entire normalized volume


def ordered_modules(root: Path = ROOT) -> list[str]:
    """Use the Git inventory so an untracked scratch/backup cannot enter a filing."""
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--", f"{PACKAGE}/*.py"], cwd=root,
    ).decode("utf-8")
    tracked = {name.removeprefix(PACKAGE + "/") for name in names.split("\0") if name}
    bookends = set(OPENING + CLOSING)
    if len(bookends) != len(OPENING + CLOSING) or not bookends <= tracked:
        raise ValueError("Source volume order must reference unique, tracked modules")
    return [*OPENING, *sorted(tracked - bookends), *CLOSING]


def effective_rows(source: str) -> list[tuple[int, str]]:
    """Remove only comments and actual Python docstrings, not string literals.

    AST columns are UTF-8 byte offsets. Tokenizer columns are Unicode character
    offsets. Preserve the original line numbers; never reformat with ast.unparse.
    """
    lines = source.split("\n")
    omit: dict[int, list[tuple[int, int]]] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            omit.setdefault(row, []).append((col, tok.end[1]))
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if ast.get_docstring(node, clean=False) is None:
            continue
        expr = node.body[0]
        for row in range(expr.lineno, expr.end_lineno + 1):
            line = lines[row - 1]
            data = line.encode("utf-8")
            start = len(data[:expr.col_offset].decode("utf-8")) if row == expr.lineno else 0
            end = len(data[:expr.end_col_offset].decode("utf-8")) if row == expr.end_lineno else len(line)
            omit.setdefault(row, []).append((start, end))
    result = []
    for row, line in enumerate(lines, 1):
        for start, end in sorted(omit.get(row, ()), reverse=True):
            line = line[:start] + line[end:]
        line = line.rstrip()
        if line:
            result.append((row, line))
    return result


def _inventory(root: Path) -> tuple[list[SourceLine], list[dict]]:
    ledger: list[SourceLine] = []
    manifest = []
    for name in ordered_modules(root):
        path = root / PACKAGE / name
        # Honor a Python file's encoding cookie and normalize CRLF to LF.
        with tokenize.open(path) as handle:
            source = handle.read()
        rows = effective_rows(source)
        first = len(ledger) + 1
        ledger.extend(SourceLine(name, n, line, ordinal)
                      for ordinal, (n, line) in enumerate(rows, first))
        manifest.append({
            "module": name, "physical_lines": source.count("\n") + int(bool(source) and not source.endswith("\n")),
            "effective_lines": len(rows), "first_ordinal": first, "last_ordinal": len(ledger),
            "sha256_utf8_lf": sha256(source.encode("utf-8")).hexdigest(),
        })
    return ledger, manifest


def source_stats(root: Path = ROOT) -> dict:
    """Machine-readable line count and ordered per-module audit trail."""
    ledger, manifest = _inventory(root)
    return {"file_count": len(manifest), "effective_lines": len(ledger), "per_file": manifest}


_NOTICE = re.compile(
    r"\bcopyright\b|©|\(c\)\s*(?:19|20)\d\d|spdx-(?:license-identifier|filecopyrighttext)|"
    r"\ball rights reserved\b|\b(?:MIT|Apache|BSD|GNU)\s+(?:\w+\s+){0,3}Licen[cs]e\b|"
    r"\blicensed under\b|\bpermission is hereby granted\b|版权所有|版权声明|著作权人\s*[:：]",
    re.IGNORECASE,
)


def source_pages(root: Path = ROOT) -> list[list[SourceLine]]:
    ledger, _ = _inventory(root)
    if len(ledger) <= 2 * HALF:
        raise ValueError("Source volume no longer exceeds the two excerpts; review filing plan")
    chosen = ledger[:HALF] + ledger[-HALF:]
    # A notice in an original deposited module calls for human review, not
    # merely stripping it along with the ordinary comments or docstrings.
    for name in dict.fromkeys(line.module for line in chosen):
        with tokenize.open(root / PACKAGE / name) as handle:
            if _NOTICE.search(handle.read()):
                raise ValueError(f"Review rights/notice before including module: {name}")
    if not any(line.module == OPENING[0] for line in chosen[:ROWS]):
        raise ValueError("The filing no longer starts at the package entry point")
    with tokenize.open(root / PACKAGE / CLOSING[-1]) as handle:
        last_def = ast.parse(handle.read()).body[-1]
    if (not isinstance(last_def, ast.FunctionDef) or not isinstance(last_def.body[-1], ast.Return)
            or chosen[-1].module != CLOSING[-1] or chosen[-1].number != last_def.end_lineno):
        raise ValueError("Last submitted line is not the natural return at the end of the final function")
    return [chosen[i:i + ROWS] for i in range(0, len(chosen), ROWS)]
