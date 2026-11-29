"""Test the filing ledger against original source, independently of PDF layout."""

import ast
import io
import subprocess
from pathlib import Path

import pytest

from scripts import order34_source as deposit


def test_effective_physical_rows_and_hash_inside_literal():
    src = (
        '"""模块文档\n不计入行数。"""\n'
        '# module comment\n'
        'def 显示(颜色):\n'
        '    """首条说明，含 # 仍属于文档。"""   # strip both\n'
        '    标签 = "#不是注释"   # trailing comment\n'
        '    文本 = """首行\n'
        '# 这是真实字符串的内容，不是注释\n'
        '末行"""\n'
        '    return (\n'
        '        标签 + 文本\n'
        '    )\n'
    )
    assert deposit.effective_rows(src) == [
        (4, "def 显示(颜色):"), (6, '    标签 = "#不是注释"'),
        (7, '    文本 = """首行'), (8, '# 这是真实字符串的内容，不是注释'), (9, '末行"""'),
        (10, '    return ('), (11, '        标签 + 文本'), (12, '    )'),
    ]
    # AST columns are byte offsets. Keep the class declaration before its
    # docstring even when that same physical line contains a multibyte name.
    assert deposit.effective_rows('class 模型: "说明"\n') == [(1, 'class 模型:')]
    assert deposit.effective_rows('async def f():\n    ""\n    return 1\n') == [
        (1, 'async def f():'), (3, '    return 1'),
    ]


@pytest.mark.parametrize("notice", [
    "Copyright Jane Doe", "© 2026", "SPDX-License-Identifier: BSD-3-Clause",
    "Apache License, Version 2.0", "Permission is hereby granted", "版权所有",
])
def test_notice_in_a_comment_or_docstring_stops_deposit(monkeypatch, notice):
    # A notice must not disappear merely because the printable listing omits
    # comments and docstrings. Exercise the guard in the actual selection path.
    monkeypatch.setattr(deposit, 'HALF', 1)
    row = deposit.SourceLine("example.py", 4, "x = 1", 1)
    monkeypatch.setattr(deposit, "_inventory", lambda root: ([row] * 3, []))
    monkeypatch.setattr(deposit.tokenize, 'open', lambda path: io.StringIO(f'"""{notice}"""\nx = 1\n'))
    with pytest.raises(ValueError, match="Review rights/notice"):
        deposit.source_pages()


def test_real_volume_is_complete_and_both_halves_are_contiguous():
    stats = deposit.source_stats()
    files = stats["per_file"]
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", deposit.PACKAGE],
                                      cwd=deposit.ROOT).decode("utf-8").split("\0")
    names = [f["module"] for f in files]
    assert {p.split("/", 1)[1] for p in tracked if p.endswith(".py")} == set(names)
    assert len(set(names)) == stats["file_count"] == len(files)
    assert stats["effective_lines"] == sum(f["effective_lines"] for f in files)
    assert [f["first_ordinal"] for f in files[1:]] == [f["last_ordinal"] + 1 for f in files[:-1]]
    pages = deposit.source_pages()
    assert len(pages) == 60 and all(len(page) == 52 for page in pages)
    rows = [row for page in pages for row in page]
    end = stats["effective_lines"]
    assert [r.ordinal for r in rows] == [*range(1, 1561), *range(end - 1559, end + 1)]
    package = Path(deposit.ROOT) / deposit.PACKAGE
    original = {name: (package / name).read_text("utf-8").splitlines()
                for name in {r.module for r in rows}}
    for row in rows:
        assert row.text.strip()
        assert original[row.module][row.number - 1].startswith(row.text)
        assert deposit._NOTICE.search(row.text) is None
    assert rows[0].module == "__main__.py" and rows[0].text == "import os"
    last = rows[-1]
    assert last.module == "smart_auto_pro.py" and last.text.strip() == "return result"
    final_fn = ast.parse("\n".join(original[last.module])).body[-1]
    assert isinstance(final_fn.body[-1], ast.Return)
    assert last.number == final_fn.end_lineno
