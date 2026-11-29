"""Offline, read-only credential/PII audit of the release worktree and its portable ZIP.

Run with the build interpreter (PyInstaller is needed to read the executable):
    python scripts/audit_v23_release.py [--zip deliverables/...zip] [--report outputs/...json]

Diagnostics report locations and rule IDs, never matching text. A violation or
an unreadable archive fails the audit. This is a signature scan, not proof that
arbitrary identifiers, steganography, or text visible only in images are absent.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import io
import json
import marshal
import re
import subprocess
import sys
import tempfile
import types
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]

# Use ASCII numeric classes deliberately: these rules target serialized values.
# The negative decimal-prefix assertion avoids scientific metrics' fraction parts.
RULES = {
    "provider_key": r"(?:(?<![a-zA-Z0-9])sk-[a-zA-Z0-9_-]{8,}|gh[pousr]_[a-zA-Z0-9]{12,}|github_pat_[a-zA-Z0-9_]{16,}|KGAT_[a-zA-Z0-9_=-]{8,}|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[\w-]{35}|hf_[a-zA-Z0-9]{25,}|xox[baprs]-[a-zA-Z0-9-]{20,})",
    "bearer": r"(?i:\bbearer)[ \t]+[a-zA-Z0-9._~+/=-]{8,}",
    "secret_assignment": r"""(?i:\b(?:[\w-]*api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|aws_secret_access_key|kaggle[_-](?:key|api_token)|password))["']?\s*[:=]\s*["']?([a-zA-Z0-9+/=._~-]{12,})(?=["'\s,;}\]]|$)""",
    "legacy_kaggle_key": r"""(?i:["']key["'])\s*:\s*["'][0-9a-fA-F]{32}["']""",
    "private_key": r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----\s+[a-zA-Z0-9+/=]{16,}",
    "cn_mobile": r"(?<![a-zA-Z0-9_])(?<![0-9]\.)(?:\+?86[ -]?)?1[3-9][0-9][ -]?[0-9]{4}[ -]?[0-9]{4}(?![a-zA-Z0-9_])",
    "labelled_phone": r"""(?i:(?:联系电话|电话号码|手机(?:号码|号)?|\b(?:phone|mobile|telephone)(?:[_ -]?(?:no|number))?))["']?\s*[:=：]\s*["']?\+?[0-9][() .-]*[0-9](?:[() .-]*[0-9]){5,13}(?![0-9])""",
    "labelled_student_id": r"""(?i:(?:学号|学生编号|\bstudent[_ -]?(?:id|number|no)|\bmatriculation[_ -]?(?:id|no)))["']?\s*(?:[:=：]\s*)?["']?[a-zA-Z]{0,4}[0-9]{5,15}(?![a-zA-Z0-9])""",
    "bare_11_digit_id": r"(?<![a-zA-Z0-9_])(?<![0-9]\.)[0-9]{11}(?![a-zA-Z0-9_])",
}

# Retain rule identity in redacted diagnostics across source and frozen scans.
COMPILED = {name: re.compile(pattern) for name, pattern in RULES.items()}
SENSITIVE_FILES = {".netrc", "_netrc", ".git-credentials", ".env", ".pypirc", "id_rsa",
                   "id_ed25519", "kaggle.json", "access_token", "credentials.json", "fusion-provider.json"}
TEXT_SUFFIX = set(".txt .log .json .jsonl .csv .tsv .yaml .yml .toml .ini .cfg .conf .xml .rels .svg .md .rst .js .mjs .css .py .html .in .looma .xiyuan .ps1 .bat .sh .gitignore .gitattributes".split())
ARCHIVE_SUFFIX = {".zip", ".whl", ".docx", ".pptx", ".xlsx", ".npz"}

# Reviewed, exact fixture fingerprints. A change in the value OR location
# invalidates the exception; do not blanket-ignore tests, URL numbers or docs.
FIXTURE_HASHES = {"183aefd65c25a8dad57e449c919947023b560622c1102a3ef76f7267c3474ea3",
                  "1f6c2ff934379d9f1ebc0945501d46f373c8c0676edda449c0501bfe057e5dc3"}
FLICKR_HASH = "13aee12605c730d7072c28a6d82a2120ebdcc5a96b97b084270d7c8aef75139e"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def classification(name, rule, match, text):
    value = match.group(match.lastindex or 0)
    if (name == "tests/test_gpt_fusion.py" and rule in {"provider_key", "secret_assignment"}
            and digest(value) in FIXTURE_HASHES):
        return "offline provider fixture"
    if (name == "tests/test_project_image_api.py" and rule == "secret_assignment"
            and digest(value) == "572c98bf4ebf66b8daaaaa8cd73436d03b7eea42226f212a5ad471b9026ac0f6"):
        return "offline provider fixture"
    if rule == "secret_assignment" and value == "provider.api_key" and name == "gpt_fusion_mvp/core.py":
        return "runtime provider property reference"
    if (rule in {"cn_mobile", "bare_11_digit_id"} and digest(value) == FLICKR_HASH
            and text[max(0, match.start()-42):match.start()].endswith("flickr.com/photos/spacexphotos/")):
        return "public Flickr image identifier"
    return None


class Audit:
    def __init__(self, reviewed_dependency_groups=None, *, build_roots=()):
        if reviewed_dependency_groups is None:
            reviewed_dependency_groups = json.loads(Path(__file__).with_name(
                "v23_privacy_dependency_review.json").read_text(encoding="utf-8"))
            # Same wheel bytes at the rebranded location. All context, count and
            # member fingerprints apply unchanged; never allowlist by suffix.
            reviewed_dependency_groups += [
                {**r, "member": r["member"].replace("XiyuanStudio", "LoomaStudio", 2)}
                for r in reviewed_dependency_groups if r["member"].startswith("XiyuanStudio/")
            ]
        self.groups = {(r["member"], r["rule"]): r for r in reviewed_dependency_groups}
        self.pinned_members = {r["member"] for r in self.groups.values() if r.get("member_sha256")}
        self.member_hashes = {}
        self.pending = defaultdict(list)
        self.counts = Counter()
        self.reviewed = Counter()
        self.hits = []
        self.finding_count = 0
        self.violations_by_rule = Counter()
        # Only the shipped ZIP is gated against the actual checkout/interpreter
        # prefixes. Never serialize their values, even in a failed receipt.
        spellings = {s for root in build_roots for s in (str(root), Path(root).as_posix())}
        spellings |= {json.dumps(s, ensure_ascii=esc)[1:-1] for s in spellings for esc in (False, True)}
        self.path_strings = tuple(s.casefold() for s in spellings)
        self.path_bytes = set()
        for s in spellings:
            for enc in ("utf-8", "utf-16le", "utf-16be", "gb18030"):
                self.path_bytes.add(s.encode(enc).lower())
        self.path_hits = set()

    def build_path(self, name, value):
        if not self.path_strings or name in self.path_hits:
            return
        if isinstance(value, str):
            value = value.casefold()
            markers = self.path_strings
        else:
            value = value.lower()
            markers = self.path_bytes
        if any(marker in value for marker in markers):
            self.path_hits.add(name)
            self.hit(name, "local_build_path")

    def hit(self, name, rule, line=None):
        self.finding_count += 1
        self.violations_by_rule[rule] += 1
        # Even an archive member or source filename might itself hold a secret.
        if any(pattern.search(name) for pattern in COMPILED.values()) or any(
                s in name.casefold() for s in self.path_strings):
            name = "redacted-location:" + digest(name)[:16]
        if len(self.hits) < 60:
            self.hits.append({"location": name, "rule": rule, "line": line})

    def text(self, name, text):
        self.build_path(name, text)
        for rule, pattern in COMPILED.items():
            for match in pattern.finditer(text):
                reason = classification(name, rule, match, text)
                if reason:
                    self.reviewed[reason] += 1
                elif (name, rule) in self.groups:
                    # Never discard a rule by file/suffix. Pin the *exact*
                    # multiset of full matching strings/constants AND start/end
                    # offsets. Identical values in a new context invalidate it.
                    span = f"{match.start()}:{match.end()}:"
                    context = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
                    self.pending[name, rule].append((digest(span + context), text.count("\n", 0, match.start()) + 1))
                else:
                    self.hit(name, rule, text.count("\n", 0, match.start()) + 1)

    def code(self, name, obj):
        if isinstance(obj, types.CodeType):
            self.build_path(name, obj.co_filename)
            self.code(name, obj.co_consts)
        elif isinstance(obj, (tuple, frozenset)):
            for item in obj:
                self.code(name, item)
        elif isinstance(obj, str):
            self.text(name, obj)
        elif isinstance(obj, bytes):
            self.build_path(name, obj)
            self.binary(name, obj)

    def binary(self, name, data):
        # Scan printable ASCII/UTF-16 strings in metadata and native binaries;
        # pixel content and arbitrary opaque numerical arrays aren't OCR'd.
        for pattern, encoding in BINARY_RUNS:
            for match in pattern.finditer(data):
                s = match.group()
                if BINARY_GATE.search(s.replace(b"\0", b"")):
                    self.text(name, s.decode(encoding))

    def executable(self, name, data):
        from PyInstaller.archive.readers import CArchiveReader
        # The archive reader needs a file. Keep the private scratch EXE in the
        # worktree (the isolated-launch check is the separate builder's job).
        (ROOT / ".work").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="privacy-", dir=ROOT / ".work") as tmp:
            exe = Path(tmp) / "candidate.exe"
            exe.write_bytes(data)
            reader = CArchiveReader(str(exe))
            pyz_count = 0
            for entry, toc in reader.toc.items():
                path = f"{name}!{entry}"
                self.counts["exe_entries"] += 1
                if toc[-1] == "z":
                    pyz = reader.open_embedded_archive(entry)
                    for module in pyz.toc:
                        pyz_count += 1
                        self.text(path, module)
                        member = f"{path}!{module}"
                        if member in self.pinned_members:
                            self.member_hashes[member] = hashlib.sha256(pyz.extract(module, raw=True)).hexdigest()
                        self.code(member, pyz.extract(module))
                elif toc[-1] in {"s", "m", "M"}:
                    self.code(path, marshal.loads(reader.extract(entry)))
                else:
                    self.content(path, reader.extract(entry), 1)
            if not pyz_count:
                raise ValueError("empty frozen module archive")
            self.counts["pyz_modules"] += pyz_count

    def content(self, name, data, depth=0):
        if depth > 6:
            raise ValueError("unexpected archive nesting")
        part = PurePosixPath(name.split("!")[-1])
        self.build_path(name, name)
        self.build_path(name, data)
        if name in self.pinned_members:
            self.member_hashes[name] = hashlib.sha256(data).hexdigest()
        suffix = part.suffix.lower()
        self.text(name, str(part))
        if part.name.lower() in SENSITIVE_FILES:
            self.hit(name, "credential_filename")
        if data.startswith(b"PK\x03\x04") or suffix in ARCHIVE_SUFFIX:
            with ZipFile(io.BytesIO(data)) as z:
                for entry in z.infolist():
                    if entry.is_dir():
                        continue
                    self.counts["archive_members"] += 1
                    self.content(f"{name}!{entry.filename}", z.read(entry), depth + 1)
            return
        if suffix == ".pyc":
            self.counts["pyc_members"] += 1
            self.code(name, marshal.loads(data[16:]))
            return
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            # Numbers that happen to occur in deflated IDAT pixels are not
            # serialized identifiers. Inspect *actual* PNG metadata instead,
            # including zlib-compressed text and bytes after the IEND chunk.
            self.counts["png_metadata_scans"] += 1
            offset = 8
            while offset + 12 <= len(data):
                size = int.from_bytes(data[offset:offset+4], "big")
                kind = data[offset+4:offset+8]
                end = offset + size + 12
                if end > len(data):
                    raise ValueError("truncated PNG")
                if kind not in {b"IDAT", b"fdAT"}:
                    chunk = data[offset+8:end-4]
                    if kind in {b"zTXt", b"iTXt"}:
                        key, _, tail = chunk.partition(b"\0")
                        if kind == b"zTXt":
                            chunk = key + b": " + zlib.decompress(tail[1:])
                        else:
                            compressed = tail[0]
                            _, _, content = tail[2:].split(b"\0", 2)
                            chunk = key + b": " + (zlib.decompress(content) if compressed else content)
                    if kind in {b"tEXt", b"iTXt", b"zTXt"}:
                        self.text(name, chunk.replace(b"\0", b": ").decode(
                            "utf-8" if kind == b"iTXt" else "latin1"))
                    else:
                        self.binary(name, chunk)
                offset = end
                if kind == b"IEND":
                    self.binary(name, data[offset:])
                    return
            raise ValueError("missing PNG IEND")
        if part.name.lower() in {"loomastudio.exe", "xiyuanstudio.exe"}:
            self.executable(name, data)
        if suffix in TEXT_SUFFIX or data.startswith((b"\xff\xfe", b"\xfe\xff")) or (not data.startswith(b"MZ") and b"\0" not in data[:2048]
                                     and all(c >= 32 or c in (9, 10, 13) for c in data[:2048])):
            for enc in ("utf-16", "utf-8-sig", "gb18030", "latin1"):
                if enc == "utf-16" and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
                    continue
                try:
                    text = data.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("text decoding unsuccessful")
            if "\0" in text:  # BOM-less UTF-16, sometimes used by Windows logs
                for enc in ("utf-16le", "utf-16be"):
                    try:
                        self.text(name, data.decode(enc))
                    except UnicodeDecodeError:
                        pass
            self.counts["text_members"] += 1
            self.text(name, text)
            if suffix in {".html", ".css", ".json", ".svg"}:
                # Offline spherical HTML exports can carry their own JPEG.
                # A visual asset's encoded form would hide its EXIF strings.
                for m in re.finditer(r"data:(?:image|text|application)/([a-z0-9.+-]+);base64,([A-Za-z0-9+/]{8,}={0,2})", text, re.I):
                    raw = base64.b64decode(m[2], validate=True)
                    self.counts["inline_assets"] += 1
                    self.content(f"{name}!embedded.{m[1].lower()}", raw, depth + 1)
            if suffix == ".xml" and name.split("!")[-1].startswith(("word/", "ppt/", "xl/")):
                root = ET.fromstring(data)
                # Join text separated by rich-text formatting within each paragraph.
                for el in root.iter():
                    if el.tag.rsplit("}", 1)[-1] in {"p", "si"}:
                        self.text(name, "".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")))
        else:
            self.counts["binary_members"] += 1
            self.binary(name, data)

    def result(self):
        for (name, rule), captures in self.pending.items():
            expected = self.groups[name, rule]
            batch = digest("".join(sorted(tag for tag, _line in captures)))
            if (len(captures) == expected["count"] and batch == expected["matching_contexts_sha256"]
                    and self.member_hashes.get(name) == expected.get("member_sha256")):
                self.reviewed[expected["reason"]] += len(captures)
            else:
                for _, line in captures:
                    self.hit(name, rule, line)
        self.pending.clear()
        return {"counts": dict(self.counts), "reviewed_nonsecrets": dict(self.reviewed),
                "violations_by_rule": {rule: self.violations_by_rule[rule] for rule in
                                       sorted(set(RULES) | {"credential_filename"} | self.violations_by_rule.keys())},
                "violation_count": self.finding_count, "violations": self.hits}


BINARY_RUNS = tuple((re.compile(p), e) for p, e in (
    (rb"[ -~]{7,}", "ascii"), (rb"(?:[ -~]\x00){7,}", "utf-16le"),
    (rb"(?:\x00[ -~]){7,}", "utf-16be")))
BINARY_GATE = re.compile(rb"(?i:sk-|gh[pousr]_|github_pat_|KGAT_|AKIA|ASIA|AIza|hf_|xox|bearer|key|token|password|secret|phone|mobile|student|matriculation)|[0-9]{3}")


def repository_files():
    raw = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT)
    files = {name.decode("utf-8") for name in raw.split(b"\0") if name}
    # Include every output, even an ignored image/archive awaiting release review.
    files.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "outputs").rglob("*")
                 if p.is_file())
    return sorted(files)


def audit_portable_zip(archive):
    """Scan decompressed release members, including the EXE's Python archives."""
    audit = Audit(build_roots=(ROOT, Path(sys.prefix).resolve()))
    with archive.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256").hexdigest()
    with ZipFile(archive) as z:
        for item in z.infolist():
            if not item.is_dir():
                audit.counts["outer_zip_members"] += 1
                audit.content(item.filename, z.read(item))
    if not audit.counts["pyz_modules"] or not audit.counts["pyc_members"]:
        raise ValueError("missing frozen archives")
    return {"sha256": checksum, **audit.result(), "local_build_paths": {
        "checked": ["worktree root", "build interpreter prefix"],
        "scope": "Decompressed member paths/bytes, native binaries, frozen code filenames and constants. "
                 "Current absolute paths in native/forward-slash and JSON-escaped spellings; "
                 "UTF-8, UTF-16LE/BE and GB18030. Not a scan for arbitrary vendor debug paths.",
        "matching_members": len(audit.path_hits)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    audit = Audit()
    corpus = hashlib.sha256()
    for name in repository_files():
        file = ROOT / name
        if args.report and file.resolve() == args.report.resolve():
            continue  # A receipt cannot attest to its own checksum.
        if file.is_symlink() or not file.resolve().is_relative_to(ROOT):
            raise ValueError("out-of-tree repository entry")
        data = file.read_bytes()
        audit.counts["repository_files"] += 1
        audit.counts["repository_bytes"] += len(data)
        corpus.update(name.encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
        audit.content(name, data)
    scope = "All tracked and nonignored worktree files plus every file under outputs (except this receipt). "
    if args.zip:
        scope += "Also includes the release ZIP and its frozen Python archives. "
    result = {"rules": sorted(RULES), "scope": scope + (
        "Checks nested archives, decoded inline media, PNG metadata and printable strings. "
        "Git object history and ignored build/test scratch outside outputs are not release inputs. "
        "Signature-based; no OCR or steganography analysis."),
              "repository": {**audit.result(), "corpus_sha256": corpus.hexdigest()}}
    violations = audit.finding_count
    if args.zip:
        result["portable_zip"] = audit_portable_zip(args.zip.resolve())
        violations += result["portable_zip"]["violation_count"]
    result["status"] = "failed" if violations else "passed"
    body = json.dumps(result, indent=2, ensure_ascii=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(body + "\n", encoding="utf-8", newline="\n")
    print(body)
    return bool(violations)


if __name__ == "__main__":
    raise SystemExit(main())
