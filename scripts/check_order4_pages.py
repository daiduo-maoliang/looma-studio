"""Check offline HTML/JS/CSS references and decode all deliverable image assets."""
from __future__ import annotations

import base64
import io
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from PIL import Image

BASE = Path(__file__).resolve().parents[1] / "deliverables"
PAGES = ((BASE / "final-showcase/interactive_showcase.html", "assets"),
         (BASE / "final-blind-eval/index.html", "images"))
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for attr in ("src", "poster", "href"):
            value = attrs.get(attr)
            if value and not value.startswith("#"):
                self.paths.add(value)
        if attrs.get("srcset"):
            self.paths.update(s.strip().split()[0] for s in attrs["srcset"].split(","))


def validate_page(page, asset_dir):
    root = page.parent.resolve()
    todo, seen, images = [page.resolve()], set(), set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Invalid or empty offline resource: {path}")
        if path.suffix.lower() in IMAGE_EXT:
            with Image.open(path) as im:
                im.load()
            images.add(path)
        elif path.suffix in {".html", ".css", ".js", ".json"}:
            text = path.read_text(encoding="utf-8")
            refs = References()
            if path.suffix == ".html":
                refs.feed(text)
            # Includes image paths inside the offline JS / JSON manifests.
            refs.paths.update(re.findall(
                r"""["'`]([^"'`<>\n]+?\.(?:jpe?g|png|webp|gif|svg))["'`]""",
                text, re.IGNORECASE))
            refs.paths.update(v.strip(" '\"") for v in re.findall(r"(?<![\w.])url\(([^)]+)\)", text, re.I))
            for ref in refs.paths:
                embedded = re.fullmatch(r"data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)", ref)
                if embedded:
                    with Image.open(io.BytesIO(base64.b64decode(embedded[2], validate=True))) as im:
                        if im.format.lower() != embedded[1]:
                            raise ValueError(f"Embedded image type mismatch in {path.name}")
                        im.load()
                    continue
                url = urlsplit(ref)
                if url.scheme or url.netloc or url.path.startswith(("/", "\\")):
                    raise ValueError(f"Non-relative URL in {path.name}: {ref[:80]}")
                todo.append((path.parent / unquote(url.path)).resolve())
    bundled = {p.resolve() for p in (root / asset_dir).rglob("*") if p.suffix.lower() in IMAGE_EXT}
    if not images or images != bundled:
        raise ValueError(f"Assets directory / referenced images mismatch: {images ^ bundled}")
    return len(images)


if __name__ == "__main__":
    for page, folder in PAGES:
        print(f"{page.relative_to(BASE)}: {validate_page(page, folder)} images decoded; offline references OK")
