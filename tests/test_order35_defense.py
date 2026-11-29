"""Targeted publication checks; no inference, model downloads, or synthetic ballots."""
import csv
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from lxml import etree as ET
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from scripts.summarize_blind_eval import DEFAULT_KEY, markdown, read, summarize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PACKAGE = ROOT / "docs/结题交付大礼包"
REPORT = next(PACKAGE.glob("01*/*v3.0.md"))
DOC = REPORT.with_suffix(".docx")
DECK = next(PACKAGE.glob("02*/*v3.0.pptx"))
SPEECH = next(PACKAGE.glob("02*/8*v3.0.md"))
QA = next(PACKAGE.glob("02*/评委*v3.0.md"))
AGG = OUT / "blind-eval-summary-20261129/blind_eval_summary.md"
BALLOT = OUT / "blind-eval-user-20261129.json"
HAN = re.compile(r"[\u3400-\u9fff]")
SOURCE = REPORT.read_text("utf-8")


def archive(pattern):
    return read(next(OUT.glob(pattern)))


def csvrows(pattern):
    with next(OUT.glob(pattern)).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_real_blind_aggregate_matches_report_and_original_if_available():
    published = AGG.read_text("utf-8-sig").strip()
    rows = re.findall(r"(?m)^\| (实拍去重影|硬断缝纹理|实拍局部修缝|合计) \| ((?:\d+ \| ){4}\d+ \|)", published)
    assert len(rows) == 4
    for name, counts in rows:
        assert f"| {name} | {counts}" in SOURCE
    if BALLOT.exists():  # The raw original is intentionally not redistributed.
        ballot = read(BALLOT)
        result = summarize(read(DEFAULT_KEY), [ballot])
        assert markdown(result).strip() == published
        rejected = {r["id"] for r in ballot["responses"] if r["vote"] == "neither"}
        assert rejected == set(archive("order27-*/local_flow_report.json")["questions"])
    assert not list(PACKAGE.rglob(BALLOT.name))


def test_quantitative_claims_remain_tied_to_their_cohorts():
    def printed(value):
        assert value in SOURCE, value

    seams = archive("order1-*/summary.json")
    assert len(seams["rows"]) == 30
    assert sum(r["case_id"].startswith("controlled-") for r in seams["rows"]) == 5
    ap = archive("order5a-*/summary.json")["means"]
    printed(f'{(1-ap["apap_rmse_px"]/ap["global_rmse_px"]):.1%}')
    cup = next(r for r in archive("order13-*/summary.json")["cases"] if r["id"] == "lpc-cup-e95e0f77")
    printed(f'{cup["global_rmse_px"]:.1f} 降至 {cup["layered_rmse_px"]:.2f} px')
    row = next(r for r in csvrows("order8-*/statistical_tests.csv") if
               tuple(r[k] for k in ("subset","metric","method","comparator")) == ("all_12","lpips","gpt26","sdxl25"))
    printed(f'{row["wins"]} 胜 {row["losses"]} 负')
    printed(f'p = {float(row["p_holm"]):.4f}')
    router = archive("order9-*/summary.json")
    printed(f'{router["systems"]["hybrid_auto"]["separation_accuracy"]:.1%}')
    printed(f'{router["comparisons_vs_single"]["hybrid_auto"]["gpt26"]["estimated_service_fraction_saved"]:.1%}')
    peaks = {float(r["peak_vram_mb"]) / 1024 for r in csvrows("order3-*/vram_scaling.csv")}
    assert len(peaks) == 1
    printed(f"{peaks.pop():.2f} GiB")
    pro = archive("order12-*/summary.json")
    for k in ["sdxl25", "sdxl_twopass_refine", "gpt26"]:
        printed(f'{pro["means"][k]["lpips"]:.4f}')
    printed(f'{pro["highest_generation_peak_mib"]:.1f} MiB')
    wedge = csvrows("order28-*/offline_outpaint_v2_metrics.csv")
    for i, r in enumerate(wedge):
        precision = 4 if i == 0 else 2
        printed(f'| {r["scene"]} | {float(r["v1_void_near_black_pct"]):.2f}% | '
                f'{float(r["v2_void_near_black_pct"]):.{precision}f}% | {r["v2_valid_changed_pixels"]} px |')
    printed(f'{max(float(r["v2_peak_vram_mib"]) for r in wedge):.1f} MiB')
    flow = archive("order27-*/local_flow_report.json")["questions"]
    assert all(q["folded_pixels"] == 0 for q in flow.values())
    profile = flow["q09"]["platform_lip"]["median_vertical_gap_px"]
    printed(f'全局 H 为 {profile["global_h"]:.0f} px，仅 APAP 为 {profile["apap"]:.0f} px，'
            f'APAP 加局部光流为 {profile["local_flow"]:.0f} px')
    perf = archive("order17-*/perf_superres_report.json")["A"][-1]
    printed(f'{perf["total_speedup"]:.2f}×')
    printed(f'{1-perf["accelerated"]["stage_peak_rss_mib"]/perf["baseline"]["stage_peak_rss_mib"]:.1%}')
    release = archive("order33-*/pytest.json")
    assert release["tests"] == release["passed"]
    printed(f'{release["passed"]} 项自动化回归测试全部通过')


def test_editable_office_files_images_references_and_safe_bounds():
    doc, ppt = Document(DOC), Presentation(DECK)
    sources = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", SOURCE)
    assert len(doc.inline_shapes) == len(sources) == 16
    assert ppt.slide_width * 9 == ppt.slide_height * 16
    assert len(ppt.slides) == 17
    assert "[请本人核对填写]" in doc.paragraphs[6].text or any(
        "[请本人核对填写]" in p.text for p in doc.paragraphs[:12])
    for url in re.findall(r"\]\(([^)]+)\)", SOURCE):
        assert url.startswith("https://") or (REPORT.parent / url).is_file()
    for slide in ppt.slides:
        assert sum(s.shape_type == MSO_SHAPE_TYPE.PICTURE for s in slide.shapes) == 1
        for s in slide.shapes:
            assert min(s.left, s.top) >= 0 and min(s.width, s.height) > 0
            assert s.left+s.width <= ppt.slide_width and s.top+s.height <= ppt.slide_height
    for f in (DOC, DECK):
        with ZipFile(f) as z:
            assert z.testzip() is None
            for n in z.namelist():
                if "/media/" in n:
                    with Image.open(io.BytesIO(z.read(n))) as im:
                        im.load()
                        assert min(im.size) > 0
                        assert any(a != b for a,b in im.convert("RGB").getextrema())


def test_speech_fits_clock_and_matches_notes_and_qa():
    blocks = re.split(r"(?m)^## ", SPEECH.read_text("utf-8"))[1:]
    ppt = Presentation(DECK)
    assert len(ppt.slides) == len(blocks) == 17
    last = spoken = 0
    for i, (slide, block) in enumerate(zip(ppt.slides, blocks), 1):
        head, body = block.split("\n", 1)
        n, start, end, title = re.fullmatch(r"(\d+)｜(\d\d:\d\d)–(\d\d:\d\d)｜(.+)", head).groups()
        seconds = lambda s: int(s[:2])*60 + int(s[-2:])
        assert int(n) == i and seconds(start) == last < seconds(end)
        last = seconds(end)
        assert title in [s.text for s in slide.shapes if s.has_text_frame]
        with ZipFile(DECK) as z:
            notes = "".join(ET.fromstring(z.read(f"ppt/notesSlides/notesSlide{i}.xml")).itertext())
        for l in body.splitlines():
            if l and not l.startswith("["):
                assert l in notes
                spoken += len(HAN.findall(l))
    assert last == 480 and 1450 <= spoken <= 1650
    questions = re.findall(r"(?m)^## (\d\d)｜.+$", QA.read_text("utf-8"))
    assert list(map(int, questions)) == list(range(1,31))


PATTERNS = {
    "phone": r"(?<![a-zA-Z\d])(?:\+?86[ -]?)?1[3-9]\d(?:[ -]?\d){8}(?![a-zA-Z\d])",
    "student": r"(?<![a-zA-Z\d])\d{11}(?![a-zA-Z\d])|(?:学号|student[ _-]?id)[\s:：='\"-]*\d{6,16}",
    "api": r"(?:sk-[a-z\d_-]{16,}|AIza[a-z\d_-]{30,}|gh[pousr]_[a-z\d]{20,}|(?:api[_ -]?key|authorization)[\s='\":]+(?:Bearer )?[a-z\d_./+-]{16,})",
    "kaggle": r"(?:KGAT_[a-z\d_-]{10,}|KAGGLE_(?:KEY|API_TOKEN)[\s='\":]+[a-z\d_-]{12,}|[\"']key[\"']\s*:\s*[\"'][0-9a-f]{32}[\"'])",
    "local-path": r"[a-z]:[/\\]Users[/\\](?!Public\b)",
}


def test_privacy_of_publication_text_notes_metadata_and_links():
    files = [REPORT, DOC, DECK, SPEECH, QA, AGG, PACKAGE/"README.md",
             ROOT/"scripts/build_order35_defense.py", ROOT/"scripts/_defense_ooxml.py",
             ROOT/".gitignore", OUT/"order35-final-defense/acceptance.json", Path(__file__)]
    for f in files:
        if f.suffix in (".docx", ".pptx"):
            with ZipFile(f) as z:
                texts = []
                for n in z.namelist():
                    if n.endswith((".xml", ".rels")):
                        root = ET.fromstring(z.read(n))
                        texts.extend(root.itertext())
                        texts.extend(v for node in root.iter() for k,v in node.attrib.items()
                                     if k in ("Target","descr","name","title"))
                        for p in root.xpath("//*[local-name()='p']"):
                            texts.append("".join(p.xpath(".//*[local-name()='t']/text()")))
                    elif "/media/" in n:
                        with Image.open(io.BytesIO(z.read(n))) as im:
                            texts.extend(v for v in im.info.values() if isinstance(v,str))
        else:
            texts = [f.read_text("utf-8-sig")]
        for category, pattern in PATTERNS.items():
            assert not re.search(pattern, "\n".join(texts), re.I), (f.name, category)
