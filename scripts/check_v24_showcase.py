"""Offline Qt Chromium acceptance: actually operate every comparison, thumbnail and companion page."""
import json
import os
from pathlib import Path
import base64
import hashlib
import io
import re

from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-accelerated-2d-canvas --disable-gpu-rasterization "
                      "--disable-gpu-compositing --enable-unsafe-swiftshader")
from PySide6.QtCore import QUrl
from PySide6.QtWebEngineCore import (QWebEnginePage, QWebEngineProfile, QWebEngineUrlRequestInterceptor,
                                     qWebEngineChromiumVersion)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication
from check_order16_viewer import evaluate, read_when
from check_order4_pages import validate_page

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "deliverables/final-showcase"


class Offline(QWebEngineUrlRequestInterceptor):
    def __init__(self):
        super().__init__()
        self.blocked = []

    def interceptRequest(self, info):
        url = info.requestUrl()
        if url.scheme() == "data" or (url.isLocalFile() and Path(url.toLocalFile()).resolve().is_relative_to(SITE)):
            return
        self.blocked.append(url.scheme())
        info.block(True)


class Page(QWebEnginePage):
    def javaScriptConsoleMessage(self, level, message, line, source):
        if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            self.errors.append(message[:180])


# Await decoding both sides after *each* case/mode transition, not just on initial load.
EXERCISE = r"""
(async () => {
 const all=s=>Array.from(document.querySelectorAll(s)), id=s=>document.getElementById(s);
 const ready=async img=>{
   // A src mutation only becomes the active request after a microtask; do not
   // ask Chromium to decode a previous, cancelled request.
   await Promise.resolve();
   try{await img.decode()}catch(e){throw Error([img.id,img.getAttribute('src'),img.complete,img.naturalWidth,e.message].join(' : '))}
   if(!img.naturalWidth)throw Error(img.alt)
 };
 let modes=0,charts=0,plates=0;
 for(const [section,nav] of all('.nav button').entries()){
   nav.click();
   for(let i=0;i<id('cases').children.length;i++){
     id('cases').children[i].click();
     if(section===3){
       id('openchart').click(); await ready(id('lightimg'));id('closebox').click();charts++;continue;
     }
     const n=all('#modes .pick').length;
     for(let j=0;j<Math.max(1,n);j++){
       if(n)all('#modes .pick')[j].click();
       await Promise.all([ready(id('lhs')),ready(id('rhs'))]);
       id('range').value='73';id('range').dispatchEvent(new Event('input'));
       if(id('compare').style.getPropertyValue('--pos')!=='73%')throw Error('slider');
       modes++;
     }
   }
 }
 for(const btn of all('.figure-button')){
   await ready(btn.querySelector('img'));btn.click();await ready(id('lightimg'));
   if(!id('lightbox').open || id('lightimg').getAttribute('src')!==btn.dataset.full)throw Error('plate');
   id('closebox').click();plates++;
 }
 // The classic atlas changes image src dynamically; decode every distinct
 // bundled URL in Chromium, not just the img elements left on the last tab.
 const urls=new Set([...document.images].map(im=>im.getAttribute('src')));
 for(const m of id('exhibit-data').textContent.matchAll(/"(assets\/[^"]+)"/g))urls.add(m[1]);
 let minWidth=Infinity;
 for(const url of urls){
   const im=new Image();
   await new Promise((resolve,reject)=>{im.onload=resolve;im.onerror=()=>reject(Error(url));im.src=url});
   // Materialize a decoded bitmap, independently of viewport visibility.
   // Off-DOM HTMLImageElement.decode() in Qt can reject an already loaded
   // image when Chromium declines to predecode it for a future paint.
   const bitmap=await createImageBitmap(im);
   if(bitmap.width!==im.naturalWidth || bitmap.height!==im.naturalHeight)throw Error('bitmap: '+url);
   bitmap.close();
   if(!im.naturalWidth)throw Error('zero natural width: '+url);
   minWidth=Math.min(minWidth,im.naturalWidth);
 }
 window.done=JSON.stringify({slider_combinations:modes,charts,flagship_plates:plates,
   browser_decoded_assets:urls.size,min_natural_width:minWidth});
})().catch(e=>window.done=JSON.stringify({error:e.message}));
"""


def decode_embedded_images(page):
    """Decode companion-page images too; these data URLs are not in assets/."""
    evaluate(page, """(async () => {
      const sizes=[];
      for(const img of document.images){
        if(!img.src.startsWith('data:image/')) throw Error('expected an embedded image');
        const bitmap=await createImageBitmap(img);
        sizes.push([bitmap.width,bitmap.height]); bitmap.close();
      }
      window.companion=JSON.stringify(sizes);
    })().catch(e=>window.companion=JSON.stringify({error:e.message}))""")
    sizes = read_when(page, "window.companion")
    assert isinstance(sizes, list) and sizes and all(w > 0 and h > 0 for w, h in sizes), sizes
    return sizes


def check_masthead(page):
    title = evaluate(page, "document.title")
    header = evaluate(page, "document.querySelector('header').innerText")
    assert title.startswith("Looma Studio · 织幕") and "Looma Studio · 织幕" in header
    return title


def companion_provenance():
    """The two exhibition exports were reissued, but their observations weren't.

    Pins originate from the previous release's *image content*, not HTML or
    PNG metadata. The audit image excludes only the branded header band.
    """
    def embedded(name, fmt):
        data = (SITE / name).read_bytes()
        return base64.b64decode(re.search(rb"data:image/" + fmt + rb";base64,([A-Za-z0-9+/=]+)", data)[1],
                                validate=True)
    jpeg = hashlib.sha256(embedded("viewer_360.html", b"jpeg")).hexdigest()
    assert jpeg == "ce7892e906889451c456bc9dacd235779fafb5e40f04daede3f7c249787322ac"
    with Image.open(io.BytesIO(embedded("quality_certificate.html", b"png"))) as im:
        body = im.convert("RGB").crop((0, 156, im.width, im.height)).tobytes()
    raster = hashlib.sha256(body).hexdigest()
    assert raster == "65f29036ee535ab2e6308aa6529311fb76a898094906f5bd451082a09994eb6a"
    return {"viewer_jpeg_sha256": jpeg, "certificate_rgb_below_header_y156_sha256": raster,
            "match_pre_rebrand_release": True}


def main():
    app = QApplication([])
    profile = QWebEngineProfile()
    gate = Offline()
    profile.setUrlRequestInterceptor(gate)
    view = QWebEngineView()
    page = Page(profile, view)
    page.errors = []
    view.setPage(page)
    view.resize(1250, 800)
    view.show()
    page.load(QUrl.fromLocalFile(str(SITE / "interactive_showcase.html")))
    read_when(page, "document.querySelector('#cases button') && 'true'")
    evaluate(page, EXERCISE)
    evidence = read_when(page, "window.done")
    assert "error" not in evidence, evidence
    evidence["page_titles"] = {"interactive_showcase.html": check_masthead(page)}
    assert (evidence["slider_combinations"], evidence["charts"], evidence["flagship_plates"]) == (57, 5, 15), evidence
    assert evidence["min_natural_width"] > 0, evidence
    view.resize(375, 750)
    layout = read_when(page, """innerWidth < 500 && JSON.stringify({
      viewport: document.documentElement.clientWidth, content: document.documentElement.scrollWidth})""")
    assert layout["viewport"] == layout["content"], layout
    evaluate(page, "document.querySelector('[href=\"viewer_360.html\"]').click()")
    evidence["viewer_renderer"] = read_when(page, """document.querySelector('#hud')?.textContent.includes('FOV')
      && JSON.stringify(document.querySelector('#hud').textContent.split('  ·  ')[0])""")
    evidence["viewer_embedded_image_sizes"] = decode_embedded_images(page)
    evidence["page_titles"]["viewer_360.html"] = check_masthead(page)
    evaluate(page, """document.querySelector('[data-mode="1"]').click()""")
    assert evaluate(page, """document.querySelector('[data-mode="1"]').getAttribute('aria-pressed')==='true'""")
    page.load(QUrl.fromLocalFile(str(SITE / "interactive_showcase.html")))
    read_when(page, "document.querySelector('.open-demo') && 'true'")
    evaluate(page, "document.querySelector('[href=\"quality_certificate.html\"]').click()")
    read_when(page, """location.pathname.endsWith('/quality_certificate.html') && document.images.length>0 &&
      Array.from(document.images).every(im=>im.complete && im.naturalWidth>0) && 'true'""")
    evidence["certificate_embedded_image_sizes"] = decode_embedded_images(page)
    evidence["page_titles"]["quality_certificate.html"] = check_masthead(page)
    assert not page.errors, page.errors
    assert not gate.blocked, gate.blocked
    size = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
    assert size < 24_000_000, size
    evidence.update(chromium=qWebEngineChromiumVersion(), scheme="file", console_errors=page.errors,
                    non_site_requests=gate.blocked, mobile_viewport_px=layout["viewport"], planet_mode=True,
                    certificate_decoded=True, site_bytes=size,
                    decoded_local_images=validate_page(SITE / "interactive_showcase.html", "assets"))
    assert evidence["browser_decoded_assets"] == evidence["decoded_local_images"], evidence
    evidence.update(broken_images=0, external_requests=len(gate.blocked),
                    console_error_count=len(page.errors), companion_provenance=companion_provenance())
    dest = ROOT / "outputs/order33-looma-rebrand-20261129/gallery-check.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", "utf8", newline="\n")
    print(dest.name, evidence)
    view.close()


if __name__ == "__main__":
    main()
