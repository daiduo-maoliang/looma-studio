"""Offline Qt Chromium acceptance: actually operate every comparison, thumbnail and companion page."""
import json
import os
from pathlib import Path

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
   if(!im.naturalWidth)throw Error('zero natural width: '+url);
   minWidth=Math.min(minWidth,im.naturalWidth);
 }
 window.done=JSON.stringify({slider_combinations:modes,charts,flagship_plates:plates,
   browser_decoded_assets:urls.size,min_natural_width:minWidth});
})().catch(e=>window.done=JSON.stringify({error:e.message}));
"""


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
    assert (evidence["slider_combinations"], evidence["charts"], evidence["flagship_plates"]) == (57, 5, 14), evidence
    assert evidence["min_natural_width"] > 0, evidence
    view.resize(375, 750)
    layout = read_when(page, """innerWidth < 500 && JSON.stringify({
      viewport: document.documentElement.clientWidth, content: document.documentElement.scrollWidth})""")
    assert layout["viewport"] == layout["content"], layout
    evaluate(page, "document.querySelector('[href=\"viewer_360.html\"]').click()")
    evidence["viewer_renderer"] = read_when(page, """document.querySelector('#hud')?.textContent.includes('FOV')
      && JSON.stringify(document.querySelector('#hud').textContent.split('  ·  ')[0])""")
    evaluate(page, """document.querySelector('[data-mode="1"]').click()""")
    assert evaluate(page, """document.querySelector('[data-mode="1"]').getAttribute('aria-pressed')==='true'""")
    page.load(QUrl.fromLocalFile(str(SITE / "interactive_showcase.html")))
    read_when(page, "document.querySelector('.open-demo') && 'true'")
    evaluate(page, "document.querySelector('[href=\"quality_certificate.html\"]').click()")
    read_when(page, """location.pathname.endsWith('/quality_certificate.html') && document.images.length>0 &&
      Array.from(document.images).every(im=>im.complete && im.naturalWidth>0) && 'true'""")
    assert not page.errors, page.errors
    assert not gate.blocked, gate.blocked
    size = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
    assert size < 24_000_000, size
    evidence.update(chromium=qWebEngineChromiumVersion(), scheme="file", console_errors=page.errors,
                    non_site_requests=gate.blocked, mobile_viewport_px=layout["viewport"], planet_mode=True,
                    certificate_decoded=True, site_bytes=size,
                    decoded_local_images=validate_page(SITE / "interactive_showcase.html", "assets"))
    assert evidence["browser_decoded_assets"] == evidence["decoded_local_images"], evidence
    dest = ROOT / "outputs/v30-homepage-merge-20261129/showcase-check.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(evidence, indent=2) + "\n", "utf8")
    print(dest.name, evidence)
    view.close()


if __name__ == "__main__":
    main()
