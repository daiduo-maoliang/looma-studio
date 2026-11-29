"""Rasterize the editable, local-only cover artwork, without synthesizing image content."""
from pathlib import Path
import os
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]


def render_cover():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-background-networking --disable-gpu")
    from PySide6.QtCore import QUrl
    from PySide6.QtTest import QTest
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication
    import shiboken6

    app = QApplication.instance() or QApplication([])
    view = QWebEngineView()
    profile = QWebEngineProfile()  # off the record
    page = QWebEnginePage(profile, view)
    view.setPage(page)
    template = ROOT / "scripts/templates/looma-cover.html"
    view.resize(1600, 520)
    view.show()
    view.setUrl(QUrl.fromLocalFile(str(template)))
    # Readiness includes *decoded* images, fonts, containment and two paints.
    script = """(async () => {
      if(window.coverReady || document.images.length !== 6) return;
      window.coverReady = 'loading';
      try {
        await Promise.all([...document.images].map(x=>x.decode())); await document.fonts.ready;
        for(const el of document.querySelectorAll('p,h1,figcaption,.mono,.credits b')){
          const r=document.createRange(); r.selectNodeContents(el); const b=r.getBoundingClientRect();
          if(b.left<0||b.top<0||b.right>1600||b.bottom>520)throw Error('Text overflow: '+el.textContent);
        }
        if(innerWidth!==1600||innerHeight!==520||document.body.scrollHeight!==520)
          throw Error('Unexpected cover dimensions');
        await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))); window.coverReady='ok'
      }catch(e){window.coverReady='Error: '+e}
    })()"""
    try:
        result = None
        deadline = monotonic() + 30
        while monotonic() < deadline:
            page.runJavaScript(script)
            values = []
            page.runJavaScript("window.coverReady", 0, values.append)
            while not values and monotonic() < deadline:
                QTest.qWait(25)
            result = values[0] if values else None
            if result not in (None, "", "loading"):
                break
            QTest.qWait(40)
        if result != "ok":
            raise RuntimeError(f"Cover failed readiness: {result!r}")
        QTest.qWait(160)
        pix = view.grab()
        dst = ROOT / "docs/assets/readme-hero-v3.png"
        if (pix.width(), pix.height()) != (1600, 520) or not pix.save(str(dst)):
            raise RuntimeError("Invalid cover framebuffer")
        if dst.stat().st_size >= 1_200_000:
            raise ValueError("Cover exceeds homepage budget")
    finally:
        view.close()
        shiboken6.delete(view)
        shiboken6.delete(profile)
        app.processEvents()


if __name__ == "__main__":
    render_cover()
