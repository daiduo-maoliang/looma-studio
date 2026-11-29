from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from xiyuan_mvp import __version__


def _attach_cli_streams():
    """A windowed EXE has no Python streams, even when the parent redirects them."""
    if os.name != "nt" or (sys.stdout is not None and sys.stderr is not None):
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetStdHandle.argtypes = (wintypes.DWORD,)
    kernel.GetStdHandle.restype = wintypes.HANDLE
    invalid = (None, ctypes.c_void_p(-1).value)
    if all(kernel.GetStdHandle(i) in invalid for i in (-11, -12)):
        kernel.AttachConsole(wintypes.DWORD(-1))
    for attr, identifier in (("stdout", -11), ("stderr", -12)):
        if getattr(sys, attr) is None:
            handle = kernel.GetStdHandle(identifier)
            stream = (open(os.devnull, "w", encoding="utf-8") if handle in invalid else
                      os.fdopen(msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY),
                                "w", encoding="utf-8", errors="replace", buffering=1))
            setattr(sys, attr, stream)


def main():
    if sys.argv[1:]:
        _attach_cli_streams()
    if sys.argv[1:2] in (["--cli"], ["serve"], ["audit"]):
        # Use the same parser and implementations as the source distribution.
        args = sys.argv[2:] if sys.argv[1] == "--cli" else sys.argv[1:]
        if args[:1] == ["serve"]:
            # Before importing OpenCV: the offline HTTP service is CPU-only.
            # Do not probe vendor OpenCL drivers in a standalone frozen process.
            os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
        from xiyuan_mvp.cli import main as stitch
        return stitch(args)
    parser=argparse.ArgumentParser()
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--self-check", action="store_true", help="Run offline studio and panorama checks")
    parser.add_argument("--desktop-preview", type=Path, help="With --self-check, save the welcome/result preview PNG")
    parser.add_argument("--settings-preview", type=Path, help="With --self-check, capture the chooser and settings")
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--self-test-ai",action="store_true")
    parser.add_argument("--acceptance-data",help="Directory containing the three packaged demonstration pairs")
    parser.add_argument("--offline",action="store_true",help="Block Python network connections during acceptance")
    parser.add_argument("--output")
    args=parser.parse_args()
    if args.version:
        # Older automation parses the legacy executable's bare numeric version.
        legacy = Path(sys.argv[0]).name.casefold() == "xiyuanstudio.exe"
        print(__version__ if legacy else f"Looma Studio {__version__}", flush=True)
        return 0
    args.output = args.output or ("studio-self-check.json" if args.self_check else "desktop-self-test.json")
    if args.self_check:
        from xiyuan_mvp.studio_self_check import main as check
        flags = ["--output", args.output]
        for flag, path in (("--desktop-preview", args.desktop_preview), ("--settings-preview", args.settings_preview)):
            if path:
                flags.extend([flag, str(path)])
        return check(flags)
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    os.environ.setdefault("OMP_NUM_THREADS","4")
    bundled=Path(getattr(sys,'_MEIPASS',Path(__file__).parent))/'model_cache'
    if bundled.is_dir():
        os.environ['TORCH_HOME']=str(bundled)
    if args.self_check or args.self_test or args.acceptance_data:
        os.environ["QT_QPA_PLATFORM"]="offscreen"
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import MainWindow
    app=QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    window=MainWindow()
    if args.acceptance_data:
        from xiyuan_mvp.acceptance import run_workflow
        run_workflow(app,window,args.acceptance_data,args.output,offline=args.offline)
        return 0
    if args.self_test:
        import cv2
        import numpy as np
        from xiyuan_mvp.pipeline import StitchPipeline
        from xiyuan_mvp.run_io import write_json
        rng=np.random.default_rng(2026)
        scene=rng.integers(0,256,(360,900,3),np.uint8)
        for i in range(20):
            cv2.circle(scene,(30+i*40,40+(i*73)%280),10,(245,245,245),-1)
        result=StitchPipeline().run(scene[:,:580],scene[:,320:])
        if args.self_test_ai:
            from xiyuan_mvp.config import load_config
            config=load_config();config['inpainting']['engine']='neural_alignment'
            result=StitchPipeline(config).run(scene[:,:580],scene[:,320:],prepared=result,use_ai=True)
        window._on_result(result)
        window._set_busy(False)
        window.show()
        app.processEvents()
        screenshot=Path(args.output).with_suffix(".png")
        window.grab().save(str(screenshot))
        write_json(args.output,{"status":"passed","version":__version__,"frozen":bool(getattr(sys,"frozen",False)),
                                "image_size":list(result.final_image.shape),"gui_tabs":window.tabs.count(),
                                "metrics":result.metrics,"screenshot":str(screenshot)})
        window.close()
        return 0
    window.show()
    return app.exec()


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback
        Path("desktop-crash.log").write_text(traceback.format_exc(),encoding="utf-8")
        if "--self-check" in sys.argv:
            raise SystemExit(1) from None  # unattended checks must never open a bootloader error dialog
        raise
