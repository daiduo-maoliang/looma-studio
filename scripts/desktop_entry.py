from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from xiyuan_mvp import __version__


def _print_version():
    # A Windows GUI-subsystem executable has no console on double-click.
    # Preserve its CLI contract both for redirected pipes and an attached shell.
    if sys.stdout is not None:
        print(__version__, flush=True)
        return
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetStdHandle.argtypes = (wintypes.DWORD,)
        kernel.GetStdHandle.restype = wintypes.HANDLE
        kernel.WriteFile.argtypes = (wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID)
        handle = kernel.GetStdHandle(-11)
        if handle in (None, ctypes.c_void_p(-1).value):
            kernel.AttachConsole(wintypes.DWORD(-1))
            handle = kernel.GetStdHandle(-11)
        data = (__version__ + "\r\n").encode("ascii")
        if handle:
            kernel.WriteFile(handle, data, len(data), ctypes.byref(wintypes.DWORD()), None)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--self-check", action="store_true", help="Run offline studio and panorama checks")
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--self-test-ai",action="store_true")
    parser.add_argument("--acceptance-data",help="Directory containing the three packaged demonstration pairs")
    parser.add_argument("--offline",action="store_true",help="Block Python network connections during acceptance")
    parser.add_argument("--output")
    args=parser.parse_args()
    if args.version:
        _print_version()
        return 0
    args.output = args.output or ("studio-self-check.json" if args.self_check else "desktop-self-test.json")
    if args.self_check:
        def offline_guard(event, _args):
            if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
                raise RuntimeError("Network is disabled during the studio self-check")
        sys.addaudithook(offline_guard)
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
    if args.self_check:
        from xiyuan_mvp.studio_self_check import run_self_check
        run_self_check(app, window, args.output)
        return 0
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
