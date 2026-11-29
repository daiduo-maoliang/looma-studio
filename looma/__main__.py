"""Canonical launcher for both console scripts and `python -m looma`."""
import os
import sys

from . import __version__


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args == ["--version"]:
        print(f"Looma Studio {__version__}")
        return 0
    if args[:1] == ["serve"]:
        # Set before importing OpenCV, just like the legacy module launcher.
        os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
    from xiyuan_mvp.cli import main as run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
