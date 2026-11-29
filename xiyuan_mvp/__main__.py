"""Package entry point; the legacy image-pair CLI remains the default."""
import os
import sys

if __name__ == "__main__" and sys.argv[1:2] == ["serve"]:
    # Keep the browser-service process independent of installed GPU drivers.
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
