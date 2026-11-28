"""Package entry point; the legacy image-pair CLI remains the default."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
