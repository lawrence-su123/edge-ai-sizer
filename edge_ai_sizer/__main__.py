"""Allow execution via `python3 -m edge_ai_sizer`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
