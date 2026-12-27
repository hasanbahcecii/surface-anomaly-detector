"""Find cracks in large surface photos or videos. Thin wrapper around `crackdet.cli` (also installed as
`crackdet-detect` by `pip install -e .`); run `python detect.py --help` for the options."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # also works without installing

from crackdet.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
