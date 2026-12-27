import sys
from pathlib import Path

# `pip install -e .` makes `import crackdet` work; this keeps a plain checkout working too.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
