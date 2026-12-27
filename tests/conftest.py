import sys
from pathlib import Path

# Until v0.4 adds a pyproject.toml, make `import crackdet` work from a plain checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
