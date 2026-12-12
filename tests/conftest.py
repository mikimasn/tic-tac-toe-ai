"""Make the repository's standalone scripts importable with either pytest entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
