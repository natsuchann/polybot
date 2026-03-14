"""Pytest configuration — add python/ to sys.path for imports."""

import sys
from pathlib import Path

# Add project root so `from python.xxx import yyy` works
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
