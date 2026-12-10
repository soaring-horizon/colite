"""Locate the shared COLMAP workspace modules in a source checkout."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RELEASE_SCRIPTS = PROJECT_ROOT / "scripts"


def add_release_scripts():
    directory = str(RELEASE_SCRIPTS)
    if directory not in sys.path:
        sys.path.append(directory)
