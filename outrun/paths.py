"""Where recordings and downloads go: next to the code, or in your user folder for the installed game."""
import os
import sys
from pathlib import Path

INSTALLED = getattr(sys, "frozen", False)  # set by PyInstaller


def _home():
    if not INSTALLED:
        return Path(__file__).resolve().parent.parent
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Predictaboom"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "predictaboom"


HOME = _home()
