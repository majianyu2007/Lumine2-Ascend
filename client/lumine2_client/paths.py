"""Locate editable checkout settings and packaged game prompts."""

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE_ROOT.parent
# Editable installs use the checkout's configuration even from another cwd.
# A wheel installation reads user configuration from the working directory.
CLIENT_ROOT = SOURCE_ROOT if (SOURCE_ROOT / "pyproject.toml").is_file() else Path.cwd()
CONFIG_PATH = CLIENT_ROOT / "config.json"
PROMPT_ROOT = SOURCE_ROOT / "prompts"
if not PROMPT_ROOT.is_dir():
    PROMPT_ROOT = PACKAGE_ROOT / "prompts"
