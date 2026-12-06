"""Resolve the working directories for this experiment."""

from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
ATTEMPT = SCRIPT_DIR.name
DATA_DIR = REPO_ROOT / "data" / ATTEMPT
RENDER_DIR = REPO_ROOT / "render" / ATTEMPT
USD_DIR = REPO_ROOT / "usd" / ATTEMPT
