"""Sprint 1 — Dataset downloader.

The Drive link serves a ZIP archive containing candidates.jsonl.
This module downloads the ZIP (if absent), extracts it, and returns the JSONL path.
"""
import zipfile
from pathlib import Path

GDRIVE_EXPORT_URL = (
    "https://drive.google.com/uc?export=download"
    "&id=1MfD47XvVdRKBGRAyzGOxDCEf2ve96Jjo"
)
RAW_DIR = Path("data/raw")
ZIP_PATH = RAW_DIR / "candidates.csv"  # gdown saves with this name by convention
BUNDLE_ROOT = (
    RAW_DIR
    / "bundle"
    / "[PUB] India_runs_data_and_ai_challenge"
    / "India_runs_data_and_ai_challenge"
)
JSONL_PATH = BUNDLE_ROOT / "candidates.jsonl"


def download_dataset(dest: Path = ZIP_PATH) -> Path:
    """Download the Drive ZIP if not already present, then extract JSONL. Returns JSONL path."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if not dest.exists():
        import gdown
        gdown.download(GDRIVE_EXPORT_URL, str(dest), quiet=False)

    _extract_if_needed(dest)
    return JSONL_PATH


def _extract_if_needed(zip_path: Path) -> None:
    if JSONL_PATH.exists():
        return
    bundle_dir = RAW_DIR / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(bundle_dir)
