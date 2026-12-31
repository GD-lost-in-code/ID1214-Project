"""
Author: Geoanna M. Dahore
Date: 2026-12-30
Updated Last: 2026-12-31

Purpose:
The following file retrieves and downloads 2022 race-session data such as 
lap times, results, track status and race control data with FastF1. 
It then saves the unfiltered output to a CSV file under data/raw/2022/<grand_prix>/.

Important:
- FastF1's `Session.laps` is its parsed/normalised lap table, not a byte-for-byte
  dump of the original live timing API stream.
- Full car telemetry is deliberately disabled: it is not required for the
  current model features. Lap-level speed-trap fields are still retained.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any

import re
import fastf1
import pandas as pd


YEAR = 2022
GRANDS_PRIX = ["Bahrain", "Saudi Arabia", "Spain", "France"] #keep this list short for testing; add more races as needed
SESSION_TYPE = "R"
DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

REQUIRE_FASTF1_ACCURATE_LAPS = True

PROJECT_DIR = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_DIR / "cache"
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "data" / "results"

for directory in (CACHE_DIR, RAW_DIR, PROCESSED_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

fastf1.set_log_level("WARNING")
if hasattr(fastf1.Cache, "configure"):
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
else:  # pragma: no cover - compatibility with older FastF1 releases
    fastf1.Cache.enable_cache(str(CACHE_DIR))

# ----------------------------- Helper functions -----------------------------
def safe_text(value: Any, fallback: str = "") -> str:
    """Convert a value to a string, replacing invalid characters with underscores."""
    if pd.isna(value):
        return fallback
    text = str(value)
    text = re.sub(r"[^\w\s-]", "_", text)
    text = re.sub(r"[-\s]+", "_", text).strip("_")
    return text

def parse_boolean(value: Any) -> bool | None:
    """Convert common boolean representations; return None if unrecognised."""
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None

def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame in a portable CSV format."""
    df.to_csv(path, index=False)
    print(f"Saved: {path} ({len(df):,} rows)")

# ----------------------------- Download function -----------------------------

def download_one_race(gp: str) -> dict[str, Any] | None:
    
    print(f"  Download status: {manifest['DownloadStatus']}")
    print(f"  Weather eligibility: {manifest['WeatherEligibility']}")
    return manifest


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    manifest_rows = [download_one_race(grand_prix) for grand_prix in GRANDS_PRIX]
    manifest = pd.DataFrame(manifest_rows)

    manifest_path = RESULTS_DIR / f"download_manifest_{YEAR}.csv"
    save_csv(manifest, manifest_path)

    complete = int((manifest["DownloadStatus"] == "COMPLETE").sum())
    partial = int((manifest["DownloadStatus"] == "PARTIAL").sum())
    failed = int((manifest["DownloadStatus"] == "FAILED").sum())
    dry = int((manifest["WeatherEligibility"] == "DRY").sum())
    rainy = int((manifest["WeatherEligibility"] == "RAIN").sum())
    unknown = int((manifest["WeatherEligibility"] == "UNKNOWN").sum())

    print("\n================ DOWNLOAD SUMMARY ================")
    print(f"Season: {YEAR}")
    print(f"Requested sessions: {len(GRANDS_PRIX)}")
    print(f"Complete downloads: {complete}")
    print(f"Partial downloads: {partial}")
    print(f"Failed downloads: {failed}")
    print(f"Dry sessions: {dry}")
    print(f"Rain-affected sessions: {rainy}")
    print(f"Unknown weather sessions: {unknown}")
    print(f"Raw data directory: {RAW_DIR}")
    print(f"Manifest: {manifest_path}")
    print("===================================================")


if __name__ == "__main__":
    main()