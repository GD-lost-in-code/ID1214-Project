"""
Author: Geoanna M. Dahore
Date: 2026-12-30

Purpose:
The following file downloads 2022 race-session data such as lap times, results, track status
and race control data with FastF1. It then saves the unfiltered output to a CSV file under 
'raw/'.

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
import os
import fastf1
import pandas as pd
import numpy as np

YEAR = 2022
GRANDS_PRIX = ["Bahrain", "Saudi Arabia", "Spain", "France"]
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

def safe_text(value: Any, fallback: str = "") -> str:
    """Convert a value to a string, replacing invalid characters with underscores."""
    if pd.isna(value):
        return fallback
    text = str(value)
    text = re.sub(r"[^\w\s-]", "_", text)
    text = re.sub(r"[-\s]+", "_", text).strip("_")
    return text

def add_metadata(df: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    """Add event metadata without changing or filtering the source rows."""
    result = df.copy().reset_index(drop=True)
    for key, value in reversed(list(metadata.items())):
        if key in result.columns:
            result = result.drop(columns=[key])
        result.insert(0, key, value)
    return result

def classify_session_weather(raw_weather_df: pd.DataFrame) -> tuple[str, str, int, bool | None]:
    """Classify the whole session as DRY, RAIN or UNKNOWN.

    The project deliberately excludes an entire race if ANY available weather
    observation reports rainfall. If rainfall data is absent or contains no
    usable observations, the session is UNKNOWN and is not admitted to the
    modelling dataset. Raw data is saved regardless of this classification.
    """
    if raw_weather_df.empty or "Rainfall" not in raw_weather_df.columns:
        return "UNKNOWN", "No weather table or Rainfall column available.", 0, None

    rainfall = raw_weather_df["Rainfall"]
    known = rainfall.notna()
    known_count = int(known.sum())
    if known_count == 0:
        return "UNKNOWN", "No non-missing rainfall observations available.", 0, None

    rain_detected = bool(keep_boolean_true(rainfall.loc[known]).any())
    if rain_detected:
        return "RAIN", "At least one session weather observation reports rainfall.", known_count, True

    return "DRY", "No session weather observation reports rainfall.", known_count, False

def build_lap_weather_table(
    laps_object: Any,
    raw_laps_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach FastF1's representative weather sample to each lap.

    Session-level rainfall eligibility is decided separately using the full
    session weather table. This function only attaches weather features to
    laps from sessions already classified as dry.
    """
    if raw_laps_df.empty:
        return raw_laps_df.copy()

    result = raw_laps_df.reset_index(drop=True).copy()

    # Attach a representative sample for environmental features such as
    # track temperature, air temperature and wind.
    try:
        weather_by_lap = laps_object.get_weather_data()
        weather_by_lap = pd.DataFrame(weather_by_lap).reset_index(drop=True)

        if len(weather_by_lap) != len(result):
            raise ValueError(
                "Weather rows do not align with lap rows "
                f"({len(weather_by_lap)} vs {len(result)})."
            )

        weather_by_lap = weather_by_lap.drop(columns=["Time"], errors="ignore")
        result = pd.concat([result, weather_by_lap], axis=1)
    except Exception as exc:
        print(f"  Warning: could not attach representative lap weather: {exc}")

    return result

def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame in a portable CSV format."""
    df.to_csv(path, index=False)
    print(f"Saved: {path} ({len(df):,} rows)")

def keep_boolean_true(series: pd.Series) -> pd.Series:
    """Identify values that explicitly represent True."""
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

def download_one_race(gp: str) -> dict[str, Any] | None:
    """Download and extract all available data for one Grand Prix."""

    print(f"\nDownloading {YEAR} {gp} Grand Prix...")

    try:
        session = fastf1.get_session(YEAR, gp, SESSION_TYPE)

        # Load session data without full car telemetry.
        session.load(
            laps=True,
            telemetry=False,
            weather=True,
            messages=True,
        )

        metadata = {
            "Year": YEAR,
            "RequestedGrandPrix": gp,
            "EventName": session.event["EventName"],
            "SessionType": SESSION_TYPE,
        }

        # Extract raw tables.
        raw_laps = pd.DataFrame(session.laps).copy()
        raw_weather = pd.DataFrame(session.weather_data).copy()
        raw_results = pd.DataFrame(session.results).copy()

        # Extract track status and race control messages.
        raw_track_status = pd.DataFrame(
            session.track_status
        ).copy()

        raw_race_control = pd.DataFrame(
            session.race_control_messages
        ).copy()

        # Add metadata to all tables.
        raw_laps = add_metadata(raw_laps, metadata)
        raw_weather = add_metadata(raw_weather, metadata)
        raw_results = add_metadata(raw_results, metadata)
        raw_track_status = add_metadata(raw_track_status, metadata)
        raw_race_control = add_metadata(raw_race_control, metadata)

        # Classify session weather.
        weather_status, weather_reason, weather_count, rain_detected = (
            classify_session_weather(
                pd.DataFrame(session.weather_data)
            )
        )

        # Attach representative weather samples to laps.
        laps_with_weather = build_lap_weather_table(
            session.laps,
            pd.DataFrame(session.laps),
        )

        laps_with_weather = add_metadata(
            laps_with_weather,
            metadata,
        )

        print(f"  Weather classification: {weather_status}")
        print(f"  Laps downloaded: {len(raw_laps)}")

        return {
            "metadata": metadata,
            "raw_laps": raw_laps,
            "raw_weather": raw_weather,
            "raw_results": raw_results,
            "raw_track_status": raw_track_status,
            "raw_race_control": raw_race_control,
            "laps_with_weather": laps_with_weather,
            "weather_eligibility": weather_status,
            "weather_reason": weather_reason,
            "manifest": {
                **metadata,
                "WeatherEligibility": weather_status,
                "WeatherReason": weather_reason,
                "WeatherObservations": weather_count,
                "RainDetected": rain_detected,
                "LapCount": len(raw_laps),
            },
        }

    except Exception as exc:
        print(f"  ERROR downloading {gp}: {exc}")
        return None

def clean_one_race(
    race_data: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply documented, auditable filters to one race's lap table."""
    df = race_data["laps_with_weather"].copy().reset_index(drop=True)
    metadata = race_data["metadata"]
    race_name = metadata["RequestedGrandPrix"]
    report_rows: list[dict[str, Any]] = []

    def record(step: str, before: int, after: int, note: str = "") -> None:
        report_rows.append(
            {
                "Year": YEAR,
                "GrandPrix": race_name,
                "FilterStep": step,
                "RowsBefore": before,
                "RowsAfter": after,
                "RowsRemoved": before - after,
                "Note": note,
            }
        )
        print(f"  {step}: {before:,} -> {after:,} rows")

    def apply_filter(
        mask: pd.Series,
        step: str,
        note: str = "",
    ) -> None:
        nonlocal df
        before = len(df)
        # Missing values in a filter condition are treated as not passing it.
        df = df.loc[mask.fillna(False)].copy().reset_index(drop=True)
        record(step, before, len(df), note)

    if df.empty:
        record("No lap rows available", 0, 0, "FastF1 returned no lap rows.")
        return df, report_rows

    # Project rule: if any weather observation during the race session reports
    # rainfall, reject the ENTIRE session from the modelling dataset. Do not
    # retain only its dry laps. If weather status is unknown, exclude the race
    # conservatively because dry conditions cannot be verified.
    weather_eligibility = race_data.get("weather_eligibility", "UNKNOWN")
    if weather_eligibility != "DRY":
        reason = race_data.get("weather_reason", "Dry conditions could not be verified.")
        before = len(df)
        df = df.iloc[0:0].copy()
        record(
            "Exclude entire session (not confirmed dry)",
            before,
            0,
            f"Session weather status: {weather_eligibility}. {reason}",
        )
        return df, report_rows

    record(
        "Keep entire session (no rainfall detected)",
        len(df),
        len(df),
        "No session weather observation reports rainfall.",
    )

    # Convert time to seconds only in the processed copy; the raw file retains
    # the original LapTime timedelta representation.
    if "LapTime" not in df.columns:
        raise KeyError(f"{race_name}: FastF1 lap table has no LapTime column.")
    df["LapTimeSeconds"] = pd.to_timedelta(
        df["LapTime"], errors="coerce"
    ).dt.total_seconds()

    # Use the maximum lap number in the unfiltered event timing data as the
    # event-distance denominator. This keeps LapFraction consistent within
    # each race and avoids deriving it from the already-filtered subset.
    if "LapNumber" in df.columns:
        lap_numbers = pd.to_numeric(df["LapNumber"], errors="coerce")
        if "FastF1Generated" in df.columns:
            original_rows = ~keep_boolean_true(df["FastF1Generated"])
            lap_numbers = lap_numbers.loc[original_rows]
        total_event_laps = lap_numbers.max()
    else:
        total_event_laps = np.nan

    # 1. Basic required fields and positive lap time.
    required_columns = ["LapTimeSeconds", "LapNumber", "TyreLife", "Compound"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"{race_name}: missing required columns: {missing_columns}")

    valid_basic = (
        df["LapTimeSeconds"].notna()
        & (df["LapTimeSeconds"] > 0)
        & pd.to_numeric(df["LapNumber"], errors="coerce").notna()
        & pd.to_numeric(df["TyreLife"], errors="coerce").notna()
        & df["Compound"].notna()
    )
    apply_filter(
        valid_basic,
        "Required lap/tyre fields present",
        "Requires positive lap time, lap number, tyre age and compound.",
    )

    # 2. Remove rows FastF1 generated to fill incomplete session timing.
    if "FastF1Generated" in df.columns:
        apply_filter(
            ~keep_boolean_true(df["FastF1Generated"]),
            "Exclude FastF1-generated laps",
            "Keeps original timing rows only.",
        )

    # 3. Exclude laps explicitly marked deleted by race control.
    if "Deleted" in df.columns:
        apply_filter(
            ~keep_boolean_true(df["Deleted"]),
            "Exclude deleted laps",
            "Removes laps explicitly marked as deleted; unknown flags are retained.",
        )

    # 4. Keep laps passing FastF1's timing accuracy checks.
    if REQUIRE_FASTF1_ACCURATE_LAPS and "IsAccurate" in df.columns:
        apply_filter(
            keep_boolean_true(df["IsAccurate"]),
            "Keep FastF1-accurate laps",
            "Conservative quality filter; not a guarantee of perfect data.",
        )

    # 5. Keep laps whose entire lap is recorded with track status exactly '1'
    # (track clear). Exact equality is deliberate: '12', '14', etc. are not
    # uninterrupted green-flag laps.
    if "TrackStatus" in df.columns:
        track_status = df["TrackStatus"].astype("string").str.strip()
        apply_filter(
            track_status.eq("1"),
            "Keep clear-track laps only",
            "TrackStatus must equal '1' for the whole lap.",
        )
    else:
        raise KeyError(f"{race_name}: no TrackStatus column; cannot verify green flag.")

    # 6. Remove in-laps and out-laps using the official pit timing markers.
    for col in ("PitInTime", "PitOutTime"):
        if col not in df.columns:
            raise KeyError(f"{race_name}: missing {col}; cannot identify pit laps.")
    apply_filter(
        df["PitInTime"].isna() & df["PitOutTime"].isna(),
        "Exclude pit-in and pit-out laps",
        "Uses PitInTime and PitOutTime rather than lap-time thresholds.",
    )

    # 7. Rainfall is handled at session level above. If a race passed that
    # check, all of its otherwise eligible laps remain in scope regardless of
    # whether an individual lap has a representative weather row attached.

    # 8. Keep the three dry slick compounds used by the current project.
    compound = df["Compound"].astype("string").str.upper().str.strip()
    apply_filter(
        compound.isin(DRY_COMPOUNDS),
        "Keep SOFT/MEDIUM/HARD compounds",
        "Excludes INTERMEDIATE, WET, UNKNOWN and TEST_UNKNOWN.",
    )

    # Engineered features for later ML development. No statistical quick-lap
    # filtering or arbitrary upper/lower lap-time trimming is applied here.
    df["LapNumber"] = pd.to_numeric(df["LapNumber"], errors="coerce")
    df["TyreLife"] = pd.to_numeric(df["TyreLife"], errors="coerce")
    df["LapFraction"] = (
        df["LapNumber"] / total_event_laps
        if pd.notna(total_event_laps) and total_event_laps > 0
        else np.nan
    )
    df["RaceLapCount"] = total_event_laps

    return df, report_rows

def main() -> None:
    downloaded_races: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    for gp in GRANDS_PRIX:
        result = download_one_race(gp)
        if result is None:
            continue
        if "manifest" in result:
            downloaded_races.append(result)
            manifest_rows.append(result["manifest"])
        else:
            manifest_rows.append(result)

    # Consolidate and save all unfiltered FastF1 tables.
    raw_table_names = [
        "raw_laps",
        "raw_weather",
        "raw_results",
        "raw_track_status",
        "raw_race_control",
    ]
    for table_name in raw_table_names:
        frames = [r[table_name] for r in downloaded_races if not r[table_name].empty]
        if frames:
            combined = pd.concat(frames, ignore_index=True, sort=False)
        else:
            combined = pd.DataFrame()
        save_csv(combined, RAW_DIR / f"{YEAR}_{table_name}_all.csv")

    # Clean each race separately and retain an auditable filter report.
    cleaned_frames: list[pd.DataFrame] = []
    all_filter_rows: list[dict[str, Any]] = []

    for race_data in downloaded_races:
        print(f"\nFiltering {race_data['metadata']['RequestedGrandPrix']}...")
        cleaned, filter_rows = clean_one_race(race_data)
        all_filter_rows.extend(filter_rows)
        if not cleaned.empty:
            cleaned_frames.append(cleaned)

    if cleaned_frames:
        cleaned_all = pd.concat(cleaned_frames, ignore_index=True, sort=False)
    else:
        cleaned_all = pd.DataFrame()

    save_csv(
        cleaned_all,
        PROCESSED_DIR / f"f1_laps_clean_{YEAR}.csv",
    )
    save_csv(
        pd.DataFrame(all_filter_rows),
        REPORT_DIR / f"filter_report_{YEAR}.csv",
    )
    save_csv(
        pd.DataFrame(manifest_rows),
        REPORT_DIR / f"download_manifest_{YEAR}.csv",
    )

    print("\n================ PIPELINE SUMMARY ================")
    print(f"Year: {YEAR}")
    print(f"Requested race sessions: {len(GRANDS_PRIX)}")
    print(f"Loaded race sessions: {len(downloaded_races)}")
    dry_sessions = sum(r.get("weather_eligibility") == "DRY" for r in downloaded_races)
    print(f"Sessions eligible for modelling (no rainfall detected): {dry_sessions}")
    print(f"Final clean laps: {len(cleaned_all):,}")
    print(f"Raw files: {RAW_DIR}")
    print(f"Processed file: {PROCESSED_DIR / f'f1_laps_clean_{YEAR}.csv'}")
    print("===================================================")

    if cleaned_all.empty:
        raise RuntimeError(
            "No clean laps were produced. Raw files and reports have still been "
            "saved. Inspect the download manifest and filter report before "
            "changing the filters."
        )


if __name__ == "__main__":
    main()