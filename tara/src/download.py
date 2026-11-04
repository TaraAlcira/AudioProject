"""
Fetch only the SVD subset we need: our six target pathologies plus
healthy controls, adults only, normal-pitch vowels + sentence.

sbvoicedb's default download_mode="lazy" downloads per-pathology zips
only when recordings matching the filters are actually queried, so
this does NOT pull the full 38 GB archive -- only sessions/recordings
matching the cohort below land on disk, under data/svd_cache/.

Usage:
    python -m src.download
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sbvoicedb import SbVoiceDb, Pathology, RecordingSession, Recording

from src.config import (
    PATHOLOGIES,
    INCLUDE_HEALTHY,
    RECORDING_TYPES,
    ADULTS_ONLY,
    MIN_ADULT_AGE,
    SVD_CACHE_DIR,
    assert_safe_to_download,
)


def build_db(
    download_mode: str = "lazy",
    pathology_names: list[str] | None = None,
    include_healthy: bool | None = None,
) -> SbVoiceDb:
    """
    :param pathology_names: German pathology names to include. Defaults to
        all 6 target pathologies from config.py. Pass a shorter list to pull
        part of the cohort. sbvoicedb downloads one zip per pathology, not
        per speaker, so this is the only lever for shrinking a download:
        there is no way to ask for "10 speakers" out of a pathology's zip.
    :param include_healthy: defaults to config.INCLUDE_HEALTHY. The healthy
        dataset is also one all-or-nothing zip, same caveat as above.
    """
    if pathology_names is None:
        pathology_names = list(PATHOLOGIES.values())
    if include_healthy is None:
        include_healthy = INCLUDE_HEALTHY

    session_filter = RecordingSession.speaker_age >= MIN_ADULT_AGE if ADULTS_ONLY else None

    db = SbVoiceDb(
        str(SVD_CACHE_DIR),
        pathology_filter=Pathology.name.in_(pathology_names),
        include_healthy=include_healthy,
        session_filter=session_filter,
        recording_filter=Recording.utterance.in_(RECORDING_TYPES),
        download_mode=download_mode,
    )
    return db


def main():
    assert_safe_to_download()
    db = build_db()

    total = db.get_session_count()
    print(f"Target cohort: {total} sessions matching the filters.")
    print("Downloading (only matching recordings, not the full archive)...")

    # Iterating recordings is what actually triggers the on-demand,
    # per-pathology download in sbvoicedb (download_mode="lazy").
    n_recordings = 0
    for _ in db.iter_recordings():
        n_recordings += 1

    print(f"Done. {n_recordings} recordings cached under {SVD_CACHE_DIR}")

    summary_rows = db.recording_summary()
    summary_df = pd.DataFrame([dict(r._mapping) for r in summary_rows])
    out_path = Path(__file__).resolve().parent.parent / "results" / "svd_cohort_summary.csv"
    summary_df.to_csv(out_path, index=False)
    print(f"Cohort summary written to {out_path}")


if __name__ == "__main__":
    main()
