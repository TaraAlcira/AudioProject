"""
Builds results/features_subset1.csv: the five larger pathologies plus an
age and sex matched sample of healthy speakers. Spasmodic dysphonia is
excluded as too small for per-sex analysis.

N_HEALTHY limits only how many healthy speakers are processed. sbvoicedb
downloads the healthy zip whole regardless, so the remainder stays cached.

Run with SVD_CACHE_DIR_OVERRIDE pointed at the external drive:

    export SVD_CACHE_DIR_OVERRIDE=/Volumes/PRO-G40/svd_cache
    python scripts/download_subset1.py

config.assert_safe_to_download() runs first and refuses to proceed
without it.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbvoicedb import Recording, RecordingSession, SbVoiceDb

from src.cohort_selection import select_session_ids
from src.config import (
    ADULTS_ONLY,
    MIN_ADULT_AGE,
    PATHOLOGIES,
    RECORDING_TYPES,
    SVD_CACHE_DIR,
    assert_safe_to_download,
)
from src.features import extract_all

EXCLUDED = "spasmodic_dysphonia"
DISEASE_NAMES = [v for k, v in PATHOLOGIES.items() if k != EXCLUDED]
# 200 lands close to recording-count parity with the largest disease
# class, recurrent laryngeal paralysis. A run at 300 lifted healthy
# recall but suppressed every other class, since healthy then
# outnumbered paralysis by roughly 1.5x and class_weight="balanced" did
# not offset that. Age matching is unaffected by the choice: the scarce
# 40+ buckets saturate at any N_HEALTHY, only the <30 and 30-39 padding
# shrinks. select_session_ids reports the achieved allocation per bucket.
N_HEALTHY = 200


def log(msg: str) -> None:
    """Timestamped, flushed print so nothing gets stuck in a buffer."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    log("STEP 0/4 -- Checking the download target isn't the laptop's own disk.")
    assert_safe_to_download()
    log("STEP 0/4 done.")

    log("STEP 1/4 -- Selecting which sessions to pull (metadata only, no download yet).")
    log(f"  Diseases: {', '.join(DISEASE_NAMES)}")
    log(f"  Healthy: age+sex-matched sample of up to {N_HEALTHY}")

    session_ids = select_session_ids(
        disease_names=DISEASE_NAMES,
        n_healthy=N_HEALTHY,
        healthy_stratify_by_sex=True,
        healthy_age_match=True,
    )
    log(f"STEP 1/4 done -- {len(session_ids)} sessions selected.")

    log("STEP 2/4 -- Building the database connection.")
    db = SbVoiceDb(
        str(SVD_CACHE_DIR),
        session_filter=RecordingSession.id.in_(session_ids),
        recording_filter=Recording.utterance.in_(RECORDING_TYPES),
        download_mode="lazy",
    )
    # sbvoicedb only scans disk for already-downloaded pathologies the FIRST
    # time it creates sbvoice.db. On every later run it trusts that file's
    # stale bookkeeping, and that bookkeeping only gets updated after an
    # ENTIRE download_data() run finishes with no errors. If a previous run
    # crashed partway through (network hiccup, drive I/O error), everything
    # it finished before the crash is still sitting correctly on disk, but
    # sbvoicedb doesn't know that and will redownload it anyway. Force a
    # rescan here so already-complete pathologies get skipped.
    already_have = db._mark_downloaded()
    log(f"  Rescanned cache -- already on disk, will be skipped: {already_have or 'none'}")
    if already_have:
        # _mark_downloaded() only flips the "downloaded" flag so the zip
        # doesn't get re-fetched. It does NOT index those files' recordings
        # into the SQLite recordings table -- that's a separate step that
        # normally only runs once, the very first time sbvoice.db is created.
        # Without this, iter_recordings() later would silently return zero
        # rows for every pathology that was already on disk (this bit us:
        # healthy/Rekurrensparese/Hyperfunktionelle Dysphonie vanished from
        # the output even though their files were all there).
        log(f"  Indexing already-downloaded recordings into the database: {already_have}")
        db._populate_recordings(pathology=already_have)
    log("STEP 2/4 done.")

    log("STEP 3/4 -- Downloads. Pathology zips fetch and unzip one at a "
        "time; quiet pauses of 10-30s between them are normal.")
    log("STEP 4/4 -- Extracting acoustic features (eGeMAPS + Praat). The "
        "progress bar below starts once all downloads have finished.")
    df = extract_all(db=db, out_filename="features_subset1.csv")

    log(f"ALL DONE -- {len(df)} recordings -> results/features_subset1.csv")
    log(f"Speakers covered: {df['speaker_id'].nunique()}")
    print(df.groupby(["label", "sex"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
