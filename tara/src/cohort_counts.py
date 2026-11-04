"""
The most important script to run before building anything else.

Counts speakers per diagnosis x sex, flags any cell that's too small
to say anything meaningful about, and checks how many speakers carry
more than one diagnosis (which the single-diagnosis-only policy in
config.py will drop).

Uses download_mode="off" so this never triggers an audio download --
it only reads metadata already cached in the SQLite database (run
scripts/list_pathologies.py first if that cache doesn't exist yet).

Usage:
    python -m src.cohort_counts
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sbvoicedb import SbVoiceDb, Pathology, RecordingSession

from src.config import (
    PATHOLOGIES,
    INCLUDE_HEALTHY,
    ADULTS_ONLY,
    MIN_ADULT_AGE,
    SINGLE_DIAGNOSIS_ONLY,
    SVD_CACHE_DIR,
    RESULTS_DIR,
)

# Below this many speakers in a diagnosis x sex cell, SHAP rankings
# are not going to be trustworthy -- flag it rather than silently
# reporting a ranking from a handful of people.
MIN_CELL_SIZE = 15


def build_metadata_only_db() -> SbVoiceDb:
    pathology_names = list(PATHOLOGIES.values())
    session_filter = RecordingSession.speaker_age >= MIN_ADULT_AGE if ADULTS_ONLY else None

    return SbVoiceDb(
        str(SVD_CACHE_DIR),
        pathology_filter=Pathology.name.in_(pathology_names),
        include_healthy=INCLUDE_HEALTHY,
        session_filter=session_filter,
        download_mode="off",  # metadata counting only, never downloads audio
    )


def main():
    db = build_metadata_only_db()
    inv_map = {v: k for k, v in PATHOLOGIES.items()}

    rows = []
    for session in db.iter_sessions():
        speaker = session.speaker
        pathology_names = [p.name for p in session.pathologies]
        n_dx = len(pathology_names)
        primary = pathology_names[0] if n_dx else "healthy"

        rows.append(
            {
                "speaker_id": speaker.id,
                "sex": speaker.gender,
                "age": session.speaker_age,
                "n_diagnoses": n_dx,
                "diagnoses": ", ".join(pathology_names) if pathology_names else "healthy",
                "label": inv_map.get(primary, "healthy"),
            }
        )

    df = pd.DataFrame(rows).drop_duplicates(subset="speaker_id")

    multi_dx = df[df["n_diagnoses"] > 1]
    print(f"{len(df)} speakers total in the filtered cohort.")
    print(f"{len(multi_dx)} speakers have more than one listed diagnosis.")
    if SINGLE_DIAGNOSIS_ONLY:
        df = df[df["n_diagnoses"] <= 1]
        print(f"Dropping those (SINGLE_DIAGNOSIS_ONLY=True) -> {len(df)} speakers remain.")
    print()

    counts = (
        df.groupby(["label", "sex"])
        .size()
        .unstack(fill_value=0)
        .reindex(list(PATHOLOGIES.keys()) + ["healthy"])
        .fillna(0)
        .astype(int)
    )
    counts["total"] = counts.sum(axis=1)

    print("Speakers per diagnosis x sex:")
    print(counts.to_string())
    print()

    sex_cols = [c for c in counts.columns if c != "total"]
    too_small = counts[(counts[sex_cols] < MIN_CELL_SIZE).any(axis=1)]
    if len(too_small):
        print(f"WARNING: these diagnoses have at least one sex cell under "
              f"{MIN_CELL_SIZE} speakers -- per-sex SHAP rankings for them "
              f"will be noisy. Consider merging, dropping, or reporting "
              f"bootstrapped CIs instead:")
        print(too_small.to_string())
    else:
        print(f"All cells have at least {MIN_CELL_SIZE} speakers. Good to proceed.")

    out_path = RESULTS_DIR / "cohort_counts.csv"
    counts.to_csv(out_path)
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
