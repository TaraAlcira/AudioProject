"""
Run this FIRST, before anything else.

Dumps every distinct pathology name in the SVD metadata, with speaker
and session counts per pathology, so we can check our guessed German
labels in src/config.py against what the database actually uses, and
see roughly how thin each class is before committing to a cohort.

This only touches metadata (the SQLite cache), not audio.

Usage:
    python scripts/list_pathologies.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sbvoicedb import SbVoiceDb

from src.config import SVD_CACHE_DIR


def main():
    # No pathology_filter here on purpose: we want to see every
    # pathology in the database, including names we haven't picked yet.
    # download_mode="off" so this never triggers an audio download.
    db = SbVoiceDb(str(SVD_CACHE_DIR), download_mode="off")

    rows = db.pathology_summary(order_by=[("nb_sessions", "desc")])
    df = pd.DataFrame([dict(r._mapping) for r in rows])

    out_path = Path(__file__).resolve().parent.parent / "results" / "svd_pathology_list.csv"
    df.to_csv(out_path, index=False)

    print(f"{len(df)} distinct pathology names found.")
    print(f"Full list written to {out_path}")
    print()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
