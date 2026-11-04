"""
Which pathologies co-occur in speakers with more than one diagnosis.

SINGLE_DIAGNOSIS_ONLY in config.py drops ~14% of the cohort (159 of
1266 speakers). Before treating that as just noise, this checks
whether the drops cluster on specific pathology pairs -- if, say,
functional and hyperfunctional dysphonia overlap heavily, that's a
clinically meaningful finding in its own right (they're adjacent
diagnoses), not random multi-morbidity, and worth a line in the paper
either way.

Outputs:
    results/co_occurrence_matrix.csv   - pair counts among our 6 target pathologies
    results/co_occurrence_pairs.csv    - every observed pair, sorted by frequency
    results/co_occurrence_heatmap.png  - heatmap of the matrix

Usage:
    python -m src.co_occurrence
"""

import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sbvoicedb import Pathology, RecordingSession, SbVoiceDb

from src.config import ADULTS_ONLY, MIN_ADULT_AGE, PATHOLOGIES, RESULTS_DIR, SVD_CACHE_DIR


def build_all_pathologies_db() -> SbVoiceDb:
    """
    Unlike cohort_counts.build_metadata_only_db, this does NOT filter to
    our 6 target pathologies -- a multi-diagnosis speaker with one of
    our targets may carry a diagnosis outside the six, and that's
    exactly the kind of co-occurrence worth seeing.
    """
    session_filter = RecordingSession.speaker_age >= MIN_ADULT_AGE if ADULTS_ONLY else None
    return SbVoiceDb(
        str(SVD_CACHE_DIR),
        session_filter=session_filter,
        download_mode="off",  # metadata only, never downloads audio
    )


def main():
    db = build_all_pathologies_db()
    target_names = set(PATHOLOGIES.values())
    inv_map = {v: k for k, v in PATHOLOGIES.items()}

    pair_counts: dict[tuple[str, str], int] = {}
    multi_dx_rows = []

    for session in db.iter_sessions():
        names = sorted(p.name for p in session.pathologies)
        if len(names) < 2:
            continue

        multi_dx_rows.append(
            {
                "speaker_id": session.speaker.id,
                "sex": session.speaker.gender,
                "age": session.speaker_age,
                "diagnoses": ", ".join(names),
                "n_diagnoses": len(names),
                "involves_target": any(n in target_names for n in names),
            }
        )

        for a, b in combinations(names, 2):
            pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

    multi_dx = pd.DataFrame(multi_dx_rows)
    print(f"{len(multi_dx)} speakers with 2+ diagnoses (adults, across all SVD pathologies).")
    print(f"{multi_dx['involves_target'].sum()} of those involve at least one of our 6 target pathologies.")
    print()

    # Full pair table, sorted by frequency, for anything unexpected
    pairs_df = (
        pd.DataFrame(
            [{"pathology_a": a, "pathology_b": b, "n_speakers": n} for (a, b), n in pair_counts.items()]
        )
        .sort_values("n_speakers", ascending=False)
        .reset_index(drop=True)
    )
    pairs_out = RESULTS_DIR / "co_occurrence_pairs.csv"
    pairs_df.to_csv(pairs_out, index=False)
    print(f"All co-occurring pairs written to {pairs_out}")
    print("\nTop 15 pairs overall:")
    print(pairs_df.head(15).to_string(index=False))

    # Matrix restricted to our 6 target labels, for the heatmap --
    # the question we actually care about: do OUR diagnoses overlap
    # with each other, not with the other ~70 SVD pathologies.
    target_labels = list(PATHOLOGIES.keys())
    target_german = [PATHOLOGIES[l] for l in target_labels]
    matrix = pd.DataFrame(0, index=target_labels, columns=target_labels)

    for (a, b), n in pair_counts.items():
        if a in target_german and b in target_german:
            la, lb = inv_map[a], inv_map[b]
            matrix.loc[la, lb] += n
            matrix.loc[lb, la] += n

    matrix_out = RESULTS_DIR / "co_occurrence_matrix.csv"
    matrix.to_csv(matrix_out)
    print(f"\nCo-occurrence matrix (our 6 target pathologies only) written to {matrix_out}")
    print(matrix.to_string())

    plot_heatmap(matrix, RESULTS_DIR / "co_occurrence_heatmap.png")


def plot_heatmap(matrix: pd.DataFrame, out_path: Path):
    """
    Sequential, single-hue heatmap (magnitude = counts). Diagonal is
    masked since a pathology trivially 'co-occurs' with itself.
    """
    data = matrix.to_numpy().astype(float)
    np.fill_diagonal(data, np.nan)

    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.cm.Blues.copy()
    cmap.set_bad(color="#f2f2f2")  # masked diagonal reads as empty, not zero

    im = ax.imshow(data, cmap=cmap, vmin=0)

    labels = [l.replace("_", "\n") for l in matrix.index]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)

    # Direct labels on every non-empty, non-diagonal cell
    vmax = np.nanmax(data) if np.nanmax(data) > 0 else 1
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isnan(val) or val == 0:
                continue
            color = "white" if val > vmax * 0.6 else "#1a1a1a"
            ax.text(j, i, int(val), ha="center", va="center", fontsize=8, color=color)

    ax.set_title("Co-occurring diagnoses among our 6 target pathologies\n(speakers with 2+ listed diagnoses, adults)", fontsize=10)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Speakers", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nHeatmap written to {out_path}")


if __name__ == "__main__":
    main()
