"""
Inventory the SVD zip files and match them to Metadata.xlsx.

Reads the zip files WITHOUT extracting them, lists every .nsp/.egg file,
checks which sessions in the metadata are actually present (and complete),
and writes a clean, one-session-per-speaker list with cross-validation folds.

Usage (Windows example):
    python src/01_inventory.py --raw "D:\\02_School\\MSc\\03_Sem2627-3\\Audio_Processing\\Mini-Project" --out outputs

Outputs (in --out):
    inventory_files.csv        one row per file found in the zips
    unparsed_files.csv         files whose names did not match the expected pattern
    session_availability.csv   one row per session: which tasks/signals exist + metadata
    summary_per_pathology.csv  metadata vs found counts, women/men, per pathology
    speakers_clean.csv         one session per speaker, filtered, with fold numbers
"""
import argparse
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# e.g. 350-a_n.nsp, 350-a_n-egg.egg, 350-phrase.nsp, 350-iau-egg.egg
FILE_RE = re.compile(
    r"(?P<sid>\d+)-(?P<task>phrase|iau|[aiu]_(?:n|h|l|lhl))(?P<egg>-egg)?\.(?P<ext>nsp|egg)$",
    re.IGNORECASE,
)
# Tasks every session must have (audio + EGG) to enter the main analysis.
CORE_TASKS = ["a_n", "phrase"]
# Spasmodic dysphonia has too few speakers for the classifier (kept, but flagged).
EXCLUDE_FROM_CLASSIFIER = {"spasmodische dysphonie"}
MIN_AGE = 18
N_FOLDS = 5
SEED = 42


def fix_encoding(text):
    if not isinstance(text, str):
        return text
    try:
        return text.encode("latin1").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def scan_zips(raw_dir: Path):
    """List all audio/EGG files inside every zip in raw_dir."""
    rows, unparsed = [], []
    zips = sorted(raw_dir.glob("*.zip"))
    if not zips:
        raise SystemExit(f"No .zip files found in {raw_dir}")
    for zpath in zips:
        group = zpath.stem  # e.g. 'Funktionelle Dysphonie'
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                fname = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
                m = FILE_RE.search(fname)
                if not m:
                    unparsed.append({"zip": group, "member": info.filename})
                    continue
                rows.append({
                    "zip": group,
                    "zip_path": str(zpath),
                    "member": info.filename,
                    "session_id": int(m["sid"]),
                    "task": m["task"].lower(),
                    "signal": "egg" if m["egg"] else "audio",
                    "size_bytes": info.file_size,
                })
        print(f" scanned {zpath.name}")
    return pd.DataFrame(rows), pd.DataFrame(unparsed)


def load_metadata(path: Path):
    md = pd.read_excel(path)
    md["Diagnosis"] = md["Diagnosis"].map(fix_encoding)
    md["age"] = (md["Recording Date"] - md["Date of Birth"]).dt.days / 365.25
    md["Pathologies"] = md["Pathologies"].str.strip()
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Folder with the 7 zip files and Metadata.xlsx")
    ap.add_argument("--metadata", default=None, help="Path to Metadata.xlsx (default: <raw>/Metadata.xlsx)")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md_path = Path(args.metadata) if args.metadata else raw / "Metadata.xlsx"

    # 1. Files in the zips 
    files, unparsed = scan_zips(raw)
    files.to_csv(out / "inventory_files.csv", index=False)
    unparsed.to_csv(out / "unparsed_files.csv", index=False)
    print(f"  {len(files)} files, {files.session_id.nunique()} sessions, {len(unparsed)} unparsed")

    # 2. Availability per session
    files["col"] = files["task"] + "_" + files["signal"]
    avail = (files.pivot_table(index="session_id", columns="col", values="member", aggfunc="count", fill_value=0) > 0)
    avail["n_files"] = files.groupby("session_id").size()
    avail["zip_groups"] = files.groupby("session_id")["zip"].agg(lambda s: ";".join(sorted(set(s))))
    core_cols = [f"{t}_{s}" for t in CORE_TASKS for s in ("audio", "egg")]
    for c in core_cols:
        if c not in avail:
            avail[c] = False
    avail["has_core"] = avail[core_cols].all(axis=1)

    # 3. Match with metadata 
    md = load_metadata(md_path)
    # A session can have two pathology rows; collapse to one row per session.
    sess = (md.groupby("Recording ID").agg(speaker_id=("Speaker ID", "first"), sex=("Sex", "first"),
                   age=("age", "first"), date=("Recording Date", "first"),
                   pathologies=("Pathologies", lambda s: ";".join(sorted(set(s)))),
                   n_labels=("Pathologies", "nunique")).rename_axis("session_id"))
    sessions = sess.join(avail, how="outer")
    sessions["in_metadata"] = sessions["speaker_id"].notna()
    sessions["in_zips"] = sessions["n_files"].notna()
    sessions["has_core"] = sessions["has_core"].fillna(False).astype(bool)
    sessions.reset_index().to_csv(out / "session_availability.csv", index=False)

    only_zip = sessions[~sessions.in_metadata]
    if len(only_zip):
        print(f"  WARNING: {len(only_zip)} sessions in zips but not in metadata: "
              f"{list(only_zip.index[:10])}{' ...' if len(only_zip) > 10 else ''}")

    # 4. Summary per pathology (metadata label, one row per label)
    md_sess = md.drop_duplicates(["Recording ID", "Pathologies"]).merge(
        sessions[["in_zips", "has_core"]], left_on="Recording ID", right_index=True, how="left")
    md_sess[["in_zips", "has_core"]] = md_sess[["in_zips", "has_core"]].fillna(False)

    def summarise(g):
        found = g[g.in_zips]
        core = g[g.has_core]
        spk_core = core.drop_duplicates("Speaker ID")
        return pd.Series({
            "sessions_metadata": g["Recording ID"].nunique(),
            "sessions_found": found["Recording ID"].nunique(),
            "sessions_missing": g["Recording ID"].nunique() - found["Recording ID"].nunique(),
            "sessions_with_core_files": core["Recording ID"].nunique(),
            "speakers_metadata": g["Speaker ID"].nunique(),
            "speakers_with_core_files": spk_core["Speaker ID"].nunique(),
            "women": (spk_core.Sex == "w").sum(),
            "men": (spk_core.Sex == "m").sum(),
        })

    summary = md_sess.groupby("Pathologies").apply(summarise, include_groups=False)
    summary.to_csv(out / "summary_per_pathology.csv")
    print("\nPer pathology (metadata vs found in zips):")
    print(summary.to_string())

    # 5. Clean speaker list 
    labels_per_speaker = md.groupby("Speaker ID")["Pathologies"].nunique()
    single_label = labels_per_speaker[labels_per_speaker == 1].index

    cand = sessions[sessions.in_metadata & sessions.has_core & (sessions.n_labels == 1)].reset_index()
    cand = cand[cand.speaker_id.isin(single_label) & (cand.age >= MIN_AGE)]
    clean = (cand.sort_values("date").drop_duplicates("speaker_id").rename(columns={"pathologies": "label"}))
    clean["speaker_id"] = clean["speaker_id"].astype(int)
    clean["in_classifier"] =~clean.label.str.lower().isin(EXCLUDE_FROM_CLASSIFIER)

    # Folds: stratified on label x sex, one row per speaker so no leakage.
    clean["fold"] = -1
    strat = clean.label + "_" + clean.sex
    # very small strata cannot be stratified; merge them into a catch-all
    counts = strat.value_counts()
    strat = strat.where(strat.map(counts) >= N_FOLDS, "rare")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, test_idx) in enumerate(skf.split(clean, strat)):
        clean.iloc[test_idx, clean.columns.get_loc("fold")] = k
    clean["demo_holdout"] = clean.fold == 0       # never train on fold 0

    keep = ["session_id", "speaker_id", "label", "sex", "age", "date", "in_classifier", "fold", "demo_holdout", "zip_groups"]
    clean[keep].to_csv(out / "speakers_clean.csv", index=False)

    print(f"\nClean speakers (one label, adult, first complete session): {len(clean)}")
    print(pd.crosstab(clean.label, clean.sex, margins=True).to_string())

    healthy = clean[clean.label.str.lower() == "healthy"]
    bins = pd.cut(healthy.age, [18, 30, 40, 50, 60, 120], right=False)
    print("\nHealthy speakers by age band and sex (for age matching):")
    print(pd.crosstab(bins, healthy.sex).to_string())


if __name__ == "__main__":
    main()
