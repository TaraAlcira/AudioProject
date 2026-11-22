"""
Step 1 - Cohort: who is in the study, which sessions are used, and the folds.

Cohort = the base batch (lib/cohort_base.csv: healthy speakers batched by age + patients)
       + patients that pass the rules below but are missing from it (ADD_MISSING_PATIENTS).
Unit = diagnostic episode (speaker_id, label); a speaker recorded under two diagnoses gives two
episodes, kept in the same fold. Fold 0 = demo hold-out, never trained on.

A session is used when it is in the metadata and the zips, has a_n audio + EGG and phrase audio,
has exactly one pathology label (the episode's) and was recorded at age >= 18.

Usage:
    python 01_cohort.py --raw "D:\\...\\Mini_Project"            # folder with the 7 zips
    python 01_cohort.py --raw <zips> --metadata <path>\\Metadata.xlsx

Outputs (results/cohort/):
    episodes.csv               one row per episode: label, sex, age, fold, demo_holdout, source
    sessions.csv               one row per session used, with its episode
    session_availability.csv   which of the 13 recordings x (audio, EGG) every session has
    inventory_files.csv        every file in the zips (used by step 2; local paths, do not push)
    cohort_summary.csv         counts per label x sex x source
"""
import argparse
import re
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from lib.config import (ADD_MISSING_PATIENTS, COHORT_BASE, CORE_FILES, LABEL_EN, MIN_AGE, N_FOLDS,
                        OUT, RECORDING_TYPES, SEED)

FILE_RE = re.compile(
    r"(?P<sid>\d+)-(?P<task>phrase|iau|[aiu]_(?:n|h|l|lhl))(?P<egg>-egg)?\.(?P<ext>nsp|egg)$", re.I)


def fix_encoding(text):
    if not isinstance(text, str):
        return text
    try:
        return text.encode("latin1").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def scan_zips(raw):
    rows, unparsed = [], []
    zips = sorted(Path(raw).glob("*.zip"))
    if not zips:
        raise SystemExit(f"No .zip files found in {raw}")
    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
                m = FILE_RE.search(name)
                if not m:
                    unparsed.append({"zip": zp.stem, "member": info.filename})
                    continue
                rows.append({"zip": zp.stem, "zip_path": str(zp), "member": info.filename,
                             "session_id": int(m["sid"]), "task": m["task"].lower(),
                             "signal": "egg" if m["egg"] else "audio"})
        print(f"  scanned {zp.name}")
    return pd.DataFrame(rows), pd.DataFrame(unparsed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with the SVD zip files")
    ap.add_argument("--metadata", default=None, help="Metadata.xlsx (default: <raw>/Metadata.xlsx)")
    ap.add_argument("--out", default=str(OUT / "cohort"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- files in the zips ------------------------------------------------
    print("Scanning zips ...")
    files, unparsed = scan_zips(args.raw)
    files = files.drop_duplicates(["session_id", "task", "signal"])     # session in two zips: one copy
    files.to_csv(out / "inventory_files.csv", index=False)
    print(f"  {len(files)} files, {files.session_id.nunique()} sessions, {len(unparsed)} unparsed")

    files["col"] = files.task + "_" + files.signal
    avail = files.pivot_table(index="session_id", columns="col", values="member",
                              aggfunc="count", fill_value=0) > 0
    for c in [f"{t}_{s}" for t in RECORDING_TYPES for s in ("audio", "egg")]:
        if c not in avail:
            avail[c] = False
    avail["n_recordings"] = avail[[f"{t}_audio" for t in RECORDING_TYPES]].sum(axis=1)
    avail["has_core"] = avail[CORE_FILES].all(axis=1)

    # ---- metadata -----------------------------------------------------------
    md = pd.read_excel(args.metadata or Path(args.raw) / "Metadata.xlsx")
    md["Pathologies"] = md["Pathologies"].map(fix_encoding).str.strip()
    md["age"] = (md["Recording Date"] - md["Date of Birth"]).dt.days / 365.25
    sess = (md.groupby("Recording ID")
              .agg(speaker_id=("Speaker ID", "first"), sex=("Sex", "first"), age=("age", "first"),
                   date=("Recording Date", "first"),
                   label_de=("Pathologies", lambda s: ";".join(sorted(set(s)))),
                   n_labels=("Pathologies", "nunique"))
              .rename_axis("session_id"))
    sess = sess.join(avail[["n_recordings", "has_core"] + sorted(c for c in avail if c.endswith(("_audio", "_egg")))],
                     how="left")
    sess["in_zips"] = sess.has_core.notna()
    sess["has_core"] = sess.has_core.astype("boolean").fillna(False).astype(bool)
    sess.reset_index().to_csv(out / "session_availability.csv", index=False)

    usable = sess[sess.in_zips & sess.has_core & (sess.n_labels == 1) & (sess.age >= MIN_AGE)
                  & sess.label_de.isin(LABEL_EN)].reset_index()
    usable["label"] = usable.label_de.map(LABEL_EN)
    usable["speaker_id"] = usable.speaker_id.astype(int)

    # ---- episodes -------------------------------------------------------------
    base = pd.read_csv(COHORT_BASE)
    base["source"] = "base_batch"
    episodes = base
    if ADD_MISSING_PATIENTS:
        n_labels = md.groupby("Speaker ID").Pathologies.nunique()
        single = set(n_labels[n_labels == 1].index)
        rule = usable[(usable.label != "healthy") & usable.speaker_id.isin(single)][["speaker_id", "label"]] \
            .drop_duplicates()
        added = rule.merge(base[["speaker_id", "label"]], how="left", indicator=True)
        added = added[added._merge == "left_only"].drop(columns="_merge").assign(source="added")
        episodes = pd.concat([base, added], ignore_index=True)
        print(f"\nBase batch: {len(base)} episodes; added patients: {len(added)}")
        print(added.label.value_counts().to_string())

    sessions = usable.merge(episodes, on=["speaker_id", "label"])
    found = sessions[["speaker_id", "label"]].drop_duplicates()
    missing = episodes.merge(found, how="left", indicator=True)
    missing = missing[missing._merge == "left_only"]
    if len(missing):
        print(f"\nWARNING: {len(missing)} episodes have no usable session (missing core files, "
              f"mixed labels or under {MIN_AGE}); they are left out:")
        print(missing.groupby(["source", "label"]).size().to_string())
        missing.drop(columns="_merge").to_csv(out / "episodes_without_usable_session.csv", index=False)

    ep = (sessions.sort_values("date").groupby(["speaker_id", "label"])
                  .agg(sex=("sex", "first"), age=("age", "first"), source=("source", "first"),
                       n_sessions=("session_id", "nunique"), first_session=("session_id", "first"))
                  .reset_index())

    # ---- folds: stratified on label x sex, grouped by speaker -----------------
    strat = ep.label + "_" + ep.sex
    strat = strat.where(strat.map(strat.value_counts()) >= N_FOLDS, "rare")
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    ep["fold"] = -1
    for k, (_, te) in enumerate(sgkf.split(ep, strat, groups=ep.speaker_id)):
        ep.loc[ep.index[te], "fold"] = k
    ep["demo_holdout"] = ep.fold == 0
    ep["age"] = ep.age.round(1)
    ep.to_csv(out / "episodes.csv", index=False)

    sessions = sessions.merge(ep[["speaker_id", "label", "fold"]], on=["speaker_id", "label"])
    keep = ["session_id", "speaker_id", "label", "label_de", "sex", "age", "date", "fold", "source",
            "n_recordings"]
    sessions[keep].sort_values("session_id").to_csv(out / "sessions.csv", index=False)

    summary = pd.crosstab([ep.label, ep.sex], [ep.source, ep.fold == 0], margins=True)
    summary.to_csv(out / "cohort_summary.csv")
    print(f"\nCohort: {len(ep)} episodes, {ep.speaker_id.nunique()} speakers, {len(sessions)} sessions "
          f"({(ep.fold == 0).sum()} episodes in the hold-out)")
    print(pd.crosstab(ep.label, [ep.sex], margins=True).to_string())
    h = ep[ep.label == "healthy"]
    print("\nHealthy speakers by age band (base batch):")
    print(pd.crosstab(pd.cut(h.age, [18, 30, 40, 50, 60, 120], right=False), h.sex).to_string())
    print(f"\nSessions with all 13 recordings: {(sessions.n_recordings == 13).mean():.0%}")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
