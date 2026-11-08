"""
Step 3 - Features per RECORDING (one row per session x recording type)

Columns: speaker_id, session_id, sex, age, label, fold, utterance, recording_type
         + 88 eGeMAPS + Tara's 5 Praat + 5 EGG columns       
         + egg_rise_frac, egg_periodicity_med, mic_egg_agreement, egg_shape_irreg   (S physiology)

Usage:
    python final/03_extract_features.py                 # all cohort recordings
    python final/03_extract_features.py --test 10       # 10 sessions, to check it works
    python final/03_extract_features.py --workers 8

Outputs (final/outputs/features/):
    features_recordings.csv   the table above
    egg_cycles.csv            average normalised EGG cycle per session and sustained vowel (100 points)
    feature_errors.csv        missing files and failed measures
"""
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).absolute().parent))
import features_lib as fl  # noqa: E402
from config import DATA, OUT, RECORDING_TYPES, SUSTAINED  # noqa: E402

warnings.filterwarnings("ignore")


def one_recording(job):
    sid, task, sex, wav_root, use_smile, use_praat = job
    mic = Path(wav_root) / str(sid) / f"{sid}-{task}.wav"
    egg = Path(wav_root) / str(sid) / f"{sid}-{task}-egg.wav"
    row, errors, cycle = {"session_id": sid, "utterance": task}, [], None
    if not mic.exists():
        return row, [f"{sid} {task}: no microphone WAV"], None, False
    sustained = task in SUSTAINED
    if use_smile:
        try:
            row.update(fl.egemaps(mic))
        except Exception as e:
            errors.append(f"{sid} {task} egemaps: {e}")
    if use_praat:
        try:
            f, err = fl.praat_tara(mic, sex, task, sustained)
            row.update(f)
            errors += [f"{sid} {task} {x}" for x in err]
        except Exception as e:
            errors.append(f"{sid} {task} praat: {e}")
    if egg.exists():
        try:
            f, cycle = fl.egg_all(egg, mic, sex, task, sustained)
            row.update(f)
        except Exception as e:
            errors.append(f"{sid} {task} egg: {e}")
    else:
        errors.append(f"{sid} {task}: no EGG WAV")
    return row, errors, cycle, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=str(OUT / "cohort"))
    ap.add_argument("--wav", default=str(DATA / "wav"))
    ap.add_argument("--out", default=str(OUT / "features"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", type=int, default=None, help="only N sessions")
    ap.add_argument("--no-opensmile", action="store_true", help="skip eGeMAPS (testing only)")
    ap.add_argument("--no-praat", action="store_true", help="skip Praat (testing only)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sessions = pd.read_csv(Path(args.cohort) / "sessions.csv")
    if args.test:
        sessions = sessions.groupby("label").head(max(1, args.test // sessions.label.nunique()))
    jobs = [(s.session_id, t, s.sex, args.wav, not args.no_opensmile, not args.no_praat)
            for s in sessions.itertuples() for t in RECORDING_TYPES]
    print(f"{len(sessions)} sessions x {len(RECORDING_TYPES)} recordings = {len(jobs)} jobs, "
          f"{args.workers} workers")

    t0, rows, errors, cycles = time.time(), [], [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (row, err, cyc, ok) in enumerate(ex.map(one_recording, jobs, chunksize=4), 1):
            if ok:
                rows.append(row)
            errors += err
            if cyc is not None:
                cycles[(row["session_id"], row["utterance"])] = cyc
            if i % 200 == 0 or i == len(jobs):
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(jobs)}  ({rate:.1f}/s, ~{(len(jobs) - i) / rate / 60:.0f} min left)")

    feats = pd.DataFrame(rows)
    meta = sessions[["session_id", "speaker_id", "sex", "age", "label", "fold"]]
    df = meta.merge(feats, on="session_id")
    df.insert(df.columns.get_loc("utterance") + 1, "recording_type",
              np.where(df.utterance == "phrase", "sentence", "vowel"))
    df["age"] = df.age.astype(float).round(1)
    df.to_csv(out / "features_recordings.csv", index=False)

    if cycles:
        cyc = pd.DataFrame.from_dict(cycles, orient="index",
                                     columns=[f"p{i:02d}" for i in range(fl.N_POINTS)])
        cyc.index = pd.MultiIndex.from_tuples(cyc.index, names=["session_id", "utterance"])
        cyc.round(4).to_csv(out / "egg_cycles.csv")
    pd.DataFrame({"error": errors}).to_csv(out / "feature_errors.csv", index=False)

    n_feat = df.shape[1] - 8
    print(f"\n{len(df)} recordings, {n_feat} features, {len(errors)} problems "
          f"(see feature_errors.csv), {(time.time() - t0) / 60:.1f} min")
    check = ["f0_mean", "jitter_local", "hnr_mean", "cpps", "egg_cq_mean", "egg_shape_irreg",
             "mic_egg_agreement", "F0semitoneFrom27.5Hz_sma3nz_amean"]
    check = [c for c in check if c in df]
    print("\nSanity check, medians per label (a_n only):")
    print(df[df.utterance == "a_n"].groupby("label")[check].median().round(3).to_string())
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
