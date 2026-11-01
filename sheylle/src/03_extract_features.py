"""
Extract features: one row per speaker, one column per feature x task.

Tasks (default): a_n, a_h, a_l, a_lhl (/a/ normal, high, low, glide), i_n, u_n and phrase.
Tasks whose WAV files are missing are skipped and logged.
Column names look like  a_n__jitter_local,  phrase__cpp_voiced_mean,  a_n__egg_cq_mean

Usage (Windows example):
    python src/03_extract_features.py --out outputs --wav data/wav --test 10   # quick check
    python src/03_extract_features.py --out outputs --wav data/wav             # everything

Outputs (in --out):
    features.csv            one row per speaker (speakers_clean.csv columns + features)
    feature_errors.csv      every feature that failed, with the reason
    feature_qc.csv          % missing per feature (check this first!)
"""
import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import features_lib as fl  # noqa: E402

# steady vowels: edges trimmed, formants and H1-H2 computed (glides *_lhl are not steady)
SUSTAINED = {"a_n", "i_n", "u_n", "a_h", "a_l", "i_h", "i_l", "u_h", "u_l"}


def extract_session(row, wav_root, tasks, use_egg):
    sid, label, sex = int(row["session_id"]), row["label"], row["sex"]
    folder = Path(wav_root) / label / str(sid)
    feats, errors = {"session_id": sid}, []
    for task in tasks:
        mic = folder / f"{sid}-{task}.wav"
        if not mic.exists():
            errors.append((sid, task, "file", "missing wav"))
            continue
        sustained = task in SUSTAINED
        try:
            pr, errs = fl.praat_features(mic, sex, sustained, task)
            feats.update({f"{task}__{k}": v for k, v in pr.items()})
            errors += [(sid, task, "praat", e) for e in errs]
        except ImportError:
            errors.append((sid, task, "praat", "parselmouth not installed"))
        except Exception as e:
            errors.append((sid, task, "praat", repr(e)))
        try:
            nf = fl.np_features(mic, sex, sustained, task)
            feats.update({f"{task}__{k}": v for k, v in nf.items()})
        except Exception as e:
            errors.append((sid, task, "numpy", repr(e)))
        egg = folder / f"{sid}-{task}-egg.wav"
        if use_egg and egg.exists():
            try:
                ef = fl.egg_features(egg, mic, sex, sustained, task)
                feats.update({f"{task}__{k}": v for k, v in ef.items()})
            except Exception as e:
                errors.append((sid, task, "egg", repr(e)))
    return feats, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--wav", default="data/wav")
    ap.add_argument("--tasks", nargs="+", default=["a_n", "a_h", "a_l", "a_lhl", "i_n", "u_n", "phrase"])
    ap.add_argument("--no-egg", action="store_true", help="Skip EGG features")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--test", type=int, default=None, help="Only N sessions per label (quick check)")
    args = ap.parse_args()

    out = Path(args.out)
    spk = pd.read_csv(out / "speakers_clean.csv")
    if args.test:
        spk = spk.groupby("label", group_keys=False).head(args.test)
    print(f"Extracting features for {len(spk)} sessions, tasks={args.tasks}, "
          f"egg={'no' if args.no_egg else 'yes'}, workers={args.workers}")

    rows, errors = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(extract_session, r, args.wav, args.tasks, not args.no_egg)
                for r in spk.to_dict("records")]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                feats, errs = f.result()
                rows.append(feats)
                errors += errs
            except Exception:
                errors.append((None, None, "crash", traceback.format_exc(limit=1)))
            if i % 50 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}  ({time.time() - t0:.0f} s)")

    feats = pd.DataFrame(rows)
    df = spk.merge(feats, on="session_id", how="left")
    df.to_csv(out / "features.csv", index=False)

    err = pd.DataFrame(errors, columns=["session_id", "task", "stage", "error"])
    err.to_csv(out / "feature_errors.csv", index=False)

    fcols = [c for c in feats.columns if "__" in c]
    qc = (df[fcols].isna().mean() * 100).round(1).rename("pct_missing").sort_values(ascending=False)
    qc.to_csv(out / "feature_qc.csv")

    print(f"\nSaved {len(df)} rows x {len(fcols)} features to {out / 'features.csv'}")
    print(f"{len(err)} logged errors (see feature_errors.csv)")
    if len(err):
        print(err.groupby(["stage", "task"]).size().to_string())
    print("\nFeatures with most missing values:")
    print(qc.head(10).to_string())

    key = [c for c in ["a_n__jitter_local", "a_n__shimmer_local", "a_n__hnr_db", "a_n__cpps_praat",
                       "a_n__h1_h2_db", "a_n__egg_cq_mean", "phrase__cpp_voiced_mean",
                       "phrase__voice_breaks_n"] if c in df]
    if key:
        print("\nSanity check - median per label and sex:")
        print(df.groupby(["label", "sex"])[key].median().round(2).to_string())


if __name__ == "__main__":   # required on Windows for multiprocessing
    main()
