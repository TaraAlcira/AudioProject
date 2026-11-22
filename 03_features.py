"""
Step 3 - Features per RECORDING (one row per session x recording type).

Three parts; each is skipped when its output already exists (use --redo to force):
  main     blocks T + P: 88 eGeMAPS + 5 Praat + 5 EGG measures + 4 EGG physiology measures
           -> features_recordings.csv, egg_cycles.csv            (the long part: Praat + EGG)
  egemaps  fills in eGeMAPS only, if features_recordings.csv exists but was made without openSMILE
  detail   block S: per-task Praat, spectral and EGG measures (lib/features_detail.py)
           -> features_detail.csv

Usage:
    python 03_features.py --test 10          # quick check on 10 sessions (writes to results/features_test/)
    python 03_features.py --workers 8        # everything that is not done yet
    python 03_features.py --part detail      # only one part
Problems (missing files, failed measures) go to feature_errors.csv / features_detail_errors.csv.
"""
import argparse
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from lib import features as fl
from lib import features_detail as fd
from lib.config import DATA, DETAIL_TASKS, OUT, RECORDING_TYPES, SUSTAINED

warnings.filterwarnings("ignore")
EGEMAPS_CHECK = "F0semitoneFrom27.5Hz_sma3nz_amean"      # one eGeMAPS column: present = eGeMAPS done
META = ["session_id", "speaker_id", "sex", "age", "label", "fold", "utterance", "recording_type"]


def require(module, pip_name):
    try:
        __import__(module)
    except ImportError:
        raise SystemExit(f"'{module}' is not installed for this Python. Run:  python -m pip install {pip_name}")


def run_parallel(fn, jobs, workers, label):
    print(f"[{label}] {len(jobs)} recordings, {workers} workers")
    t0, results = time.time(), []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(fn, jobs, chunksize=4), 1):
            results.append(r)
            if i % 500 == 0 or i == len(jobs):
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(jobs)}  ({rate:.1f}/s, ~{(len(jobs) - i) / rate / 60:.0f} min left)")
    print(f"[{label}] done in {(time.time() - t0) / 60:.1f} min")
    return results


# ----------------------------------------------------------------------------
# main: blocks T + P
# ----------------------------------------------------------------------------
def main_one(job):
    sid, task, sex, wav_root = job
    mic = Path(wav_root) / str(sid) / f"{sid}-{task}.wav"
    egg = Path(wav_root) / str(sid) / f"{sid}-{task}-egg.wav"
    row, errors, cycle = {"session_id": sid, "utterance": task}, [], None
    if not mic.exists():
        return None, [f"{sid} {task}: no microphone WAV"], None
    sustained = task in SUSTAINED
    try:
        row.update(fl.egemaps(mic))
    except Exception as e:
        errors.append(f"{sid} {task} egemaps: {e}")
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
    return row, errors, cycle


def part_main(sessions, args, out):
    require("opensmile", "opensmile")
    require("parselmouth", "praat-parselmouth")
    jobs = [(s.session_id, t, s.sex, args.wav) for s in sessions.itertuples() for t in RECORDING_TYPES]
    res = run_parallel(main_one, jobs, args.workers, "main")
    rows = [r for r, _, _ in res if r]
    errors = [e for _, err, _ in res for e in err]
    cycles = {(r["session_id"], r["utterance"]): c for r, _, c in res if r and c is not None}

    meta = sessions[["session_id", "speaker_id", "sex", "age", "label", "fold"]]
    df = meta.merge(pd.DataFrame(rows), on="session_id")
    df.insert(df.columns.get_loc("utterance") + 1, "recording_type",
              np.where(df.utterance == "phrase", "sentence", "vowel"))
    df["age"] = df.age.astype(float).round(1)
    df.to_csv(out / "features_recordings.csv", index=False)
    if cycles:
        cyc = pd.DataFrame.from_dict(cycles, orient="index", columns=[f"p{i:02d}" for i in range(fl.N_POINTS)])
        cyc.index = pd.MultiIndex.from_tuples(cyc.index, names=["session_id", "utterance"])
        cyc.round(4).to_csv(out / "egg_cycles.csv")
    pd.DataFrame({"error": errors}).to_csv(out / "feature_errors.csv", index=False)
    print(f"  {len(df)} recordings, {df.shape[1] - len(META)} features, {len(errors)} problems")
    check = [c for c in ["f0_mean", "jitter_local", "hnr_mean", "cpps", "egg_cq_mean", "egg_shape_irreg",
                         EGEMAPS_CHECK] if c in df]
    print("  Sanity check, medians per label (a_n):")
    print(df[df.utterance == "a_n"].groupby("label")[check].median().round(3).to_string())


# ----------------------------------------------------------------------------
# egemaps: repair a table made without openSMILE
# ----------------------------------------------------------------------------
def egemaps_one(job):
    sid, task, wav_root = job
    try:
        return sid, task, fl.egemaps(Path(wav_root) / str(sid) / f"{sid}-{task}.wav"), None
    except Exception as e:
        return sid, task, None, f"{sid} {task} egemaps: {e}"


def part_egemaps(args, out):
    require("opensmile", "opensmile")
    path = out / "features_recordings.csv"
    df = pd.read_csv(path)
    todo = df[df[EGEMAPS_CHECK].isna()] if EGEMAPS_CHECK in df else df
    if todo.empty:
        print("[egemaps] all recordings already have eGeMAPS")
        return
    backup = out / "features_recordings_before_egemaps.csv"
    if not backup.exists():
        shutil.copy(path, backup)
    res = run_parallel(egemaps_one, [(r.session_id, r.utterance, args.wav) for r in todo.itertuples()],
                       args.workers, "egemaps")
    new = pd.DataFrame.from_dict({(s, t): f for s, t, f, _ in res if f is not None}, orient="index")
    errors = [e for *_, e in res if e]
    if len(new):
        new.index = pd.MultiIndex.from_tuples(new.index, names=["session_id", "utterance"])
        df = df.set_index(["session_id", "utterance"])
        for c in new.columns:
            if c not in df:
                df[c] = np.nan
        df.update(new)
        df = df.reset_index()
        df = df[[c for c in META if c in df] + [c for c in df.columns if c not in META]]
        df.to_csv(path, index=False)
    ep = out / "feature_errors.csv"
    old = pd.read_csv(ep).error.astype(str) if ep.exists() else pd.Series(dtype=str)
    pd.DataFrame({"error": list(old[~old.str.contains("egemaps", case=False)]) + errors}).to_csv(ep, index=False)
    print(f"  filled {len(new)} recordings, {len(errors)} failed")


# ----------------------------------------------------------------------------
# detail: block S
# ----------------------------------------------------------------------------
def detail_one(job):
    sid, task, sex, wav_root = job
    mic = Path(wav_root) / str(sid) / f"{sid}-{task}.wav"
    egg = Path(wav_root) / str(sid) / f"{sid}-{task}-egg.wav"
    if not mic.exists():
        return None, [f"{sid} {task}: no microphone WAV"]
    feats = fd.measure(mic, egg if egg.exists() else None, sex, task, task in SUSTAINED)
    return {"session_id": sid, "utterance": task, **feats}, [f"{sid} {task} {e}" for e in fd.LAST_ERRORS]


def part_detail(sessions, args, out):
    require("parselmouth", "praat-parselmouth")
    jobs = [(s.session_id, t, s.sex, args.wav) for s in sessions.itertuples() for t in DETAIL_TASKS]
    res = run_parallel(detail_one, jobs, args.workers, "detail")
    rows = [r for r, _ in res if r]
    errors = [e for _, err in res for e in err]
    df = sessions[["session_id", "speaker_id", "label"]].merge(pd.DataFrame(rows), on="session_id")
    df.to_csv(out / "features_detail.csv", index=False)
    pd.DataFrame({"error": errors}).to_csv(out / "features_detail_errors.csv", index=False)
    print(f"  {len(df)} recordings, {len(errors)} problems")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "main", "egemaps", "detail"], default="all")
    ap.add_argument("--redo", action="store_true", help="recompute even if the output exists")
    ap.add_argument("--cohort", default=str(OUT / "cohort"))
    ap.add_argument("--wav", default=str(DATA / "wav"))
    ap.add_argument("--out", default=None, help="default results/features (results/features_test with --test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", type=int, default=None, help="only N sessions, written to results/features_test/")
    args = ap.parse_args()
    out = Path(args.out or OUT / ("features_test" if args.test else "features"))
    out.mkdir(parents=True, exist_ok=True)

    sessions = pd.read_csv(Path(args.cohort) / "sessions.csv")
    if args.test:
        sessions = sessions.groupby("label").head(max(1, args.test // sessions.label.nunique()))
    main_done = (out / "features_recordings.csv").exists()

    if args.part in ("all", "main"):
        if main_done and not args.redo:
            print("[main] features_recordings.csv exists, skipped (use --redo to recompute)")
        else:
            part_main(sessions, args, out)
    if args.part in ("all", "egemaps"):
        if (out / "features_recordings.csv").exists():
            part_egemaps(args, out)
    if args.part in ("all", "detail"):
        if (out / "features_detail.csv").exists() and not args.redo:
            print("[detail] features_detail.csv exists, skipped (use --redo to recompute)")
        else:
            part_detail(sessions, args, out)
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
