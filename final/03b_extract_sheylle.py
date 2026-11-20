"""
Step 3b - Sheylle's per-task features, one row per recording (tasks in config.SHEYLLE_TASKS).

Needs the WAVs from step 2 and features_sheylle.measure() filled in. Separate from step 3 so
Tara's extraction does not have to be rerun.

Usage:  python 03b_extract_sheylle.py [--test 10] [--workers 4]
Output: outputs/features/features_sheylle.csv, features_sheylle_errors.csv
"""
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).absolute().parent))
import features_sheylle as fs  # noqa: E402
from config import DATA, OUT, SHEYLLE_TASKS, SUSTAINED  # noqa: E402

warnings.filterwarnings("ignore")


def one_recording(job):
    sid, task, sex, wav_root = job
    mic = Path(wav_root) / str(sid) / f"{sid}-{task}.wav"
    egg = Path(wav_root) / str(sid) / f"{sid}-{task}-egg.wav"
    if not mic.exists():
        return None, f"{sid} {task}: no microphone WAV"
    try:
        feats = fs.measure(mic, egg if egg.exists() else None, sex, task, task in SUSTAINED)
    except Exception as e:  # one bad recording should not stop the run; it is logged
        return None, f"{sid} {task}: {e}"
    return {"session_id": sid, "utterance": task, **feats}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=str(OUT / "cohort"))
    ap.add_argument("--wav", default=str(DATA / "wav"))
    ap.add_argument("--out", default=str(OUT / "features"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", type=int, default=None, help="only N sessions")
    args = ap.parse_args()
    if fs.PLACEHOLDER:
        raise SystemExit("features_sheylle.py is still a placeholder, fill in measure() first.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sessions = pd.read_csv(Path(args.cohort) / "sessions.csv")
    if args.test:
        sessions = sessions.groupby("label").head(max(1, args.test // sessions.label.nunique()))
    jobs = [(s.session_id, t, s.sex, args.wav) for s in sessions.itertuples() for t in SHEYLLE_TASKS]
    print(f"{len(sessions)} sessions x {len(SHEYLLE_TASKS)} tasks = {len(jobs)} recordings, {args.workers} workers")

    t0, rows, errors = time.time(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (row, err) in enumerate(ex.map(one_recording, jobs, chunksize=4), 1):
            if row:
                rows.append(row)
            if err:
                errors.append(err)
            if i % 200 == 0 or i == len(jobs):
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(jobs)}  ({rate:.1f}/s, ~{(len(jobs) - i) / rate / 60:.0f} min left)")

    meta = sessions[["session_id", "speaker_id", "label"]]
    df = meta.merge(pd.DataFrame(rows), on="session_id")
    df.to_csv(out / "features_sheylle.csv", index=False)
    pd.DataFrame({"error": errors}).to_csv(out / "features_sheylle_errors.csv", index=False)
    print(f"\n{len(df)} recordings, {len(errors)} problems, {(time.time() - t0) / 60:.1f} min. Saved in {out}")


if __name__ == "__main__":
    main()
