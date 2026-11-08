"""
Convert the cohort's recordings from .nsp/.egg (inside the zips) to 50 kHz WAV.

Only the cohort sessions and the 13 recordings (a/i/u at normal, high, low, glide + phrase),
microphone and EGG. Existing WAVs are skipped, so it can be rerun safely.

Usage:
    python final/02_convert.py                     # default WAV folder: AudioProject/data/wav
    python final/02_convert.py --wav D:\\svd_wav --workers 8
    python final/02_convert.py --limit 20          # quick test on 20 sessions

Output: <wav>/<session_id>/<session_id>-<task>.wav and <session_id>-<task>-egg.wav
Requires ffmpeg on PATH.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).absolute().parent))
from config import DATA, OUT, RECORDING_TYPES  # noqa: E402


def wav_path(wav_root, session_id, task, egg=False):
    return Path(wav_root) / str(session_id) / f"{session_id}-{task}{'-egg' if egg else ''}.wav"


def convert_one(row, wav_root):
    target = wav_path(wav_root, row.session_id, row.task, row.signal == "egg")
    if target.exists():
        return "skipped", target
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(row.zip_path) as zf, tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / Path(row.member).name
        src.write_bytes(zf.read(row.member))
        res = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src),
                              "-c:a", "pcm_s16le", str(target)], capture_output=True, text=True)
    return ("ok" if res.returncode == 0 else f"FAILED: {res.stderr.strip()[:200]}"), target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=str(OUT / "cohort"))
    ap.add_argument("--wav", default=str(DATA / "wav"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH. Install it and reopen the terminal.")

    cohort = Path(args.cohort)
    sessions = pd.read_csv(cohort / "sessions.csv")
    if args.limit:
        sessions = sessions.groupby("label").head(max(1, args.limit // sessions.label.nunique()))
    files = pd.read_csv(cohort / "inventory_files.csv")
    todo = files[files.task.isin(RECORDING_TYPES) & files.session_id.isin(sessions.session_id)]
    print(f"Converting {len(todo)} files for {todo.session_id.nunique()} sessions to {args.wav} ...")

    log = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(convert_one, r, args.wav) for r in todo.itertuples(index=False)]
        for i, f in enumerate(as_completed(futs), 1):
            status, target = f.result()
            log.append({"file": str(target), "status": status})
            if i % 500 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}")
    log = pd.DataFrame(log)
    log.to_csv(cohort / "conversion_log.csv", index=False)
    failed = log.status.str.startswith("FAILED").sum()
    print(f"Done: {(log.status == 'ok').sum()} converted, {(log.status == 'skipped').sum()} already there, "
          f"{failed} failed{' (see conversion_log.csv)' if failed else ''}.")


if __name__ == "__main__":
    main()
