"""
 Extract only the files you need from the zips and convert them to WAV.

Uses speakers_clean.csv and inventory_files.csv from step 1, so you never unzip the full 38 GB.

Usage (Windows example):
    python src/02_extract_convert.py --out outputs --wav data/wav
    python src/02_extract_convert.py --out outputs --wav data/wav --tasks a_n i_n u_n phrase

Output layout:
    data/wav/<label>/<session_id>/<session_id>-a_n.wav
    data/wav/<label>/<session_id>/<session_id>-a_n-egg.wav
    ...
Requires ffmpeg on PATH (https://ffmpeg.org).
"""
import argparse
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

def convert_one(row, wav_root: Path, resample):
    """Extract one member from its zip to a temp file and convert to WAV."""
    suffix = "-egg" if row.signal == "egg" else ""
    target = wav_root / row.label / str(row.session_id) / f"{row.session_id}-{row.task}{suffix}.wav"
    if target.exists():
        return "skipped", target
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(row.zip_path) as zf, tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / Path(row.member).name
        src.write_bytes(zf.read(row.member))
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-c:a", "pcm_s16le"]
        if resample:
            cmd += ["-ar", str(resample)]
        cmd.append(str(target))
        res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return f"FAILED: {res.stderr.strip()[:200]}", target
    return "ok", target

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs", help="Folder with step-1 outputs")
    ap.add_argument("--wav", default="data/wav", help="Where to write WAV files")
    ap.add_argument("--tasks", nargs="+", default=["a_n", "phrase"])
    ap.add_argument("--signals", nargs="+", default=["audio", "egg"])
    ap.add_argument("--resample", type=int, default=None, help="Optional target rate, e.g. 16000. Default keeps the original 50 kHz.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="Only convert N sessions (for a quick test)")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH. Install it and reopen the terminal.")

    out = Path(args.out)
    speakers = pd.read_csv(out / "speakers_clean.csv")
    files = pd.read_csv(out / "inventory_files.csv")
    if args.limit:
        speakers = speakers.groupby("label").head(max(1, args.limit // speakers.label.nunique()))

    todo = (files[files.task.isin(args.tasks) & files.signal.isin(args.signals)].merge(speakers[["session_id", "label"]], on="session_id"))
    # a session listed in two zips: take one copy
    todo = todo.drop_duplicates(["session_id", "task", "signal"])
    print(f"Converting {len(todo)} files for {todo.session_id.nunique()} sessions ...")

    wav_root = Path(args.wav)
    log = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(convert_one, r, wav_root, args.resample): r
                   for r in todo.itertuples(index=False)}
        for i, fut in enumerate(as_completed(futures), 1):
            status, target = fut.result()
            log.append({"file": str(target), "status": status})
            if i % 100 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)}")

    log = pd.DataFrame(log)
    log.to_csv(out / "conversion_log.csv", index=False)
    failed = log[log.status.str.startswith("FAILED")]
    print(f"Done: {(log.status == 'ok').sum()} converted, "
          f"{(log.status == 'skipped').sum()} already there, {len(failed)} failed.")
    if len(failed):
        print("See conversion_log.csv for failures.")


if __name__ == "__main__":
    main()
