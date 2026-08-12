#!/usr/bin/env python3
"""
batch_videos.py
Run frames_to_video.py over many frame folders at once.

When you have several videos to make, running N videos concurrently beats
parallelising inside one video: each job has its own ffmpeg process, and the
serial parts (encoding, legend building, interpreter startup) overlap instead
of stacking up. Each job is given a small --workers budget so the total process
count stays near your core count.

Examples
--------
# every subfolder of ./runs/ becomes runs/<name>.mp4
python batch_videos.py ./runs/ ./out/ --jobs 4

# fixed scale across all videos -> single-pass, no scan, much faster
python batch_videos.py ./runs/ ./out/ --jobs 4 -- --vmin 240 --vmax 1300

# anything after `--` is passed straight through to frames_to_video.py
python batch_videos.py ./runs/ ./out/ -- --width 1920 --cmap turbo --fps 15
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "frames_to_video.py")


def find_frame_folders(root):
    """Folders directly under root that contain at least one low_*.csv."""
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and any(f.startswith("low_") and f.endswith(".csv")
                                    for f in os.listdir(d)):
            out.append(d)
    return out


def run_one(folder, out_dir, workers, passthrough, log_dir):
    name = os.path.basename(folder.rstrip("/\\"))
    out_mp4 = os.path.join(out_dir, name + ".mp4")
    cmd = [sys.executable, SCRIPT, folder, out_mp4,
           "--workers", str(workers)] + passthrough
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if log_dir:
        with open(os.path.join(log_dir, name + ".log"), "w") as fh:
            fh.write(" ".join(cmd) + "\n\n" + res.stdout + "\n" + res.stderr)
    return name, res.returncode, dt, res.stderr.strip().splitlines()[-1:] or [""]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="folder containing one subfolder per video")
    p.add_argument("out_dir", nargs="?", default="videos_out")
    p.add_argument("--jobs", type=int, default=None,
                   help="videos to encode concurrently (default: cores/2)")
    p.add_argument("--workers-per-job", type=int, default=2,
                   help="fusing processes inside each video (default 2)")
    p.add_argument("--logs", action="store_true",
                   help="write per-video logs next to the outputs")
    p.epilog = "Anything after `--` is forwarded to frames_to_video.py"
    # Split on the first `--` ourselves: argparse.REMAINDER would otherwise
    # swallow this script's own flags too.
    argv = sys.argv[1:]
    if "--" in argv:
        cut = argv.index("--")
        argv, passthrough = argv[:cut], argv[cut + 1:]
    else:
        passthrough = []
    args = p.parse_args(argv)

    cores = os.cpu_count() or 4
    jobs = args.jobs or max(1, cores // 4)      # cores//4 physical-ish pairs
    folders = find_frame_folders(args.root)
    if not folders:
        sys.exit(f"No subfolders with low_*.csv found under {args.root}")

    os.makedirs(args.out_dir, exist_ok=True)
    log_dir = args.out_dir if args.logs else None

    total_procs = jobs * args.workers_per_job
    print(f"{len(folders)} videos | {jobs} concurrent jobs x "
          f"{args.workers_per_job} workers = {total_procs} processes "
          f"({cores} logical CPUs)")
    if total_procs > cores:
        print("  note: oversubscribed; lower --jobs or --workers-per-job")

    t0 = time.perf_counter()
    done = failed = 0
    with ThreadPoolExecutor(max_workers=jobs) as ex:   # threads just wait on subprocesses
        futs = [ex.submit(run_one, f, args.out_dir, args.workers_per_job,
                          passthrough, log_dir) for f in folders]
        for fut in futs:
            name, rc, dt, tail = fut.result()
            done += 1
            if rc == 0:
                print(f"[{done}/{len(folders)}] OK   {name}  ({dt:.1f}s)")
            else:
                failed += 1
                print(f"[{done}/{len(folders)}] FAIL {name}  ({dt:.1f}s)  {tail[0]}")

    print(f"\nFinished {len(folders)} videos in {time.perf_counter() - t0:.1f}s "
          f"({failed} failed) -> {args.out_dir}")


if __name__ == "__main__":
    main()
