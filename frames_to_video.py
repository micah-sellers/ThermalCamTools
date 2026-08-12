#!/usr/bin/env python3
"""
frames_to_video.py  (parallel / fast edition)
Turn a folder of paired low/high thermal CSV frames into an MP4, fusing each
pair with the EXACT same logic as fuse_thermal.py (imported, not re-implemented).

Speed notes
-----------
* CSV parsing dominates the runtime. This version uses np.loadtxt (C parser,
  ~7x faster than genfromtxt) with pandas / genfromtxt fallbacks.
* Loaded grids are memoized, so a frame borrowed by its neighbour is parsed once.
* Fusing is spread over --workers processes (default: physical core count).
* Colorizing uses a 256-entry LUT instead of a per-pixel colormap call.
* If BOTH --vmin and --vmax are given, the two-pass scan is skipped entirely
  and frames stream straight to the encoder.

Folder format
-------------
Frames are CSVs named  low_<N>.csv  or  high_<N>.csv , e.g.
    low_568.csv  high_569.csv  high_570.csv  low_571.csv  ...
<N> is a single global frame counter; each capture is EITHER low- or
high-range (they are not simultaneous). The video runs from the lowest N to
the highest, and each frame is fused with the nearest opposite-range frame in
time (see --pair-mode).

Color scale is held CONSTANT across the whole video (computed globally in a
first pass) so brightness doesn't flicker frame to frame.

Examples
--------
python frames_to_video.py ./frames/ out.mp4 --fps 15
python frames_to_video.py ./frames/ out.mp4 --cmap turbo --percentile-clip 99.5
python frames_to_video.py ./frames/ out.mp4 --vmin 240 --vmax 1300 --workers 8
"""

import argparse
import functools
import multiprocessing
import os
import re
import sys
import tempfile

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse the identical merging code from the single-frame tool.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from fuse_thermal import load_grid, detect_clip, fuse, _first_data_row
except ImportError:
    sys.exit("fuse_thermal.py must be in the same folder as this script.")

FRAME_RE = re.compile(r"^(low|high)_(\d+)\.csv$", re.IGNORECASE)


# --------------------------------------------------------------------------
# Fast CSV loading (identical result to fuse_thermal.load_grid)
# --------------------------------------------------------------------------
def _clean(g):
    g = np.atleast_2d(g)
    g = g[~np.all(np.isnan(g), axis=1)]
    g = g[:, ~np.all(np.isnan(g), axis=0)]
    return g


@functools.lru_cache(maxsize=48)
def load_grid_fast(path, delimiter=","):
    """Same output as fuse_thermal.load_grid, but ~7x faster, and memoized.

    np.loadtxt (NumPy >= 1.23) is a C parser. It is strict about ragged rows
    and empty fields, so fall back to pandas and then to the original
    genfromtxt path if it complains.
    """
    skip = _first_data_row(path, delimiter)
    try:
        # float64 matches the original genfromtxt result bit-for-bit and is
        # actually faster than float32 here (no extra conversion pass).
        return _clean(np.loadtxt(path, delimiter=delimiter, skiprows=skip))
    except Exception:
        pass
    try:
        import pandas as pd
        return _clean(pd.read_csv(path, sep=delimiter, skiprows=skip,
                                  header=None, dtype=np.float64).to_numpy())
    except Exception:
        return load_grid(path, delimiter)


def discover_sequence(folder, pair_mode="nearest"):
    """Build one fused frame per capture, in numeric order.

    The frame counter is global: each number is EITHER a low- or a high-range
    capture (they are not simultaneous). So every frame is fused with a frame of
    the opposite range borrowed from a nearby moment:
        pair_mode='nearest'  -> closest opposite-range frame by |dframe|
        pair_mode='previous' -> most recent earlier opposite-range frame
                                 (falls back to nearest before the first one)

    Returns an ordered list of (frame_number, low_path, high_path, borrow),
    where borrow is None if this frame's own range, else ('low'|'high', num).
    """
    lows, highs = {}, {}
    for fn in os.listdir(folder):
        m = FRAME_RE.match(fn)
        if not m:
            continue
        kind, num = m.group(1).lower(), int(m.group(2))
        (lows if kind == "low" else highs)[num] = os.path.join(folder, fn)

    if not lows or not highs:
        sys.exit(f"Need at least one low_ and one high_ frame in {folder} "
                 f"(found {len(lows)} low, {len(highs)} high).")

    low_nums, high_nums = sorted(lows), sorted(highs)
    all_nums = sorted(set(low_nums) | set(high_nums))

    def nearest(target, cands):
        return min(cands, key=lambda m: (abs(m - target), m))  # tie -> earlier

    def previous(target, cands):
        earlier = [c for c in cands if c <= target]
        return max(earlier) if earlier else min(cands)

    pick_fn = nearest if pair_mode == "nearest" else previous

    seq = []
    for n in all_nums:
        if n in lows and n in highs:                 # both ranges at this number
            seq.append((n, lows[n], highs[n], None))
        elif n in highs:                             # high capture: borrow a low
            p = pick_fn(n, low_nums)
            seq.append((n, lows[p], highs[n], ("low", p)))
        else:                                        # low capture: borrow a high
            p = pick_fn(n, high_nums)
            seq.append((n, lows[n], highs[p], ("high", p)))
    return seq


def resolve_bounds(low, high, min_clip_pixels, low_ceiling_ovr, high_floor_ovr):
    """Mirror fuse_thermal.main()'s clip resolution, per frame."""
    lc_auto, lc_hits = detect_clip(low, "ceiling")
    hf_auto, _ = detect_clip(high, "floor")

    if low_ceiling_ovr is not None:
        low_ceiling = low_ceiling_ovr
    elif lc_hits >= min_clip_pixels:
        low_ceiling = lc_auto
    else:
        low_ceiling = np.inf  # low not genuinely clipped -> use low as-is

    high_floor = high_floor_ovr if high_floor_ovr is not None else hf_auto
    return low_ceiling, high_floor


def fuse_frame(low_path, high_path, args):
    low = load_grid_fast(low_path, args.delimiter)
    high = load_grid_fast(high_path, args.delimiter)
    if low.shape != high.shape:
        sys.exit(f"Shape mismatch: {low_path} {low.shape} vs "
                 f"{high_path} {high.shape}")
    low_ceiling, high_floor = resolve_bounds(
        low, high, args.min_clip_pixels, args.low_ceiling, args.high_floor)
    combined, _ = fuse(low, high, low_ceiling, high_floor,
                       args.feather, args.blend_frac)
    return combined


# --------------------------------------------------------------------------
# Worker-pool plumbing
# --------------------------------------------------------------------------
_W = {}          # per-worker globals (args, cache dir)


def _init_worker(args, cache_dir):
    _W["args"] = args
    _W["cache"] = cache_dir
    # keep each worker single-threaded; the parallelism comes from the pool
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")


def _fuse_task(task):
    """Fuse one frame, cache it to disk, return only its statistics.

    Returning stats rather than arrays keeps inter-process traffic tiny.
    """
    i, lp, hp = task
    args = _W["args"]
    fused = fuse_frame(lp, hp, args).astype(np.float32)
    np.save(os.path.join(_W["cache"], f"{i:06d}.npy"), fused)
    finite = fused[np.isfinite(fused)]
    if not finite.size:
        return i, None, None, None, fused.shape
    pct = (float(np.percentile(finite, args.percentile_clip))
           if args.percentile_clip is not None else None)
    return i, float(finite.min()), float(finite.max()), pct, fused.shape


def _fuse_task_return(task):
    """Single-pass variant: return the fused frame itself (no disk cache)."""
    i, lp, hp = task
    return i, fuse_frame(lp, hp, _W["args"]).astype(np.float32)


def _pool(workers, args, cache_dir):
    from concurrent.futures import ProcessPoolExecutor
    try:
        ctx = multiprocessing.get_context("fork")     # cheap on Linux
    except ValueError:
        ctx = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                               initializer=_init_worker,
                               initargs=(args, cache_dir))


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=8)
def _lut(cmap):
    """256-entry uint8 RGB lookup table.

    Matplotlib colormaps ARE 256-entry LUTs internally; passing an integer
    array indexes that table directly, so this reproduces the original
    per-pixel colormap call exactly, just far cheaper per frame.
    """
    return (matplotlib.colormaps[cmap](np.arange(256))[:, :3]
            * 255).astype(np.uint8)


def to_rgb(grid, cmap, vmin, vmax):
    """Bit-identical to the original cmap(norm) path, via a LUT.

    Matplotlib bins a float in [0, 1] as floor(x * 256), clamped to 255, so
    the index arithmetic below must use 256 (not 255) to match it.
    """
    norm = np.clip((grid - vmin) / (vmax - vmin), 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.0)
    idx = np.clip((norm * 256).astype(np.int32), 0, 255)
    return _lut(cmap)[idx]


def build_legend_panel(height, cmap, vmin, vmax, width=128, n_ticks=6, units="\u00b0C"):
    """A vertical colorbar strip (hottest at top) with tick labels, as an
    (height, width, 3) uint8 array to append to the RIGHT of each frame.
    Geometry is proportional to width/height, so it stays crisp and readable at
    any output resolution. Built once and reused (color scale is constant).
    """
    from PIL import Image, ImageDraw, ImageFont

    panel = np.zeros((height, width, 3), dtype=np.uint8)  # black background
    lw = max(1, width // 128)                             # line weight scales up
    panel[:, :lw, :] = (90, 90, 90)                       # separator from frame

    top_pad = int(height * 0.07) + 4
    bot_pad = int(height * 0.05) + 4
    bar_x0 = int(width * 0.10)
    bar_w = max(6, int(width * 0.20))
    bar_x1 = bar_x0 + bar_w
    bar_y0, bar_y1 = top_pad, height - bot_pad
    bar_h = max(1, bar_y1 - bar_y0)

    # gradient: row 0 = vmax (top), last row = vmin (bottom)
    ramp = matplotlib.colormaps[cmap](np.linspace(1.0, 0.0, bar_h))[:, :3]
    panel[bar_y0:bar_y0 + bar_h, bar_x0:bar_x1, :] = \
        (ramp[:, None, :] * 255).astype(np.uint8)

    img = Image.fromarray(panel)
    draw = ImageDraw.Draw(img)
    fs = max(11, int(height * 0.033))                     # font scales with height
    try:
        import matplotlib.font_manager as fm
        font = ImageFont.truetype(fm.findfont("DejaVu Sans"), fs)
    except Exception:
        font = ImageFont.load_default()
    white = (235, 235, 235)

    draw.rectangle([bar_x0 - lw, bar_y0 - lw, bar_x1 + lw - 1, bar_y1 + lw - 1],
                   outline=(150, 150, 150), width=lw)
    draw.text((bar_x0 - lw, max(2, bar_y0 - fs - 6)), units, fill=white, font=font)

    tick_len = max(3, int(width * 0.05))
    text_x = bar_x1 + tick_len + max(4, int(width * 0.03))
    for k in range(n_ticks):
        frac = k / (n_ticks - 1)                     # 0 = top (vmax) .. 1 = bottom
        y = int(round(bar_y0 + frac * (bar_h - 1)))
        temp = vmax - frac * (vmax - vmin)
        draw.line([(bar_x1 + lw, y), (bar_x1 + tick_len, y)], fill=white, width=lw)
        label = f"{temp:.0f}"
        bbox = draw.textbbox((0, 0), label, font=font)
        draw.text((text_x, y - (bbox[3] - bbox[1]) / 2 - bbox[1]),
                  label, fill=white, font=font)

    return np.asarray(img)


def annotate_rgb(grid, cmap, vmin, vmax, label, dpi=100):
    """Render a frame with a fixed colorbar + label; constant output size."""
    h, w = grid.shape
    fig = plt.figure(figsize=(w / dpi * 1.25, h / dpi), dpi=dpi)
    ax = fig.add_axes([0.02, 0.02, 0.78, 0.94])
    im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", aspect="equal", origin="upper")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(label, fontsize=10)
    cax = fig.add_axes([0.83, 0.05, 0.03, 0.9])
    fig.colorbar(im, cax=cax).set_label("temperature")
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb


def make_writer(args):
    import imageio.v2 as imageio
    out_params = ["-preset", args.preset]
    if args.threads:
        out_params += ["-threads", str(args.threads)]
    return imageio.get_writer(
        args.output, fps=args.fps, codec="libx264", quality=args.quality,
        pixelformat="yuv420p", macro_block_size=16, output_params=out_params)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="folder containing low_<N>.csv / high_<N>.csv")
    p.add_argument("output", nargs="?", default="thermal_video.mp4",
                   help="output .mp4 path (default thermal_video.mp4)")
    p.add_argument("--fps", type=float, default=10.0, help="frames per second")
    p.add_argument("--scale", type=int, default=1,
                   help="integer nearest-neighbor upscale factor: each source "
                        "pixel becomes an NxN block, no blur / no anti-aliasing")
    p.add_argument("--width", type=int, default=None,
                   help="target thermal-image width in px; picks the nearest "
                        "integer --scale (e.g. 1920 -> 3x for 640-wide frames)")
    p.add_argument("--pair-mode", choices=["nearest", "previous"], default="nearest",
                   help="how to borrow the opposite range for each frame: "
                        "'nearest' closest by frame number, 'previous' most recent "
                        "earlier one (default nearest)")
    p.add_argument("--cmap", default="inferno")
    p.add_argument("--delimiter", default=",")
    # parallelism / encoder speed
    p.add_argument("--workers", type=int, default=None,
                   help="processes used to fuse frames (default: physical cores; "
                        "use 1-2 if running several videos at once)")
    p.add_argument("--single-pass", action="store_true",
                   help="skip the global scan and stream frames straight to the "
                        "encoder (requires --vmin and --vmax)")
    p.add_argument("--threads", type=int, default=0,
                   help="x264 encoder threads (0 = ffmpeg default)")
    p.add_argument("--preset", default="veryfast",
                   help="x264 speed preset (ultrafast..veryslow, default veryfast)")
    # color-scale controls (global across the video)
    p.add_argument("--vmin", type=float, default=None, help="fixed lower color bound")
    p.add_argument("--vmax", type=float, default=None, help="fixed upper color bound")
    p.add_argument("--percentile-clip", type=float, default=None, metavar="P",
                   help="set vmax from the P-th percentile of each frame (max over "
                        "frames), e.g. 99.5, to ignore lone hot outliers")
    # merge controls (passed straight through to the shared fuse code)
    p.add_argument("--low-ceiling", type=float, default=None)
    p.add_argument("--high-floor", type=float, default=None)
    p.add_argument("--min-clip-pixels", type=int, default=50)
    p.add_argument("--feather", action="store_true")
    p.add_argument("--blend-frac", type=float, default=0.15)
    # rendering
    p.add_argument("--annotate", action="store_true",
                   help="burn a colorbar + frame number into each frame")
    p.add_argument("--no-legend", dest="legend", action="store_false",
                   help="disable the temperature legend appended to the right "
                        "(legend is on by default in the standard/raw path)")
    p.set_defaults(legend=True)
    p.add_argument("--legend-width", type=int, default=128,
                   help="width in px of the appended legend panel (default 128)")
    p.add_argument("--legend-ticks", type=int, default=6,
                   help="number of temperature tick labels (default 6)")
    p.add_argument("--units", default="\u00b0C",
                   help="units label shown above the legend bar (default degC)")
    p.add_argument("--quality", type=int, default=8, help="H.264 quality 1-10")
    args = p.parse_args()

    try:
        import imageio.v2  # noqa: F401  (checked early, used in make_writer)
    except ImportError:
        sys.exit("Need imageio + imageio-ffmpeg:\n"
                 "  pip install imageio imageio-ffmpeg --break-system-packages")

    if args.workers is None:
        args.workers = max(1, (os.cpu_count() or 2) // 2)   # physical cores

    pairs = discover_sequence(args.folder, args.pair_mode)
    n_borrow = sum(1 for f in pairs if f[3] is not None)
    print(f"Found {len(pairs)} frames: {pairs[0][0]} -> {pairs[-1][0]}  "
          f"({n_borrow} fused with a borrowed opposite-range frame, "
          f"mode='{args.pair_mode}')")

    single = args.single_pass or (args.vmin is not None and args.vmax is not None)
    if single and (args.vmin is None or args.vmax is None):
        sys.exit("--single-pass requires both --vmin and --vmax "
                 "(the global scale cannot be measured without the first pass).")

    tasks = [(i, lp, hp) for i, (_n, lp, hp, _b) in enumerate(pairs)]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    def setup_render(shape, vmin, vmax):
        """Resolve the upscale factor and build the (static) legend panel."""
        native_h, native_w = shape
        scale = args.scale
        if args.width:
            scale = max(1, round(args.width / native_w))
        img_w, img_h = native_w * scale, native_h * scale
        leg_w = args.legend_width * scale if (args.legend and not args.annotate) else 0
        print(f"Upscale x{scale} (nearest-neighbor): image {img_w}x{img_h}"
              f"{f' + legend {leg_w} -> {img_w + leg_w}x{img_h}' if leg_w else ''}")
        legend = (build_legend_panel(img_h, args.cmap, vmin, vmax, leg_w,
                                     args.legend_ticks, args.units)
                  if leg_w else None)
        return scale, legend

    def render(fused, n, scale, legend, vmin, vmax):
        if args.annotate:
            return annotate_rgb(fused, args.cmap, vmin, vmax, f"frame {n}")
        frame = to_rgb(fused, args.cmap, vmin, vmax)
        if scale > 1:      # block-replicate: exact pixels, no blur
            frame = frame.repeat(scale, axis=0).repeat(scale, axis=1)
        if legend is not None:
            frame = np.hstack([frame, legend])
        return frame

    # ------------------------------------------------------------------
    # Single pass: fixed scale -> fuse in parallel, encode as results arrive
    # ------------------------------------------------------------------
    if single:
        vmin, vmax = args.vmin, args.vmax
        print(f"Single pass, fixed color scale: [{vmin:.4g}, {vmax:.4g}]  "
              f"({args.workers} workers)")
        scale = legend = None
        writer = make_writer(args)
        try:
            with _pool(args.workers, args, "") as ex:
                for k, (i, fused) in enumerate(
                        ex.map(_fuse_task_return, tasks, chunksize=4)):
                    if scale is None:
                        scale, legend = setup_render(fused.shape, vmin, vmax)
                    writer.append_data(
                        render(fused, pairs[i][0], scale, legend, vmin, vmax))
                    print(f"  encoded frame {pairs[i][0]} ({k + 1}/{len(pairs)})",
                          end="\r")
            print()
        finally:
            writer.close()
        dur = len(pairs) / args.fps
        print(f"Wrote {args.output}  ({len(pairs)} frames, {args.fps} fps, "
              f"{dur:.1f}s)")
        return

    # ------------------------------------------------------------------
    # Pass 1 (parallel): fuse every frame, cache to disk, gather color scale
    # ------------------------------------------------------------------
    cache = tempfile.mkdtemp(prefix="fuse_frames_")
    gmin, gmax = np.inf, -np.inf
    pct_vals = []
    shape = None
    try:
        with _pool(args.workers, args, cache) as ex:
            for k, (i, mn, mx, pct, shp) in enumerate(
                    ex.map(_fuse_task, tasks, chunksize=4)):
                shape = shp
                if mn is not None:
                    gmin = min(gmin, mn)
                    gmax = max(gmax, mx)
                    if pct is not None:
                        pct_vals.append(pct)
                print(f"  fused frame {pairs[i][0]} ({k + 1}/{len(pairs)})",
                      end="\r")
        print()

        vmin = args.vmin if args.vmin is not None else gmin
        if args.vmax is not None:
            vmax = args.vmax
        elif args.percentile_clip is not None and pct_vals:
            vmax = max(pct_vals)
        else:
            vmax = gmax
        if vmin == vmax:
            vmax = vmin + 1.0
        print(f"Global color scale: [{vmin:.4g}, {vmax:.4g}]  "
              f"(data {gmin:.4g}..{gmax:.4g})  frame size {shape}")

        # ---- Pass 2: colorize cached frames and encode ----
        scale, legend = setup_render(shape, vmin, vmax)
        writer = make_writer(args)
        try:
            for i, (n, _, _, _) in enumerate(pairs):
                fused = np.load(os.path.join(cache, f"{i:06d}.npy"))
                writer.append_data(render(fused, n, scale, legend, vmin, vmax))
                print(f"  encoded frame {n} ({i + 1}/{len(pairs)})", end="\r")
            print()
        finally:
            writer.close()
    finally:
        for f in os.listdir(cache):
            os.remove(os.path.join(cache, f))
        os.rmdir(cache)

    dur = len(pairs) / args.fps
    print(f"Wrote {args.output}  ({len(pairs)} frames, {args.fps} fps, "
          f"{dur:.1f}s)")


if __name__ == "__main__":
    main()