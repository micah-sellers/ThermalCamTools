#!/usr/bin/env python3
"""
fuse_thermal.py
Combine a low-range and a high-range thermal CSV (same scene/moment) into a
single wide-dynamic-range image, splicing in each frame where the other clips.

Logic
-----
The low-range frame is trusted everywhere except where it has SATURATED at its
top clip value; there the high-range frame (which is unclipped in the hot
direction) is substituted. Where the high-range frame is FLOORED at its bottom
clip, the low-range frame already holds the true reading, so it is used
automatically. The result is one continuous temperature field.

    combined = low                     # start from the sensitive low-range frame
    combined[low saturated] = high     # patch the hot core from the high-range frame

Examples
--------
python fuse_thermal.py csvtestlow.csv csvtesthigh.csv --show
python fuse_thermal.py low.csv high.csv --feather --cmap turbo
python fuse_thermal.py low.csv high.csv --low-ceiling 634.48 --high-floor 477.99
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _first_data_row(path, delimiter):
    """Index of the first line that is numeric grid data.

    Skips any leading metadata header (e.g. 'Units = Temperature (C)',
    'FrameNumber = 160', blank lines). A data line is one whose first
    delimiter-separated token parses as a float. Returns 0 for header-less
    files, so plain grids still load unchanged.
    """
    with open(path, "r", newline="") as fh:
        for i, line in enumerate(fh):
            s = line.strip()
            if not s:
                continue
            try:
                float(s.split(delimiter, 1)[0].strip())
                return i
            except ValueError:
                continue
    return 0


def load_grid(path, delimiter=","):
    skip = _first_data_row(path, delimiter)
    g = np.genfromtxt(path, delimiter=delimiter, skip_header=skip)
    g = np.atleast_2d(g)
    g = g[~np.all(np.isnan(g), axis=1)]
    g = g[:, ~np.all(np.isnan(g), axis=0)]
    return g


def detect_clip(grid, which, rel_tol=1e-4):
    """Return the clip level (min or max) only if it's a genuine repeated spike."""
    extreme = grid.max() if which == "ceiling" else grid.min()
    span = grid.max() - grid.min()
    tol = span * rel_tol
    hits = np.sum(np.abs(grid - extreme) <= tol)
    return extreme, hits


def fuse(low, high, low_ceiling, high_floor, feather, blend_frac):
    """Return (combined, source_mask). source_mask: 0=low, 1=high, 0.5=blended.

    A pixel is taken from the high frame only where BOTH are true:
      - the low frame has saturated at its ceiling, and
      - the high frame actually has data there (is above its own floor).
    So where high is floored -> low is kept; where low never clips (low-only
    frames, low_ceiling == inf) -> nothing is substituted and combined == low.
    """
    saturated = low >= (low_ceiling - abs(low_ceiling) * 1e-6)   # low clipped high
    high_valid = high > (high_floor + abs(high_floor) * 1e-6)    # high has real data

    combined = low.copy()
    source = np.zeros_like(low)          # 0 = from low
    use_high = saturated & high_valid    # only patch where high can actually help
    combined[use_high] = high[use_high]
    source[use_high] = 1.0               # 1 = from high

    if feather:
        # Smooth the seam inside the overlap band [t0, low_ceiling] using the
        # high frame's value as the blend coordinate (it is unclipped upward).
        t1 = low_ceiling
        t0 = low_ceiling - (low_ceiling - high_floor) * blend_frac
        band = (high > t0) & (high < t1) & (~saturated) & high_valid
        if np.any(band):
            w = np.clip((high[band] - t0) / (t1 - t0), 0.0, 1.0)
            combined[band] = (1.0 - w) * low[band] + w * high[band]
            source[band] = 0.5           # 0.5 = blended
    return combined, source


def render_annotated(grid, out_png, cmap, vmin, vmax, title, dpi=150):
    h, w = grid.shape
    fig, ax = plt.subplots(figsize=(max(4.0, w / 100), max(3.0, h / 100)))
    im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", aspect="equal", origin="upper")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(f"{w} px")
    ax.set_ylabel(f"{h} px")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("temperature")
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def render_raw(grid, out_png, cmap, vmin, vmax):
    norm = np.clip((grid - vmin) / (vmax - vmin), 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.0)
    rgba = (matplotlib.colormaps[cmap](norm) * 255).astype(np.uint8)
    plt.imsave(out_png, rgba)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("low", help="low-range CSV (sensitive/cool, saturates hot)")
    p.add_argument("high", help="high-range CSV (floored cool, resolves hot)")
    p.add_argument("--delimiter", default=",")
    p.add_argument("--cmap", default="inferno")
    p.add_argument("--vmin", type=float, default=None, help="fixed lower color bound")
    p.add_argument("--vmax", type=float, default=None, help="fixed upper color bound")
    p.add_argument("--low-ceiling", type=float, default=None,
                   help="override auto-detected low saturation value")
    p.add_argument("--high-floor", type=float, default=None,
                   help="override auto-detected high floor value")
    p.add_argument("--min-clip-pixels", type=int, default=50,
                   help="min pixels at the max for it to count as a real clip "
                        "plateau; below this the low frame is treated as un-clipped "
                        "and used as-is (default 50)")
    p.add_argument("--feather", action="store_true",
                   help="blend the seam in the overlap band instead of a hard cut")
    p.add_argument("--blend-frac", type=float, default=0.15,
                   help="fraction of the overlap span to feather over (default 0.15)")
    p.add_argument("--raw", action="store_true", help="also write a pixel-perfect PNG")
    p.add_argument("--source-map", action="store_true",
                   help="also write a map showing which frame each pixel came from")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    low = load_grid(args.low, args.delimiter)
    high = load_grid(args.high, args.delimiter)
    if low.shape != high.shape:
        raise SystemExit(f"Shape mismatch: low {low.shape} vs high {high.shape}")

    lc_auto, lc_hits = detect_clip(low, "ceiling")
    hf_auto, hf_hits = detect_clip(high, "floor")
    high_floor = args.high_floor if args.high_floor is not None else hf_auto

    # Only trust the detected ceiling if it's a genuine saturation plateau.
    # (An explicit --low-ceiling is always respected.) If the low frame never
    # really clips -- e.g. cool frames where only the low range has info -- set
    # the ceiling to +inf so nothing is flagged saturated and low is used as-is.
    if args.low_ceiling is not None:
        low_ceiling = args.low_ceiling
    elif lc_hits >= args.min_clip_pixels:
        low_ceiling = lc_auto
    else:
        low_ceiling = np.inf
        print(f"low frame not clipped (only {lc_hits} px at max {lc_auto:.4f}) "
              f"-> using low range only")

    ceil_str = "inf" if not np.isfinite(low_ceiling) else f"{low_ceiling:.4f}"
    print(f"low  saturation ceiling: {ceil_str}  ({lc_hits} px at max)")
    print(f"high floor level:        {high_floor:.4f}  ({hf_hits} px floored)")

    combined, source = fuse(low, high, low_ceiling, high_floor,
                            args.feather, args.blend_frac)

    n_high = int(np.sum(source == 1.0))
    n_blend = int(np.sum(source == 0.5))
    n_low = combined.size - n_high - n_blend
    print(f"pixels  low: {n_low}  high: {n_high}  blended: {n_blend}  "
          f"(total {combined.size})")
    print(f"combined range: {combined.min():.3f} -> {combined.max():.3f}")

    vmin = args.vmin if args.vmin is not None else float(combined.min())
    vmax = args.vmax if args.vmax is not None else float(combined.max())

    out_dir = args.output_dir or os.path.dirname(os.path.abspath(args.low))
    if args.output_dir:
        os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, "combined_thermal")

    render_annotated(combined, base + ".png", args.cmap, vmin, vmax,
                     f"Combined  {combined.shape[0]}x{combined.shape[1]}  "
                     f"[{vmin:.4g}, {vmax:.4g}]")
    outputs = [base + ".png"]

    if args.raw:
        render_raw(combined, base + "_raw.png", args.cmap, vmin, vmax)
        outputs.append(base + "_raw.png")

    if args.source_map:
        # low=dark, high=bright, blended=mid, on a simple 2-color scale
        render_raw(source, base + "_source.png", "coolwarm", 0.0, 1.0)
        outputs.append(base + "_source.png")

    # save the combined numeric grid too, so it can be re-plotted / analyzed
    np.savetxt(base + ".csv", combined, delimiter=",", fmt="%.4f")
    outputs.append(base + ".csv")

    print("wrote:", *[os.path.basename(o) for o in outputs])

    if args.show:
        for o in outputs:
            if o.endswith(".png"):
                plt.figure(); plt.imshow(plt.imread(o)); plt.axis("off")
                plt.title(os.path.basename(o)); plt.show()


if __name__ == "__main__":
    main()