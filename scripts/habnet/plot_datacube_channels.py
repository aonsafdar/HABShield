#!/usr/bin/env python3
"""
Publication-style figure: all input channels for one day (single time index).

Default crowded preview (build_datacube.generate_preview_image) uses
channels × days; this script uses one day × channels in a 2×5 panel grid.

Time index convention matches build_datacube: day 0 is earliest in the window,
day TIME_WINDOW_DAYS is the sample (HAB event) date.

Batch mode (--batch-land-top-right DIR) scans cubes, scores dry land fraction in the
image top-right quadrant (geographic southeast — see land_fraction_top_right_from_bathy),
dedupes by lat/lon, enforces spacing, and renders channel figures automatically.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Display names for paper (order must match saved cubes: bathymetry + TARGET_BANDS in build pipeline)
CHANNEL_LABELS = [
    "Bathymetry (m)",
    "Chl-a Aqua (mg m⁻³)",
    r"R$_{rs}$ 412 (sr⁻¹)",
    r"R$_{rs}$ 443 (sr⁻¹)",
    r"R$_{rs}$ 488 (sr⁻¹)",
    r"R$_{rs}$ 531 (sr⁻¹)",
    r"R$_{rs}$ 555 (sr⁻¹)",
    "PAR (Einstein m⁻² day⁻¹)",
    "SST (°C)",
    "Chl-a Terra (mg m⁻³)",
]

# Cmaps: bathymetry reads well as terrain; ocean vars use viridis/turbo
CHANNEL_CMAPS = [
    "terrain",
    "viridis",
    "inferno",
    "inferno",
    "inferno",
    "inferno",
    "inferno",
    "plasma",
    "coolwarm",
    "viridis",
]


def _robust_vmin_vmax(arr: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> tuple[float, float]:
    if np.ma.is_masked(arr) or isinstance(arr, np.ma.MaskedArray):
        flat = np.ma.asarray(arr, dtype=np.float64).compressed()
    else:
        flat = np.asarray(arr, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(flat, [lo, hi])
    if vmax <= vmin:
        vmin, vmax = float(np.nanmin(flat)), float(np.nanmax(flat))
        if vmax <= vmin:
            vmax = vmin + 1.0
    return vmin, vmax


def parse_cube_path(path: str) -> tuple[float, float, str] | None:
    """Extract lat, lon, yyyymmdd from filename cube_lat{X}_lon{Y}_date{Z}.npy"""
    base = os.path.basename(path)
    m = re.match(r"cube_lat([-\d.]+)_lon([-\d.]+)_date(\d{8})\.npy$", base)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2)), m.group(3)


def pick_best_time_index(datacube: np.ndarray) -> int:
    """Pick the day index with the most valid MODIS pixels (channels 1…9, values > 0)."""
    t = datacube.shape[0]
    best_i, best_score = 0, -1.0
    for i in range(t):
        modis = datacube[i, :, :, 1:]
        score = float(np.sum(modis > 0))
        if score > best_score:
            best_score, best_i = score, i
    return best_i


def land_fraction_top_right_from_bathy(
    bathy_2d: np.ndarray, *, land_elev_above: float = 0.0
) -> float:
    """Fraction of pixels classified as dry land (GEBCO elevation > threshold) in the top-right quadrant.

    Matches plotting with origin='upper': row 0 is the southern grid edge / image top,
    columns increase eastward toward the image right → top-right quadrant is geographic southeast."""
    h, w = bathy_2d.shape[:2]
    tr_y = slice(0, max(1, h // 2))
    tr_x = slice(max(1, w // 2), w)
    land = bathy_2d[tr_y, tr_x] > land_elev_above
    return float(np.mean(land))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_km = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r_km * math.asin(min(1.0, math.sqrt(a)))


def list_cube_npy_under(root: str) -> list[str]:
    """All ``cube_lat*.npy`` under a directory tree (single file paths also supported)."""
    if os.path.isfile(root):
        return [root] if root.endswith(".npy") and os.path.basename(root).startswith("cube_lat") else []
    root = os.path.abspath(root)
    top = glob.glob(os.path.join(root, "cube_lat*.npy"))
    deep = glob.glob(os.path.join(root, "**", "cube_lat*.npy"), recursive=True)
    return sorted({p for p in top + deep if os.path.isfile(p)})


def select_diverse_land_top_right_cubes(
    cube_paths: list[str],
    n_pick: int,
    *,
    dedupe_digits: int = 3,
    min_land_tr: float = 0.08,
    min_sep_km: float = 25.0,
) -> list[tuple[str, float]]:
    """Return up to ``n_pick`` cube paths maximizing land-in-top-right, deduped by rounded lat/lon, spatially spaced."""
    scored: list[tuple[float, float, float, str]] = []
    for fp in cube_paths:
        parsed = parse_cube_path(fp)
        if not parsed:
            continue
        lat, lon, _ = parsed
        try:
            mmap = np.load(fp, mmap_mode="r")[0, :, :, 0]
            frac = land_fraction_top_right_from_bathy(np.asarray(mmap))
        except (OSError, ValueError):
            continue
        if frac < min_land_tr:
            continue
        scored.append((frac, lat, lon, fp))
    scored.sort(key=lambda z: (-z[0], z[3]))

    best_per_cell: dict[tuple[float, float], tuple[float, str]] = {}
    for frac, lat, lon, fp in scored:
        key = (round(lat, dedupe_digits), round(lon, dedupe_digits))
        prev = best_per_cell.get(key)
        if prev is None or frac > prev[0]:
            best_per_cell[key] = (frac, fp)

    by_land = sorted(((f, fp) for f, fp in best_per_cell.values()), key=lambda z: (-z[0], z[1]))
    chosen: list[tuple[str, float]] = []
    chosen_coords: list[tuple[float, float]] = []

    def far_enough(lat: float, lon: float) -> bool:
        if min_sep_km <= 0:
            return True
        for plat, plon in chosen_coords:
            if _haversine_km(lat, lon, plat, plon) < min_sep_km:
                return False
        return True

    for frac, fp in by_land:
        if len(chosen) >= n_pick:
            break
        p = parse_cube_path(fp)
        if not p:
            continue
        lat, lon = p[0], p[1]
        if not far_enough(lat, lon):
            continue
        chosen.append((fp, frac))
        chosen_coords.append((lat, lon))

    return chosen


def run_batch_land_top_right(
    scan_dir: str,
    out_dir: str,
    n_pick: int,
    *,
    dpi: int = 300,
    dedupe_digits: int = 3,
    min_land_tr: float = 0.08,
    min_sep_km: float = 25.0,
    mask_modis_zero: bool = True,
) -> int:
    os.makedirs(out_dir, exist_ok=True)
    cubes = list_cube_npy_under(scan_dir)
    if not cubes:
        print(f"No cube_lat*.npy under {scan_dir}", file=sys.stderr)
        return 1

    picks = select_diverse_land_top_right_cubes(
        cubes,
        n_pick,
        dedupe_digits=dedupe_digits,
        min_land_tr=min_land_tr,
        min_sep_km=min_sep_km,
    )
    if not picks:
        print("No cubes matched land-in-top-right filters; relax --batch-min-land-tr or PATH.", file=sys.stderr)
        return 1

    print(
        f"Picked {len(picks)} locations (dry land in image top-right / geo. southeast; "
        f"deduped, spaced ≥{min_sep_km} km)"
    )
    for fp, frac_tr in picks:
        data = np.load(fp)
        ti = pick_best_time_index(data)
        parsed = parse_cube_path(fp)
        suffix = ""
        if parsed:
            lat, lon, dstr = parsed
            suffix = f" — lat {lat:.4f}°, lon {lon:.4f}°, day index {ti} (date token {dstr}); land_frac_TR≈{frac_tr:.2f}"
        else:
            suffix = f" — day index {ti}; land_frac_TR≈{frac_tr:.2f}"
        stem = os.path.splitext(os.path.basename(fp))[0]
        outp = os.path.join(out_dir, f"{stem}_channels_day{ti}_landTopRight.png")
        plot_channels_one_day(
            data,
            time_index=ti,
            out_path=outp,
            title_suffix=suffix + "\n(Image top-right = geographic southeast)",
            dpi=dpi,
            mask_modis_zero=mask_modis_zero,
        )
    return 0


def plot_channels_one_day(
    datacube: np.ndarray,
    time_index: int,
    out_path: str,
    title_suffix: str = "",
    dpi: int = 300,
    style: str = "paper",
    mask_modis_zero: bool = True,
) -> None:
    """
    datacube: (T, H, W, C)
    time_index: which day along T to visualize
    """
    if datacube.ndim != 4:
        raise ValueError(f"Expected 4D array (T,H,W,C), got shape {datacube.shape}")
    t, h, w, c = datacube.shape
    if c != len(CHANNEL_LABELS):
        raise ValueError(f"Expected C={len(CHANNEL_LABELS)}, got C={c}")
    if not 0 <= time_index < t:
        raise ValueError(f"time_index must be in [0, {t - 1}], got {time_index}")

    if style == "paper":
        plt.rcParams.update(
            {
                "font.size": 9,
                "axes.titlesize": 10,
                "axes.labelsize": 9,
                "figure.dpi": dpi,
                "savefig.dpi": dpi,
            }
        )

    fig, axes = plt.subplots(
        2,
        5,
        figsize=(11.0, 6.25),
        gridspec_kw=dict(hspace=1.08, wspace=0.3),
    )
    axes_flat = axes.ravel()
    slice_ = datacube[time_index]

    for k in range(c):
        ax = axes_flat[k]
        data = np.asarray(slice_[..., k])
        if mask_modis_zero and k > 0:
            bad = (data <= 0) | ~np.isfinite(data)
            pdata = np.ma.array(data, mask=bad)
        else:
            pdata = data
        vmin, vmax = _robust_vmin_vmax(pdata)
        cmap_name = CHANNEL_CMAPS[k]
        cmap = plt.get_cmap(cmap_name).copy()
        if k > 0 and mask_modis_zero:
            cmap.set_bad((0.82, 0.82, 0.82, 1.0))
        im = ax.imshow(pdata, cmap=cmap, aspect="equal", origin="upper", vmin=vmin, vmax=vmax)
        ax.set_title(CHANNEL_LABELS[k], fontsize=9, pad=11)
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=6)

    # Reserve headroom so suptitle + multi-line notes do not cover top-row subplot titles.

    fig.subplots_adjust(left=0.055, right=0.962, bottom=0.068, top=0.72)
    fig.suptitle(
        f"Datacube inputs (single day){title_suffix}\n"
        f"Spatial grid: {h}×{w} (~1 km cells), channels C={c}",
        fontsize=10,
        y=0.992,
        va="top",
        linespacing=1.38,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.12, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(description="Plot 10 channels for one day from a HABNet .npy datacube.")
    p.add_argument(
        "cube",
        nargs="?",
        help="Path to cube_lat*_lon*_date*.npy (omit with --random-dir to auto-pick)",
    )
    p.add_argument(
        "-o",
        "--output",
        help="Output PNG path (default: next to cube, suffix _channels_day{idx}.png)",
    )
    p.add_argument(
        "--time-index",
        type=int,
        default=-1,
        help="Day index along T (0=earliest … default -1=last / sample date).",
    )
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument(
        "--random-dir",
        metavar="DIR",
        help="Pick a random .npy under this directory (ignore cube path).",
    )
    p.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="RNG seed for --random-dir",
    )
    p.add_argument(
        "--random-time",
        action="store_true",
        help="Random time index after choosing random cube",
    )
    p.add_argument(
        "--best-day",
        action="store_true",
        help="Use the day with the most valid MODIS pixels (>0 on channels 1–9) instead of --time-index.",
    )
    p.add_argument(
        "--show-zero-as-valid",
        action="store_true",
        help="Do not mask zeros in MODIS channels (default: treat 0 as missing, show gray).",
    )
    p.add_argument(
        "--batch-land-top-right",
        metavar="SCAN_DIR",
        help="Scan directory for cubes; rank by dry land visible in image top-right; paint --batch-count figures.",
    )
    p.add_argument(
        "--batch-out-dir",
        metavar="DIR",
        help="Output directory for batch (default: SCAN_DIR/preview/land_top_right_channels).",
    )
    p.add_argument("--batch-count", type=int, default=10)
    p.add_argument(
        "--batch-min-land-tr",
        type=float,
        default=0.08,
        help="Minimum land fraction (GEBCO elev>0) in top-right quadrant to consider (default 0.08).",
    )
    p.add_argument("--batch-min-sep-km", type=float, default=25.0, help="Min distance between picks (default 25).")
    p.add_argument(
        "--batch-dedupe-digits",
        type=int,
        default=3,
        help="Lat/lon rounded to this many decimals for duplicate locations (default 3).",
    )
    args = p.parse_args()

    if args.batch_land_top_right:
        scan = args.batch_land_top_right
        out_dir = args.batch_out_dir or os.path.join(scan, "preview", "land_top_right_channels")
        return run_batch_land_top_right(
            scan,
            out_dir,
            args.batch_count,
            dpi=args.dpi,
            dedupe_digits=args.batch_dedupe_digits,
            min_land_tr=args.batch_min_land_tr,
            min_sep_km=args.batch_min_sep_km,
            mask_modis_zero=not args.show_zero_as_valid,
        )

    npy_paths: list[str] = []
    if args.random_dir:
        if args.random_seed is not None:
            random.seed(args.random_seed)
        for root, _, files in os.walk(args.random_dir):
            for f in files:
                if f.endswith(".npy") and f.startswith("cube_lat"):
                    npy_paths.append(os.path.join(root, f))
        if not npy_paths:
            print(f"No cube_lat*.npy found under {args.random_dir}", file=sys.stderr)
            return 1
        cube_path = random.choice(npy_paths)
        print(f"Random cube: {cube_path}")
    elif args.cube:
        cube_path = args.cube
    else:
        p.print_help()
        print("\nProvide a .npy path or --random-dir DIR", file=sys.stderr)
        return 1

    data = np.load(cube_path)
    t = data.shape[0]
    if args.best_day:
        ti = pick_best_time_index(data)
        print(f"Using --best-day: time_index={ti} (most MODIS coverage in this cube)")
    else:
        ti = args.time_index
        if ti < 0:
            ti = t + ti
        if not 0 <= ti < t:
            print(f"time_index out of range: need [0,{t - 1}] after resolving negatives", file=sys.stderr)
            return 1

    if args.random_time and not args.best_day:
        if args.random_seed is not None:
            random.seed(args.random_seed)
        ti = random.randrange(t)
        print(f"Random time index: {ti}")

    parsed = parse_cube_path(cube_path)
    if parsed:
        lat, lon, dstr = parsed
        title_suffix = f" — lat {lat:.4f}°, lon {lon:.4f}°, index day {ti} (date token {dstr})"
    else:
        title_suffix = f" — time index {ti}"

    if args.output:
        out_path = args.output
    else:
        base = os.path.splitext(cube_path)[0]
        out_path = f"{base}_channels_day{ti}.png"

    plot_channels_one_day(
        data,
        time_index=ti,
        out_path=out_path,
        title_suffix=title_suffix,
        dpi=args.dpi,
        mask_modis_zero=not args.show_zero_as_valid,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
