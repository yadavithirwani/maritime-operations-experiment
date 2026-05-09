"""
AIS Data Processor — Multi-Day & Multi-Modal
=============================================
Processes raw AIS CSV files (plain or .zst compressed) into a multi-channel map:
  Channel 0: Traffic density (ship count per cell)
  Channel 1: Average speed (SOG) per cell
  Channel 2: Speed variance per cell (high variance = mixed traffic)

Supports both 2024 format (LAT/LON/SOG) and 2025 format (latitude/longitude/sog).
Applies Gaussian smoothing to widen shipping lanes for RL usability.

Usage:
    python data_processor.py                     # Process all CSVs in data/
    python data_processor.py data/file1.csv      # Process specific file(s)
"""

import sys
import glob
import os
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# US East Coast bounding box
LAT_MIN, LAT_MAX = 35.0, 41.0
LON_MIN, LON_MAX = -76.0, -70.0
GRID_SIZE = 100
SMOOTH_SIGMA = 3  # Gaussian blur radius — widens shipping lanes


def _normalize_columns(df):
    """Normalize column names across 2024/2025 AIS formats."""
    col_map = {
        'latitude': 'LAT', 'longitude': 'LON', 'sog': 'SOG',
        'lat': 'LAT', 'lon': 'LON',
    }
    df.columns = [col_map.get(c.lower(), c.upper()) for c in df.columns]
    return df


def _read_csv_chunks(filepath, chunksize=500_000):
    """Read CSV chunks, handling both plain .csv and .csv.zst files."""
    if filepath.endswith('.zst'):
        import zstandard as zstd
        with open(filepath, 'rb') as f:
            dctx = zstd.ZstdDecompressor()
            reader = dctx.stream_reader(f)
            text_stream = io.TextIOWrapper(reader, encoding='utf-8')
            for chunk in pd.read_csv(text_stream, chunksize=chunksize):
                yield _normalize_columns(chunk)
    else:
        for chunk in pd.read_csv(filepath, chunksize=chunksize):
            yield _normalize_columns(chunk)


def process_ais_files(input_files, output_prefix="traffic"):
    """Process one or more AIS CSV files into a multi-channel map."""
    print(f"Processing {len(input_files)} file(s)...")

    # Accumulators
    density_map = np.zeros((GRID_SIZE, GRID_SIZE))
    speed_sum = np.zeros((GRID_SIZE, GRID_SIZE))
    speed_sq_sum = np.zeros((GRID_SIZE, GRID_SIZE))

    total_rows = 0
    kept_rows = 0

    for i, filepath in enumerate(input_files):
        fname = os.path.basename(filepath)
        print(f"\n  [{i+1}/{len(input_files)}] {fname}...", end=" ", flush=True)
        file_kept = 0

        for chunk in _read_csv_chunks(filepath):
            total_rows += len(chunk)

            # Filter to bounding box + moving ships
            mask = (
                (chunk['LAT'] >= LAT_MIN) & (chunk['LAT'] <= LAT_MAX) &
                (chunk['LON'] >= LON_MIN) & (chunk['LON'] <= LON_MAX) &
                (chunk['SOG'] > 0)
            )
            filtered = chunk[mask]
            kept_rows += len(filtered)
            file_kept += len(filtered)

            if len(filtered) == 0:
                continue

            # Map each point to a grid cell
            gx = np.clip(
                ((filtered['LON'].values - LON_MIN) / (LON_MAX - LON_MIN) * GRID_SIZE).astype(int),
                0, GRID_SIZE - 1
            )
            gy = np.clip(
                ((filtered['LAT'].values - LAT_MIN) / (LAT_MAX - LAT_MIN) * GRID_SIZE).astype(int),
                0, GRID_SIZE - 1
            )
            sog = filtered['SOG'].values

            # Accumulate per-cell statistics
            for x, y, s in zip(gx, gy, sog):
                density_map[x, y] += 1
                speed_sum[x, y] += s
                speed_sq_sum[x, y] += s * s

        print(f"{file_kept:,} points in region")

    print(f"\n{'='*50}")
    print(f"Total rows scanned: {total_rows:,}")
    print(f"Points in bounding box: {kept_rows:,}")

    # ── Compute derived channels ──
    nonzero = density_map > 0

    avg_speed = np.zeros_like(density_map)
    avg_speed[nonzero] = speed_sum[nonzero] / density_map[nonzero]

    speed_var = np.zeros_like(density_map)
    speed_var[nonzero] = (speed_sq_sum[nonzero] / density_map[nonzero]) - avg_speed[nonzero] ** 2
    speed_var = np.clip(speed_var, 0, None)

    # ── Normalize each channel to [0, 1] ──
    def normalize(arr):
        mx = arr.max()
        return arr / mx if mx > 0 else arr

    density_norm = normalize(density_map)
    speed_norm = normalize(avg_speed)
    variance_norm = normalize(speed_var)

    # ── Apply Gaussian smoothing ──
    density_smooth = normalize(gaussian_filter(density_norm, sigma=SMOOTH_SIGMA))
    speed_smooth = normalize(gaussian_filter(speed_norm, sigma=SMOOTH_SIGMA))
    variance_smooth = normalize(gaussian_filter(variance_norm, sigma=SMOOTH_SIGMA))

    # ── Save outputs ──
    np.save(f"{output_prefix}_density.npy", density_smooth)
    print(f"\nSaved {output_prefix}_density.npy")

    multimodal = np.stack([density_smooth, speed_smooth, variance_smooth])
    np.save(f"{output_prefix}_multimodal.npy", multimodal)
    print(f"Saved {output_prefix}_multimodal.npy  (3 channels: density, speed, variance)")

    coverage = (density_smooth > 0.01).sum() / density_smooth.size * 100
    print(f"\nDensity coverage (>0.01): {coverage:.1f}%")
    print(f"Mean density: {density_smooth.mean():.4f}")

    # ── Visualization ──
    _plot_channels(density_smooth, speed_smooth, variance_smooth, output_prefix)

    return density_smooth, multimodal


def _plot_channels(density, speed, variance, prefix):
    """Plot all three channels side by side."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("ocean", [
        "#0a1628", "#0d2847", "#1a4a6e", "#2d7d9a", "#5fb8c9", "#f0c75e", "#ff6b35"
    ])

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    channels = [
        (density, "Traffic Density\n(ship count per cell)"),
        (speed, "Average Speed\n(SOG per cell)"),
        (variance, "Speed Variance\n(mixed traffic indicator)"),
    ]
    for ax, (data, title) in zip(axes, channels):
        im = ax.imshow(data.T, origin='lower', cmap=cmap,
                       extent=[LON_MIN, LON_MAX, LAT_MIN, LAT_MAX])
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle(f"Multi-Modal AIS Features ({prefix})", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{prefix}_multimodal_plot.png", dpi=150, bbox_inches='tight')
    print(f"Saved {prefix}_multimodal_plot.png")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        files = sys.argv[1:]
    else:
        files = sorted(glob.glob("data/AIS_*.csv") + glob.glob("data/ais-*.csv.zst"))

    if not files:
        print("No AIS CSV files found. Place them in data/ or pass paths as arguments.")
        print("Download from: https://marinecadastre.gov/ais/")
        sys.exit(1)

    process_ais_files(files, output_prefix="traffic")
