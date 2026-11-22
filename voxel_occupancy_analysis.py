
#!/usr/bin/env python3

import os
import glob
import argparse
import csv

import numpy as np
import torch
import matplotlib.pyplot as plt

#import __init__

from openpoints.utils import EasyConfig
from openpoints.dataset.data_util import voxelize


def plot_combined_occupancy_histogram(dataset_results, output_dir):
    """
    Compare the normalized voxel-occupancy distributions of all datasets
    in one plot. Each frame contributes equally; each curve is the
    median frame histogram. A common set of logarithmic bins is used.
    """
    os.makedirs(output_dir, exist_ok=True)

    normalized_by_dataset = {}

    for name, result in dataset_results.items():
        frames = load_saved_counts(result["directory"])
        normalized_frames = []

        for counts in frames:
            counts = np.asarray(counts, dtype=np.float64)
            if len(counts) == 0 or counts.mean() <= 0:
                continue
            normalized_frames.append(counts / counts.mean())

        if normalized_frames:
            normalized_by_dataset[name] = normalized_frames

    if len(normalized_by_dataset) < 2:
        print("Skipping combined histogram: fewer than two datasets have data.")
        return

    all_values = np.concatenate([
        np.concatenate(frames)
        for frames in normalized_by_dataset.values()
    ])

    min_value = max(float(all_values.min()), 1e-6)
    max_value = float(all_values.max())

    # Guard against a degenerate range.
    if max_value <= min_value:
        max_value = min_value * 1.001

    # Identical logarithmic bins for every dataset are essential
    # for a fair visual comparison.
    bins = np.geomspace(min_value, max_value * 1.001, 61)
    bin_centers = np.sqrt(bins[:-1] * bins[1:])

    plt.figure(figsize=(9, 6))

    for name, frames in normalized_by_dataset.items():
        frame_histograms = []

        for values in frames:
            hist, _ = np.histogram(values, bins=bins, density=False)
            hist = hist.astype(np.float64) / len(values)
            frame_histograms.append(hist)

        median_hist = np.median(np.asarray(frame_histograms), axis=0)

        plt.plot(
            bin_centers,
            median_hist,
            linewidth=2.5,
            label=name
        )

    plt.xscale("log")
    plt.xlabel("Normalized voxel occupancy (occupancy / frame mean)")
    plt.ylabel("Median fraction of occupied voxels per bin")
    plt.title("Normalized Voxel Occupancy Distribution Comparison")
    plt.axvline(
        1.0,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label="Mean occupancy (1.0)"
    )
    plt.grid(alpha=0.25, which="both")
    plt.legend()
    plt.tight_layout()

    plot_path = os.path.join(
        output_dir,
        "combined_occupancy_histogram.png"
    )
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print(f"  Combined histogram: {plot_path}")


# ============================================================
# Data loading: reproduces load_data_orig voxelization
# ============================================================

def plot_dataset_occupancy_distributions(dataset_results, output_dir):
    """
    Generate separate normalized occupancy histograms and CCDFs
    for each dataset.

    Each frame contributes equally to the final distribution.
    The median is plotted with the 25th-75th percentile range.
    """

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    for name, result in dataset_results.items():

        # Retrieve raw voxel counts for every frame
        frames = load_saved_counts(result["directory"])

        if not frames:
            print(f"Skipping {name}: no voxel counts available.")
            continue

        normalized_frames = []

        for counts in frames:
            counts = np.asarray(counts, dtype=np.float64)

            if len(counts) == 0 or counts.mean() <= 0:
                continue

            normalized_frames.append(counts / counts.mean())

        if not normalized_frames:
            continue

        # --------------------------------------------------
        # 1. Histogram
        # --------------------------------------------------

        all_values = np.concatenate(normalized_frames)

        bins = np.geomspace(
            max(all_values.min(), 1e-6),
            all_values.max() * 1.001,
            51
        )

        frame_histograms = []

        for values in normalized_frames:

            hist, _ = np.histogram(
                values,
                bins=bins,
                density=False
            )

            hist = hist / len(values)

            frame_histograms.append(hist)

        frame_histograms = np.asarray(frame_histograms)

        median_hist = np.median(frame_histograms, axis=0)
        q25_hist = np.percentile(frame_histograms, 25, axis=0)
        q75_hist = np.percentile(frame_histograms, 75, axis=0)

        bin_centers = np.sqrt(bins[:-1] * bins[1:])

        plt.figure(figsize=(8, 6))

        plt.stairs(
            median_hist,
            bins,
            linewidth=2,
            label="Median frame"
        )

        plt.fill_between(
            bin_centers,
            q25_hist,
            q75_hist,
            alpha=0.2,
            label="25th-75th percentile"
        )

        plt.xscale("log")

        plt.xlabel("Normalized voxel occupancy (occupancy / frame mean)")
        plt.ylabel("Fraction of occupied voxels per bin")
        plt.title(f"{name}: Normalized Voxel Occupancy Distribution")

        plt.grid(alpha=0.25, which="both")
        plt.legend()
        plt.tight_layout()

        histogram_path = os.path.join(
            output_dir,
            f"{name}_occupancy_histogram.png"
        )

        plt.savefig(histogram_path, dpi=300)
        plt.close()

        # --------------------------------------------------
        # 2. CCDF
        # --------------------------------------------------

        # Common logarithmic threshold grid
        thresholds = np.geomspace(
            max(all_values.min(), 1e-6),
            all_values.max(),
            200
        )

        frame_ccdfs = []

        for values in normalized_frames:

            sorted_values = np.sort(values)

            ccdf = np.searchsorted(
                sorted_values,
                thresholds,
                side="right"
            )

            ccdf = (len(sorted_values) - ccdf) / len(sorted_values)

            frame_ccdfs.append(ccdf)

        frame_ccdfs = np.asarray(frame_ccdfs)

        median_ccdf = np.median(frame_ccdfs, axis=0)
        q25_ccdf = np.percentile(frame_ccdfs, 25, axis=0)
        q75_ccdf = np.percentile(frame_ccdfs, 75, axis=0)

        plt.figure(figsize=(8, 6))

        # Avoid zero values on logarithmic y-axis
        valid = median_ccdf > 0

        plt.plot(
            thresholds[valid],
            median_ccdf[valid],
            linewidth=2,
            label="Median frame"
        )

        valid_band = q75_ccdf > 0

        plt.fill_between(
            thresholds[valid_band],
            np.maximum(q25_ccdf[valid_band], 1e-6),
            q75_ccdf[valid_band],
            alpha=0.2,
            label="25th-75th percentile"
        )

        plt.xscale("log")
        plt.yscale("log")

        plt.xlabel("Normalized voxel occupancy (occupancy / frame mean)")
        plt.ylabel("Fraction of voxels with higher occupancy")
        plt.title(f"{name}: Normalized Voxel Occupancy CCDF")

        plt.grid(alpha=0.25, which="both")
        plt.legend()
        plt.tight_layout()

        ccdf_path = os.path.join(
            output_dir,
            f"{name}_occupancy_ccdf.png"
        )

        plt.savefig(ccdf_path, dpi=300)
        plt.close()

        print(f"\n{name}:")
        print(f"  Histogram: {histogram_path}")
        print(f"  CCDF:      {ccdf_path}")


def load_frame(data_path, cfg):

    dataset_name = cfg.dataset.common.NAME.lower()

    if 's3dis' in dataset_name:
        data = np.load(data_path)
        coord = data[:, :3].astype(np.float32)

    elif 'scannet' in dataset_name:
        data = torch.load(data_path, map_location='cpu')
        coord = np.asarray(data[0], dtype=np.float32)

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            "This minimal script supports S3DIS and ScanNet."
        )

    # Exactly as in load_data_orig
    coord -= coord.min(axis=0)

    return coord


def generate_data_list(cfg):

    dataset_name = cfg.dataset.common.NAME.lower()

    if 's3dis' in dataset_name:

        raw_root = os.path.join(
            cfg.dataset.common.data_root,
            cfg.dataset.common.data_raw
        )

        data_list = sorted(os.listdir(raw_root))

        data_list = [
            os.path.join(raw_root, item)
            for item in data_list
            if 'Area_{}'.format(
                cfg.dataset.common.test_area
            ) in item
        ]

    elif 'scannet' in dataset_name:

        data_list = sorted(
            glob.glob(
                os.path.join(
                    cfg.dataset.common.data_root,
                    cfg.dataset.test.split,
                    "*.pth"
                )
            )
        )

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return data_list


# ============================================================
# Occupancy statistics
# ============================================================

def calculate_metrics(count):

    count = np.asarray(count, dtype=np.float64)

    V = len(count)
    N = count.sum()

    mean = count.mean()
    std = count.std()

    sorted_count = np.sort(count)

    # Coefficient of variation
    cv = std / mean

    # Gini coefficient
    indices = np.arange(1, V + 1)

    gini = (
        2 * np.sum(indices * sorted_count) / (V * N)
        - (V + 1) / V
    )

    # Normalized Shannon entropy
    probabilities = count / N

    entropy = -np.sum(
        probabilities * np.log(probabilities)
    )

    normalized_entropy = (
        entropy / np.log(V) if V > 1 else 1.0
    )

    # Maximum occupancy / average occupancy
    max_mean = count.max() / mean

    return {
        "num_points": int(N),
        "num_voxels": int(V),
        "mean_occupancy": mean,
        "std_occupancy": std,
        "min_occupancy": int(count.min()),
        "median_occupancy": float(np.median(count)),
        "p90": float(np.percentile(count, 90)),
        "p95": float(np.percentile(count, 95)),
        "p99": float(np.percentile(count, 99)),
        "max_occupancy": int(count.max()),
        "cv": cv,
        "gini": gini,
        "normalized_entropy": normalized_entropy,
        "max_mean_ratio": max_mean,
    }


# ============================================================
# Save raw voxel occupancy counts
# ============================================================

def analyze_dataset(cfg_path, dataset_label, output_dir):

    cfg = EasyConfig()
    cfg.load(cfg_path, recursive=True)

    voxel_size = cfg.dataset.common.get('voxel_size', None)

    if voxel_size is None:
        raise ValueError(
            f"{dataset_label}: voxel_size is not defined in config."
        )

    data_list = generate_data_list(cfg)

    print("\n" + "=" * 65)
    print(f"Dataset: {dataset_label}")
    print(f"Dataset name: {cfg.dataset.common.NAME}")
    print(f"Voxel size: {voxel_size}")
    print(f"Number of frames: {len(data_list)}")
    print("=" * 65)

    dataset_dir = os.path.join(output_dir, dataset_label)
    frames_dir = os.path.join(dataset_dir, "voxel_counts")

    os.makedirs(frames_dir, exist_ok=True)

    frame_metrics = []

    for frame_idx, data_path in enumerate(data_list):

        coord = load_frame(data_path, cfg)

        # Same voxelization as load_data_orig
        idx_sort, voxel_idx, count = voxelize(
            coord,
            voxel_size=voxel_size,
            mode=1
        )

        count = np.asarray(count, dtype=np.int64)

        if len(count) == 0:
            print(f"Skipping empty frame: {data_path}")
            continue

        frame_id = os.path.splitext(
            os.path.basename(data_path)
        )[0]

        # Save the actual occupancy of every occupied voxel
        np.savez_compressed(
            os.path.join(frames_dir, frame_id + ".npz"),
            counts=count
        )

        metrics = calculate_metrics(count)

        metrics["frame"] = frame_id
        frame_metrics.append(metrics)

        if (frame_idx + 1) % 50 == 0 or frame_idx == 0:
            print(
                f"[{frame_idx + 1}/{len(data_list)}] "
                f"{frame_id}: "
                f"N={metrics['num_points']}, "
                f"V={metrics['num_voxels']}, "
                f"CV={metrics['cv']:.3f}, "
                f"Gini={metrics['gini']:.3f}"
            )

    # Save per-frame measurements
    if not frame_metrics:
        raise RuntimeError(f"No valid frames found for {dataset_label}")

    csv_path = os.path.join(dataset_dir, "frame_metrics.csv")

    fieldnames = list(frame_metrics[0].keys())

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(frame_metrics)

    print(f"\nSaved raw voxel counts: {frames_dir}")
    print(f"Saved frame measurements: {csv_path}")

    return dataset_dir, frame_metrics, voxel_size


# ============================================================
# Build one averaged Lorenz curve per dataset
# ============================================================

def calculate_lorenz_curve(counts, x_grid):

    sorted_count = np.sort(
        np.asarray(counts, dtype=np.float64)
    )

    V = len(sorted_count)

    cumulative_points = np.cumsum(sorted_count)
    cumulative_points = np.insert(cumulative_points, 0, 0)

    x = np.linspace(0, 1, V + 1)
    y = cumulative_points / cumulative_points[-1]

    return np.interp(x_grid, x, y)


# ============================================================
# Build one averaged normalized CCDF per dataset
# ============================================================

def calculate_ccdf(counts, x_grid):

    counts = np.asarray(counts, dtype=np.float64)

    # Normalize each frame independently
    normalized = counts / counts.mean()

    return np.array([
        np.mean(normalized >= x)
        for x in x_grid
    ])


def load_saved_counts(dataset_dir):

    frames_dir = os.path.join(dataset_dir, "voxel_counts")

    files = sorted(glob.glob(
        os.path.join(frames_dir, "*.npz")
    ))

    frame_counts = []

    for path in files:
        with np.load(path) as data:
            frame_counts.append(data["counts"])

    return frame_counts


# ============================================================
# Plot mean curves and interquartile ranges
# ============================================================

def plot_comparison(dataset_results, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    # Common grid for all Lorenz curves
    lorenz_x = np.linspace(0, 1, 101)

    # Load raw counts
    all_counts = {}

    for name, result in dataset_results.items():

        dataset_dir = result["directory"]

        all_counts[name] = load_saved_counts(dataset_dir)

        if not all_counts[name]:
            raise RuntimeError(f"No saved frames for {name}")

    # --------------------------------------------------------
    # Lorenz curves
    # --------------------------------------------------------

    plt.figure(figsize=(7, 6))

    plt.plot(
        lorenz_x,
        lorenz_x,
        '--',
        color='black',
        label='Perfect uniformity'
    )

    for name, frames in all_counts.items():

        curves = np.array([
            calculate_lorenz_curve(count, lorenz_x)
            for count in frames
        ])

        mean_curve = np.mean(curves, axis=0)
        lower = np.percentile(curves, 25, axis=0)
        upper = np.percentile(curves, 75, axis=0)

        plt.plot(
            lorenz_x,
            mean_curve,
            linewidth=2,
            label=name
        )

        plt.fill_between(
            lorenz_x,
            lower,
            upper,
            alpha=0.15
        )

    plt.xlabel("Cumulative fraction of occupied voxels")
    plt.ylabel("Cumulative fraction of points")
    plt.title("Voxel Occupancy Distribution - Lorenz Curves")

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "lorenz_curves.png"),
        dpi=300
    )
    plt.close()

    # --------------------------------------------------------
    # Normalized CCDF
    # --------------------------------------------------------

    max_ratio = max(
        np.max(count / count.mean())
        for frames in all_counts.values()
        for count in frames
    )

    ccdf_x = np.geomspace(
        0.1,
        max(1.0, max_ratio),
        250
    )

    plt.figure(figsize=(7, 6))

    for name, frames in all_counts.items():

        curves = np.array([
            calculate_ccdf(count, ccdf_x)
            for count in frames
        ])

        mean_curve = np.mean(curves, axis=0)
        lower = np.percentile(curves, 25, axis=0)
        upper = np.percentile(curves, 75, axis=0)

        plt.plot(
            ccdf_x,
            mean_curve,
            linewidth=2,
            label=name
        )

        plt.fill_between(
            ccdf_x,
            lower,
            upper,
            alpha=0.15
        )

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("Voxel occupancy / frame mean occupancy")
    plt.ylabel("Fraction of occupied voxels")
    plt.title("Normalized Voxel Occupancy - CCDF")

    plt.grid(alpha=0.25, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "normalized_ccdf.png"),
        dpi=300
    )
    plt.close()

    # --------------------------------------------------------
    # Histogram of normalized voxel occupancy
    # --------------------------------------------------------

    # Find common histogram range across both datasets
    min_ratio = min(
        np.min(count / count.mean())
        for frames in all_counts.values()
        for count in frames
    )

    max_ratio = max(
        np.max(count / count.mean())
        for frames in all_counts.values()
        for count in frames
    )

    # Shared logarithmic bins
    hist_bins = np.geomspace(
        max(min_ratio, 1e-6),
        max_ratio * 1.001,
        51
    )

    bin_centers = np.sqrt(hist_bins[:-1] * hist_bins[1:])

    plt.figure(figsize=(8, 6))

    for name, frames in all_counts.items():

        frame_histograms = []

        for count in frames:

            normalized = count / count.mean()

            hist, _ = np.histogram(
                normalized,
                bins=hist_bins
            )

            # Normalize each frame independently
            hist = hist / len(normalized)

            frame_histograms.append(hist)

        frame_histograms = np.asarray(frame_histograms)

        mean_hist = np.mean(frame_histograms, axis=0)
        lower = np.percentile(frame_histograms, 25, axis=0)
        upper = np.percentile(frame_histograms, 75, axis=0)

        plt.stairs(
            mean_hist,
            hist_bins,
            linewidth=2,
            label=name
        )

        plt.fill_between(
            bin_centers,
            lower,
            upper,
            alpha=0.15
        )

    plt.xscale("log")

    plt.xlabel("Voxel occupancy / frame mean occupancy")
    plt.ylabel("Fraction of occupied voxels per bin")
    plt.title("Distribution of Normalized Voxel Occupancy")

    plt.grid(alpha=0.25, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "occupancy_histogram.png"),
        dpi=300
    )

    plt.close()


    print("\nSaved plots:")
    print(os.path.join(output_dir, "lorenz_curves.png"))
    print(os.path.join(output_dir, "normalized_ccdf.png"))


# ============================================================
# Dataset-level summary
# ============================================================

def save_dataset_summary(dataset_results, output_dir):

    metrics_to_report = [
        "cv",
        "gini",
        "normalized_entropy",
        "max_mean_ratio",
    ]

    output_path = os.path.join(
        output_dir,
        "dataset_summary.csv"
    )

    with open(output_path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Dataset",
            "Metric",
            "Mean",
            "Median",
            "Q25",
            "Q75"
        ])

        for name, result in dataset_results.items():

            frames = result["metrics"]

            for metric in metrics_to_report:

                values = np.array([
                    frame[metric] for frame in frames
                ])

                writer.writerow([
                    name,
                    metric,
                    np.mean(values),
                    np.median(values),
                    np.percentile(values, 25),
                    np.percentile(values, 75),
                ])

    print(f"Saved dataset summary: {output_path}")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--cfg-a", required=True)
    parser.add_argument("--cfg-b", required=True)

    parser.add_argument("--name-a", default="Dataset_A")
    parser.add_argument("--name-b", default="Dataset_B")

    parser.add_argument(
        "--output",
        default="./voxel_occupancy_analysis"
    )

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    dataset_results = {}


    for name, cfg_path in [
        (args.name_a, args.cfg_a),
        (args.name_b, args.cfg_b),
    ]:

        directory, metrics, voxel_size = analyze_dataset(
            cfg_path,
            name,
            args.output
        )

        dataset_results[name] = {
            "directory": directory,
            "metrics": metrics,
            "voxel_size": voxel_size,
        }

    # Check voxel sizes after both datasets have been processed
    voxel_size_a = dataset_results[args.name_a]["voxel_size"]
    voxel_size_b = dataset_results[args.name_b]["voxel_size"]

    if not np.isclose(voxel_size_a, voxel_size_b):
        print(
            "\nWARNING: The datasets use different voxel sizes "
            f"({args.name_a}: {voxel_size_a}, "
            f"{args.name_b}: {voxel_size_b})."
        )
        print(
            "The comparison describes occupancy distributions "
            "under each dataset's configured voxel resolution.\n"
        )

    plot_comparison(dataset_results, args.output)
    plot_dataset_occupancy_distributions(
        dataset_results,
        os.path.join(args.output, "distributions")
    )
    plot_combined_occupancy_histogram(
        dataset_results,
        os.path.join(args.output, "distributions")
    )

    save_dataset_summary(dataset_results, args.output)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()