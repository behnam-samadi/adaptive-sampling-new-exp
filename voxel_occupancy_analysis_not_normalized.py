
#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_voxel_counts(dataset_dir):
    """
    Load raw voxel occupancy counts from all NPZ files
    in dataset_dir/voxel_counts/.

    Each NPZ file is expected to contain an array named 'counts'.
    """
    counts_dir = dataset_dir / "voxel_counts"

    if not counts_dir.exists():
        raise FileNotFoundError(
            f"Voxel counts directory not found: {counts_dir}"
        )

    files = sorted(counts_dir.glob("*.npz"))

    if not files:
        raise RuntimeError(
            f"No NPZ files found in {counts_dir}"
        )

    frame_counts = []

    for file in files:
        with np.load(file) as data:
            if "counts" not in data:
                print(f"Warning: 'counts' not found in {file}")
                continue

            counts = np.asarray(data["counts"]).ravel()
            counts = counts[counts > 0]

            if len(counts) == 0:
                continue

            frame_counts.append({
                "frame": file.stem,
                "counts": counts,
                "max_occupancy": int(np.max(counts)),
                "num_points": int(np.sum(counts)),
                "num_voxels": int(len(counts)),
            })

    if not frame_counts:
        raise RuntimeError(
            f"No valid voxel occupancy data found in {counts_dir}"
        )

    return frame_counts


def calculate_summary(dataset_name, frame_counts):
    """Calculate statistics of maximum voxel occupancy."""

    max_occupancies = np.array([
        frame["max_occupancy"] for frame in frame_counts
    ])

    return {
        "Dataset": dataset_name,
        "Num_frames": len(frame_counts),
        "Mean_max_occupancy": np.mean(max_occupancies),
        "Median_max_occupancy": np.median(max_occupancies),
        "Min_max_occupancy": np.min(max_occupancies),
        "Max_max_occupancy": np.max(max_occupancies),
        "Q25_max_occupancy": np.percentile(max_occupancies, 25),
        "Q75_max_occupancy": np.percentile(max_occupancies, 75),
    }


def plot_histogram(dataset_name, frame_counts, bins, output_dir):
    """
    Generate a separate raw voxel occupancy histogram
    for one dataset.
    """

    all_counts = np.concatenate([
        frame["counts"] for frame in frame_counts
    ])

    plt.figure(figsize=(6, 4.5))

    plt.hist(
        all_counts,
        bins=bins,
        density=True,
        log=False,
        edgecolor="black",
        linewidth=0.4,
    )

    plt.xscale("log")

    plt.xlabel("Number of points per voxel", fontsize=12)
    plt.ylabel("Probability density", fontsize=12)
    plt.title(dataset_name, fontsize=13)

    plt.grid(True, which="both", linestyle="--", alpha=0.35)

    plt.tight_layout()

    output_path = output_dir / (
        f"{dataset_name}_raw_occupancy_histogram.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved histogram: {output_path}")


def plot_ccdf(dataset_name, frame_counts, output_dir):
    """
    Generate a raw occupancy CCDF for one dataset.
    """

    all_counts = np.concatenate([
        frame["counts"] for frame in frame_counts
    ])

    values = np.sort(all_counts)
    unique_values, frequencies = np.unique(
        values, return_counts=True
    )

    cumulative = np.cumsum(frequencies)
    ccdf = 1.0 - (cumulative - frequencies) / len(values)

    plt.figure(figsize=(6, 4.5))

    plt.plot(unique_values, ccdf, linewidth=1.8)

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("Number of points per voxel", fontsize=12)
    plt.ylabel("Fraction of voxels with occupancy ≥ x", fontsize=12)
    plt.title(dataset_name, fontsize=13)

    plt.grid(True, which="both", linestyle="--", alpha=0.35)

    plt.tight_layout()

    output_path = output_dir / (
        f"{dataset_name}_raw_occupancy_ccdf.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved CCDF: {output_path}")


def save_frame_metrics(dataset_name, frame_counts, output_dir):
    """Save per-frame maximum occupancy statistics."""

    rows = []

    for frame in frame_counts:
        rows.append({
            "Dataset": dataset_name,
            "Frame": frame["frame"],
            "Num_points": frame["num_points"],
            "Num_voxels": frame["num_voxels"],
            "Max_occupancy": frame["max_occupancy"],
        })

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Plot raw voxel occupancy distributions."
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Directory containing dataset folders."
    )

    parser.add_argument(
        "--name-a",
        type=str,
        default="S3DIS",
        help="First dataset folder name."
    )

    parser.add_argument(
        "--name-b",
        type=str,
        default="ScanNet",
        help="Second dataset folder name."
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory. Defaults to the input directory."
    )

    parser.add_argument(
        "--bins",
        type=int,
        default=50,
        help="Number of histogram bins."
    )

    args = parser.parse_args()

    input_dir = Path(args.input)

    output_dir = (
        Path(args.output) if args.output
        else input_dir
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_names = [args.name_a, args.name_b]

    all_summaries = []
    all_frame_metrics = []

    # Load both datasets first.
    datasets = {}

    for dataset_name in dataset_names:
        print(f"\nLoading {dataset_name}...")

        dataset_dir = input_dir / dataset_name
        frame_counts = load_voxel_counts(dataset_dir)

        datasets[dataset_name] = frame_counts

        summary = calculate_summary(
            dataset_name, frame_counts
        )

        all_summaries.append(summary)

        all_frame_metrics.extend(
            save_frame_metrics(
                dataset_name, frame_counts, output_dir
            )
        )

        print(f"Frames loaded: {len(frame_counts)}")
        print(
            f"Mean maximum occupancy: "
            f"{summary['Mean_max_occupancy']:.2f}"
        )

    # Use shared logarithmic histogram bins for both datasets.
    all_values = np.concatenate([
        frame["counts"]
        for frames in datasets.values()
        for frame in frames
    ])

    min_value = max(1, int(np.min(all_values)))
    max_value = int(np.max(all_values))

    if min_value == max_value:
        max_value += 1

    shared_bins = np.logspace(
        np.log10(min_value),
        np.log10(max_value),
        args.bins + 1
    )

    # Generate separate figures for each dataset.
    for dataset_name, frame_counts in datasets.items():

        plot_histogram(
            dataset_name,
            frame_counts,
            shared_bins,
            output_dir
        )

        plot_ccdf(
            dataset_name,
            frame_counts,
            output_dir
        )

    # Save summary CSV.
    summary_df = pd.DataFrame(all_summaries)

    summary_path = output_dir / "raw_max_occupancy_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Save per-frame CSV.
    frame_df = pd.DataFrame(all_frame_metrics)

    frame_path = output_dir / "raw_frame_max_occupancy.csv"
    frame_df.to_csv(frame_path, index=False)

    print("\n======================================")
    print("Processing completed.")
    print("======================================")
    print(f"Output directory: {output_dir}")
    print(f"Summary: {summary_path}")
    print(f"Per-frame metrics: {frame_path}")

    print("\nMean maximum voxel occupancy:")
    print(
        summary_df[
            ["Dataset", "Mean_max_occupancy"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
