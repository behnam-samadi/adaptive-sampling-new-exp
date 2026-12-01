#!/usr/bin/env python
"""
Benchmark the preprocessing stage used by DGNet segmentation.

No backbone, checkpoint, dataloader, GPU inference, or model construction is used.
The same preprocessing functions as examples/segmentation/main.py are called:
    voxel_based -> load_data_orig
    kd_tree     -> data_load_proposed with SAMPLING="kd_tree"
    z_order     -> data_load_proposed with SAMPLING="z_order"

Place this file beside main.py and run run_preprocess_benchmark.sh from anywhere.
"""

import argparse
import csv
import json
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

# This script is intended to live beside main.py.
import main as pipeline
from openpoints.utils import EasyConfig


DEFAULT_ROOT = Path("/mnt/clientshare/samadi/research/DGNet")
VALID_METHODS = ("voxel_based", "kd_tree", "z_order")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark DGNet point-cloud preprocessing only."
    )
    parser.add_argument("--dataset", choices=("S3DIS", "ScanNet"), required=True)
    parser.add_argument("--cfg", required=True, help="Dataset YAML configuration.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=VALID_METHODS,
        default=list(VALID_METHODS),
    )
    parser.add_argument(
        "--bucket-size",
        type=int,
        default=None,
        help="Threshold passed to data_load_proposed (default: 14 for S3DIS, 2 for ScanNet).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Alpha passed to Z-order grouping. Use 0 for untrimmed Z-order.",
    )
    parser.add_argument(
        "--noise-points",
        type=int,
        default=0,
        help="Synthetic cluster size. Keep at 0 for the standard benchmark.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of measured passes over all scenes.",
    )
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=6,
        help="PyTorch CPU thread count.",
    )
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def load_config(cfg_path):
    cfg = EasyConfig()
    cfg.load(str(cfg_path), recursive=True)
    return cfg


def get_scene_stats(coord, idx_points):
    sizes = [int(len(indices)) for indices in idx_points]
    return {
        "num_points": int(len(coord)),
        "num_samples": int(len(idx_points)),
        "total_sample_entries": int(sum(sizes)),
        "min_sample_size": min(sizes) if sizes else 0,
        "max_sample_size": max(sizes) if sizes else 0,
        "mean_sample_size": float(np.mean(sizes)) if sizes else 0.0,
    }


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def scene_name_from_path(data_path):
    source_path = data_path[0] if isinstance(data_path, (list, tuple)) else data_path
    return Path(os.fspath(source_path)).stem


def preprocess_one(method, data_path, cfg, bucket_size, alpha, noise_points, seed):
    # main.py relies on these module-level variables.
    pipeline.SAMPLING = method
    pipeline.ALPHA = alpha
    pipeline.NOISE_LEVEL = noise_points

    # Reset the RNGs before every method so random operations start from
    # the same seed for a given scene and repeat.
    seed_everything(seed)

    start = time.perf_counter()
    if method == "voxel_based":
        result = pipeline.load_data_orig(data_path, cfg)
    else:
        result = pipeline.data_load_proposed(data_path, cfg, bucket_size)
    elapsed = time.perf_counter() - start

    coord, _feat, _label, idx_points = result[:4]
    if idx_points is None or len(idx_points) == 0:
        raise RuntimeError(
            f"{method} returned no samples for scene {scene_name_from_path(data_path)}"
        )

    stats = get_scene_stats(coord, idx_points)
    stats["preprocess_time_sec"] = float(elapsed)
    return stats


def save_results(rows, summary, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "per_scene_times.csv"
    json_path = output_dir / "summary.json"

    fieldnames = [
        "dataset",
        "method",
        "repeat",
        "scene_index",
        "scene",
        "execution_position",
        "preprocess_time_sec",
        "num_points",
        "num_samples",
        "total_sample_entries",
        "min_sample_size",
        "max_sample_size",
        "mean_sample_size",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with json_path.open("w") as handle:
        json.dump(summary, handle, indent=2)

    return csv_path, json_path


def main():
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1.")
    if args.num_threads < 1:
        raise ValueError("--num-threads must be at least 1.")
    if args.noise_points < 0:
        raise ValueError("--noise-points cannot be negative.")
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("Do not list the same method more than once.")

    torch.set_num_threads(args.num_threads)

    cfg_path = Path(args.cfg).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    cfg = load_config(cfg_path)

    dataset_name = str(cfg.dataset.common.NAME).lower()
    if args.dataset.lower() not in dataset_name:
        raise ValueError(
            f"--dataset is {args.dataset}, but config dataset name is "
            f"{cfg.dataset.common.NAME!r}."
        )

    # Both preprocessing functions call add_cluster_with_features_and_labels,
    # which expects labels. A config with test.split='test' sets label=None.
    split = str(cfg.dataset.test.split).lower()
    if split == "test":
        raise ValueError(
            "This benchmark requires a labelled split because the existing "
            "preprocessing functions call add_cluster_with_features_and_labels "
            "even when --noise-points=0. Set dataset.test.split to a labelled "
            "split (for example, 'val') in the config."
        )

    bucket_size = args.bucket_size
    if bucket_size is None:
        bucket_size = 14 if args.dataset == "S3DIS" else 2
    if bucket_size < 1:
        raise ValueError("--bucket-size must be a positive integer.")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else DEFAULT_ROOT / "experiments" / "preprocess_benchmark" / args.dataset
    )

    # Reuse the scene selection logic from main.py, but sort it so runs are
    # reproducible even when the source uses glob.glob (e.g. ScanNet).
    data_list = sorted(pipeline.generate_data_list(cfg))
    if not data_list:
        raise RuntimeError(
            f"No scenes found. Check dataset paths and split in {cfg_path}."
        )

    print(f"Dataset:       {args.dataset}")
    print(f"Config:        {cfg_path}")
    print(f"Split:         {split}")
    print(f"Scenes:        {len(data_list)}")
    print(f"Methods:       {', '.join(args.methods)}")
    print(f"Bucket size:   {bucket_size}")
    print(f"Alpha:         {args.alpha}")
    print(f"Noise points:  {args.noise_points}")
    print(f"Repeats:       {args.repeats}")
    print(f"CPU threads:   {args.num_threads}")
    print(f"Output:        {output_dir}")
    print("\nTiming includes file loading and the complete preprocessing function.")
    print("No model or checkpoint is loaded.\n")

    rows = []
    # Keep a separate timing list for each method.
    times_by_method = {method: [] for method in args.methods}
    summary = {
        "dataset": args.dataset,
        "config": str(cfg_path),
        "split": split,
        "num_scenes": len(data_list),
        "methods": {},
        "settings": {
            "bucket_size": bucket_size,
            "alpha": args.alpha,
            "noise_points": args.noise_points,
            "repeats": args.repeats,
            "seed": args.seed,
            "num_threads": args.num_threads,
            "method_order": "seeded random order per scene and repeat",
            "timing_scope": "file loading plus complete preprocessing function",
        },
    }

    # Interleave methods scene-by-scene. The previous version ran all scenes
    # for method A before method B, systematically favouring later methods
    # through the operating-system file cache.
    order_rng = random.Random(args.seed)
    for repeat_idx in range(args.repeats):
        print(f"\n########## REPEAT {repeat_idx + 1}/{args.repeats} ##########")
        for scene_idx, data_path in enumerate(data_list):
            scene_name = scene_name_from_path(data_path)
            method_order = list(args.methods)
            order_rng.shuffle(method_order)

            print(
                f"\nScene [{scene_idx + 1}/{len(data_list)}]: {scene_name}"
                f" | order: {' -> '.join(method_order)}"
            )
            scene_seed = args.seed + repeat_idx * 100000 + scene_idx

            for position, method in enumerate(method_order, start=1):
                stats = preprocess_one(
                    method=method,
                    data_path=data_path,
                    cfg=cfg,
                    bucket_size=bucket_size,
                    alpha=args.alpha,
                    noise_points=args.noise_points,
                    seed=scene_seed,
                )
                row = {
                    "dataset": args.dataset,
                    "method": method,
                    "repeat": repeat_idx + 1,
                    "scene_index": scene_idx,
                    "scene": scene_name,
                    "execution_position": position,
                    **stats,
                }
                rows.append(row)
                times_by_method[method].append(stats["preprocess_time_sec"])

                print(
                    f"  {position}. {method:12s}: "
                    f"{stats['preprocess_time_sec']:.6f} s | "
                    f"{stats['num_points']} points | "
                    f"{stats['num_samples']} samples"
                )

    for method, values in times_by_method.items():
        summary["methods"][method] = {
            "num_runs": len(values),
            "total_time_sec": float(sum(values)),
            "mean_scene_time_sec": float(statistics.mean(values)),
            "median_scene_time_sec": float(statistics.median(values)),
            "std_scene_time_sec": (
                float(statistics.stdev(values)) if len(values) > 1 else 0.0
            ),
            "min_scene_time_sec": float(min(values)),
            "max_scene_time_sec": float(max(values)),
        }

    csv_path, json_path = save_results(rows, summary, output_dir)

    print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
    for method, values in summary["methods"].items():
        print(
            f"{method:12s} | total={values['total_time_sec']:.3f} s | "
            f"mean/scene={values['mean_scene_time_sec']:.6f} s | "
            f"median/scene={values['median_scene_time_sec']:.6f} s | "
            f"std={values['std_scene_time_sec']:.6f} s"
        )
    print(f"\nSaved per-scene results: {csv_path}")
    print(f"Saved summary:           {json_path}")


if __name__ == "__main__":
    main()