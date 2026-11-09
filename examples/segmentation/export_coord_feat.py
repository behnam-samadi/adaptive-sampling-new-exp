#!/usr/bin/env python3
"""
Minimal frame exporter for the OpenPoints project.

Loads the frames listed by the project's config and saves one N x 6 .npy
file per frame:
    columns 0:3 = coord (XYZ)
    columns 3:6 = feat (RGB/features)

Supported datasets follow the loading logic in the original script:
    - S3DIS: raw N x 7 .npy files (XYZRGB + label)
    - ScanNet: .pth files containing coord and features
"""

import argparse
import glob
import os

import numpy as np
import torch

import __init__  # Keep the project's import setup.
from openpoints.utils import EasyConfig


def generate_data_list(cfg):
    dataset_name = cfg.dataset.common.NAME.lower()

    if "s3dis" in dataset_name:
        raw_root = os.path.join(
            cfg.dataset.common.data_root,
            cfg.dataset.common.data_raw,
        )
        if not os.path.isdir(raw_root):
            raise FileNotFoundError(f"S3DIS raw directory not found: {raw_root}")

        data_list = sorted(os.listdir(raw_root))
        data_list = [
            os.path.join(raw_root, item)
            for item in data_list
            if f"Area_{cfg.dataset.common.test_area}" in item
        ]

    elif "scannet" in dataset_name:
        data_list = sorted(
            glob.glob(
                os.path.join(
                    cfg.dataset.common.data_root,
                    cfg.dataset.test.split,
                    "*.pth",
                )
            )
        )

    else:
        raise NotImplementedError(
            f"Dataset '{cfg.dataset.common.NAME}' is not supported by this "
            "minimal exporter. The original SemanticKITTI loader does not "
            "provide three feature channels in the same way."
        )

    if not data_list:
        raise RuntimeError("No frames found. Check the dataset paths and config.")
    return data_list


def load_coord_feat(data_path, cfg):
    dataset_name = cfg.dataset.common.NAME.lower()

    if "s3dis" in dataset_name:
        data = np.load(data_path)
        if data.ndim != 2 or data.shape[1] < 6:
            raise ValueError(f"Expected S3DIS data with at least 6 columns: {data_path}")

        coord = data[:, :3].astype(np.float32, copy=True)
        feat = data[:, 3:6].astype(np.float32, copy=True)
        # Match the feature normalization in the original script.
        feat = np.clip(feat / 255.0, 0.0, 1.0)

    elif "scannet" in dataset_name:
        data = torch.load(data_path, map_location="cpu")
        coord = np.asarray(
            data[0].cpu().numpy() if torch.is_tensor(data[0]) else data[0],
            dtype=np.float32,
        )
        feat = np.asarray(
            data[1].cpu().numpy() if torch.is_tensor(data[1]) else data[1],
            dtype=np.float32,
        )
        # Match the feature normalization in the original script.
        feat = np.clip((feat + 1.0) / 2.0, 0.0, 1.0)

    else:
        raise NotImplementedError(dataset_name)

    if coord.ndim != 2 or coord.shape[1] != 3:
        raise ValueError(f"Expected coord shape (N, 3), got {coord.shape}: {data_path}")
    if feat.ndim != 2 or feat.shape[1] != 3:
        raise ValueError(
            f"Expected three feature channels for an N x 6 output, got {feat.shape}: {data_path}"
        )
    if coord.shape[0] != feat.shape[0]:
        raise ValueError(
            f"Point count mismatch: coord={coord.shape[0]}, feat={feat.shape[0]}: {data_path}"
        )

    # Match the original loading function's coordinate shift.
    coord -= coord.min(axis=0, keepdims=True)
    return coord, feat


def main():
    parser = argparse.ArgumentParser(
        description="Save each configured frame as an N x 6 [XYZ + features] .npy file."
    )
    parser.add_argument("--cfg", required=True, help="Path to the project's YAML config.")
    parser.add_argument(
        "--experiment_folder",
        required=True,
        help="Output directory for per-frame N x 6 .npy files.",
    )
    args, opts = parser.parse_known_args()

    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    cfg.update(opts)

    output_dir = os.path.abspath(os.path.expanduser(args.experiment_folder))
    os.makedirs(output_dir, exist_ok=True)

    data_list = generate_data_list(cfg)
    print(f"Dataset: {cfg.dataset.common.NAME}")
    print(f"Frames found: {len(data_list)}")
    print(f"Output directory: {output_dir}")

    for i, data_path in enumerate(data_list, start=1):
        coord, feat = load_coord_feat(data_path, cfg)
        frame = np.concatenate((coord, feat), axis=1).astype(np.float32, copy=False)

        frame_id = os.path.splitext(os.path.basename(os.fspath(data_path)))[0]
        output_path = os.path.join(output_dir, frame_id + ".npy")
        np.save(output_path, frame)

        print(f"[{i}/{len(data_list)}] Saved {output_path} | shape={frame.shape}")

    print("Done.")


if __name__ == "__main__":
    main()