from __future__ import annotations
import numpy as np



import numpy as np


def morton_encode(grid_coord: np.ndarray, depth: int | None = None) -> np.ndarray:
    """Encode nonnegative integer XYZ grid coordinates as PTv3-convention Morton codes.

    Bit convention matches Point Transformer V3's serialization/z_order.py:
    x bit i -> output bit 3*i+2; y bit i -> 3*i+1; z bit i -> 3*i.
    """
    coords = np.asarray(grid_coord)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("grid_coord must have shape (N, 3)")
    if not np.issubdtype(coords.dtype, np.integer):
        if not np.all(np.isfinite(coords)) or not np.all(coords == np.floor(coords)):
            raise ValueError("grid_coord must contain integer coordinates")
    coords = coords.astype(np.int64, copy=False)
    if np.any(coords < 0):
        raise ValueError("grid coordinates must be nonnegative")

    if coords.shape[0] == 0:
        return np.empty((0,), dtype=np.uint64)

    needed_depth = max(1, int(coords.max()).bit_length())
    if depth is None:
        depth = needed_depth
    if not isinstance(depth, (int, np.integer)) or depth < 1 or depth > 16:
        raise ValueError("depth must be an integer between 1 and 16")
    if needed_depth > depth:
        raise ValueError(f"coordinates require depth {needed_depth}, but depth={depth}")

    # Interleave bits, matching PTv3's xyz2key implementation.
    codes = np.zeros(coords.shape[0], dtype=np.uint64)
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    for bit in range(depth):
        mask = 1 << bit
        codes |= ((x & mask).astype(np.uint64) << (2 * bit + 2))
        codes |= ((y & mask).astype(np.uint64) << (2 * bit + 1))
        codes |= ((z & mask).astype(np.uint64) << (2 * bit))
    return codes


def serialize_grid(grid_coord: np.ndarray, order: str = "z") -> tuple[np.ndarray, np.ndarray]:
    """Return (codes, sorted_indices) for already-quantized integer XYZ coordinates."""
    if order not in ("z", "z-trans"):
        raise ValueError("order must be 'z' or 'z-trans'")
    grid_coord = np.asarray(grid_coord)
    if grid_coord.ndim != 2 or grid_coord.shape[1] != 3:
        raise ValueError("grid_coord must have shape (N, 3)")
    coords = grid_coord if order == "z" else grid_coord[:, [1, 0, 2]]
    codes = morton_encode(coords)
    # Stable sort makes ties deterministic while preserving original order among equal codes.
    indices = np.argsort(codes, kind="stable")
    return codes, indices


def serialize_points(
    points: np.ndarray,
    grid_size: float = 0.005,
    order: str = "z",
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize floating XYZ points, then return (Morton codes, sorted point indices).

    Quantization follows PTv3's coordinate normalization:
        grid_coord = trunc((coord - coord.min(axis=0)) / grid_size)

    The original points are not modified and no points are removed. `grid_size`
    is expressed in the same units as the input coordinates.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("points must contain only finite coordinates")
    if not np.isfinite(grid_size) or grid_size <= 0:
        raise ValueError("grid_size must be a positive finite number")
    if order not in ("z", "z-trans"):
        raise ValueError("order must be 'z' or 'z-trans'")
    if len(points) == 0:
        return np.empty((0,), dtype=np.uint64), np.empty((0,), dtype=np.int64)

    grid_coord = np.trunc((points - points.min(axis=0)) / grid_size).astype(np.int64)
    return serialize_grid(grid_coord, order=order)


def serialize(points: np.ndarray, grid_size: float = 0.005, order: str = "z"):
    """Convenience alias for serialize_points."""
    return serialize_points(points, grid_size=grid_size, order=order)

import numpy as np



def proposed_grouping(coord, threshold, grid_size=0.005, order="z"):
    """
    Serialize the point cloud and divide its indices into
    `threshold` approximately equal groups.
    """
    points = np.asarray(coord)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("coord must have shape (N, 3)")

    if threshold < 1:
        raise ValueError("threshold must be >= 1")

    _, sorted_indices = serialize_points(
        points,
        grid_size=grid_size,
        order=order,
    )

    # Exactly `threshold` groups, as evenly sized as possible.
    groups = np.array_split(sorted_indices, threshold)

    return [group for group in groups if len(group) > 0]

def round_robin(sorted_indices, num_samples):
    """Distribute points into exactly equal-sized samples."""
    sorted_indices = np.asarray(sorted_indices, dtype=np.int64)

    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")

    if len(sorted_indices) < num_samples:
        raise ValueError("Number of points must be at least the number of samples")

    # Keep only a number of points divisible by num_samples.
    sample_size = len(sorted_indices) // num_samples
    usable_count = sample_size * num_samples
    sorted_indices = sorted_indices[:usable_count]

    # Round-robin assignment: each sample spans the serialized order.
    return [
        sorted_indices[i:usable_count:num_samples]
        for i in range(num_samples)
    ]


def create_chunks(coord, threshold, grid_size=0.005, order="z"):
    print("Create chunks using serialization")

    _, sorted_indices = serialize_points(
        coord,
        grid_size=grid_size,
        order=order
    )

    chunks = round_robin(sorted_indices, threshold)
    numpy_list = chunks

    print(f"Number of input points: {len(coord)}")
    print(f"Requested number of samples: {threshold}")
    print(f"Actual number of samples: {len(chunks)}")
    print(f"First sample size: {len(chunks[0]) if chunks else 0}")
    print(f"Sample sizes: {[len(c) for c in chunks]}")

    return chunks, numpy_list