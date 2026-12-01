
from __future__ import annotations

import numpy as np


def morton_encode(
    grid_coord: np.ndarray,
    depth: int | None = None,
) -> np.ndarray:
    """Encode nonnegative integer XYZ coordinates as Morton codes.

    Bit convention:
        x bit i -> output bit 3*i+2
        y bit i -> output bit 3*i+1
        z bit i -> output bit 3*i
    """
    coords = np.asarray(grid_coord)

    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("grid_coord must have shape (N, 3)")

    if not np.issubdtype(coords.dtype, np.integer):
        if (
            not np.all(np.isfinite(coords))
            or not np.all(coords == np.floor(coords))
        ):
            raise ValueError(
                "grid_coord must contain integer coordinates"
            )

    coords = coords.astype(np.int64, copy=False)

    if np.any(coords < 0):
        raise ValueError(
            "grid coordinates must be nonnegative"
        )

    if coords.shape[0] == 0:
        return np.empty((0,), dtype=np.uint64)

    needed_depth = max(1, int(coords.max()).bit_length())

    if depth is None:
        depth = needed_depth

    if (
        not isinstance(depth, (int, np.integer))
        or depth < 1
        or depth > 16
    ):
        raise ValueError(
            "depth must be an integer between 1 and 16"
        )

    if needed_depth > depth:
        raise ValueError(
            f"coordinates require depth {needed_depth}, "
            f"but depth={depth}"
        )

    codes = np.zeros(coords.shape[0], dtype=np.uint64)

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    for bit in range(depth):
        mask = 1 << bit

        codes |= (
            (x & mask).astype(np.uint64) << (2 * bit + 2)
        )
        codes |= (
            (y & mask).astype(np.uint64) << (2 * bit + 1)
        )
        codes |= (
            (z & mask).astype(np.uint64) << (2 * bit)
        )

    return codes


def serialize_grid(
    grid_coord: np.ndarray,
    order: str = "z",
) -> tuple[np.ndarray, np.ndarray]:
    """Return Morton codes and sorted indices."""

    if order not in ("z", "z-trans"):
        raise ValueError("order must be 'z' or 'z-trans'")

    grid_coord = np.asarray(grid_coord)

    if grid_coord.ndim != 2 or grid_coord.shape[1] != 3:
        raise ValueError("grid_coord must have shape (N, 3)")

    coords = (
        grid_coord
        if order == "z"
        else grid_coord[:, [1, 0, 2]]
    )

    codes = morton_encode(coords)

    # Stable sorting preserves original order among equal codes.
    indices = np.argsort(codes, kind="stable")

    return codes, indices


def serialize_points(
    points: np.ndarray,
    grid_size: float = 0.005,
    order: str = "z",
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize floating-point XYZ coordinates and serialize them."""

    points = np.asarray(points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")

    if not np.all(np.isfinite(points)):
        raise ValueError("points must contain only finite coordinates")

    if not np.isfinite(grid_size) or grid_size <= 0:
        raise ValueError(
            "grid_size must be a positive finite number"
        )

    if order not in ("z", "z-trans"):
        raise ValueError("order must be 'z' or 'z-trans'")

    if len(points) == 0:
        return (
            np.empty((0,), dtype=np.uint64),
            np.empty((0,), dtype=np.int64),
        )

    grid_coord = np.trunc(
        (points - points.min(axis=0)) / grid_size
    ).astype(np.int64)

    return serialize_grid(grid_coord, order=order)


def serialize(
    points: np.ndarray,
    grid_size: float = 0.005,
    order: str = "z",
):
    """Convenience alias for serialize_points()."""

    return serialize_points(
        points,
        grid_size=grid_size,
        order=order,
    )


def calculate_consecutive_distances(
    coord: np.ndarray,
    sorted_indices: np.ndarray,
) -> np.ndarray:
    """Calculate Euclidean distances between consecutive serialized points.

    distances[i] is the distance between sorted_indices[i]
    and sorted_indices[i + 1].

    Complexity: O(N).
    """
    coord = np.asarray(coord, dtype=np.float64)
    sorted_indices = np.asarray(sorted_indices, dtype=np.int64)

    if len(sorted_indices) < 2:
        return np.empty((0,), dtype=np.float64)

    ordered_points = coord[sorted_indices]
    differences = ordered_points[1:] - ordered_points[:-1]

    return np.linalg.norm(differences, axis=1)


def proposed_grouping(
    coord,
    threshold,
    grid_size=0.005,
    order="z",
    alpha=0.2,
):
    """Serialize points, create groups of at most `threshold` points,
    and split groups at selected large-distance boundaries.
    """
    points = np.asarray(coord, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("coord must have shape (N, 3)")

    if not isinstance(threshold, (int, np.integer)) or threshold < 1:
        raise ValueError("threshold must be a positive integer")

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    _, sorted_indices = serialize_points(
        points,
        grid_size=grid_size,
        order=order,
    )

    n = len(sorted_indices)

    if n == 0:
        return []

    # Stage 1: create initial groups, each with at most `threshold` points.
    initial_groups = [
        sorted_indices[start:start + threshold]
        for start in range(0, n, threshold)
    ]

    if alpha == 0.0 or n < 2:
        return initial_groups

    # Stage 2: calculate distances between consecutive serialized points.
    distances = calculate_consecutive_distances(
        points,
        sorted_indices,
    )

    num_distances = len(distances)
    num_large = int(np.ceil(alpha * num_distances))

    if num_large == 0:
        return initial_groups

    # Select the largest alpha fraction of consecutive-point distances.
    selected = np.argpartition(
        distances,
        num_distances - num_large,
    )[-num_large:]

    # Boundary i separates serialized positions i-1 and i.
    large_boundaries = np.sort(selected + 1)

    # Stage 3: split only at selected boundaries inside each initial group.
    groups = []
    offset = 0
    boundary_idx = 0

    for group in initial_groups:
        group_length = len(group)
        group_end = offset + group_length

        # Boundaries at group edges do not require additional splitting.
        while (
            boundary_idx < len(large_boundaries)
            and large_boundaries[boundary_idx] <= offset
        ):
            boundary_idx += 1

        local_boundaries = []
        j = boundary_idx

        while (
            j < len(large_boundaries)
            and large_boundaries[j] < group_end
        ):
            local_boundaries.append(
                int(large_boundaries[j] - offset)
            )
            j += 1

        boundary_idx = j

        split_groups = np.split(group, local_boundaries)
        groups.extend(
            sub_group
            for sub_group in split_groups
            if len(sub_group) > 0
        )

        offset = group_end

    # Verify that grouping neither loses nor duplicates any point.
    grouped_indices = np.concatenate(groups) if groups else np.array(
        [], dtype=np.int64
    )
    expected_indices = np.arange(n, dtype=np.int64)

    if (
        len(grouped_indices) != n
        or not np.array_equal(
            np.sort(grouped_indices),
            expected_indices,
        )
    ):
        raise RuntimeError(
            "Grouping lost points, duplicated points, or created invalid indices."
        )

    return groups



def round_robin(groups):
    """Create samples by round-robin selection across groups.

    Each sample contains exactly one point from every nonempty group.
    Shorter groups wrap around and repeat their points.
    The number of samples equals the largest group size.
    """
    groups = [
        np.asarray(group, dtype=np.int64)
        for group in groups
        if len(group) > 0
    ]

    if not groups:
        return []

    max_group_size = max(len(group) for group in groups)
    samples = []

    for round_idx in range(max_group_size):
        sample = np.asarray(
            [
                group[round_idx % len(group)]
                for group in groups
            ],
            dtype=np.int64,
        )
        samples.append(sample)

    return samples


def create_chunks(
    coord,
    threshold,
    grid_size=0.005,
    order="z",
    alpha=1,
):
    """Create distance-aware groups and distribute their points into samples.

    `threshold` is the maximum initial group size.
    Each point appears exactly once across all returned samples.
    """
    print("Create chunks using serialization")

    points = np.asarray(coord, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("coord must have shape (N, 3)")

    if not isinstance(threshold, (int, np.integer)) or threshold < 1:
        raise ValueError("threshold must be a positive integer")

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    groups = proposed_grouping(
        points,
        threshold=threshold,
        grid_size=grid_size,
        order=order,
        alpha=alpha,
    )

    chunks = round_robin(groups)

    # Preserve the existing return structure.
    numpy_list = chunks

    # Verify that all input indices appear exactly once across samples.
    sampled_indices = (
        np.concatenate(chunks)
        if chunks
        else np.array([], dtype=np.int64)
    )
    expected_indices = np.arange(len(points), dtype=np.int64)

    if (
        len(sampled_indices) != len(points)
        or not np.array_equal(
            np.sort(sampled_indices),
            expected_indices,
        )
    ):
        raise RuntimeError(
            "Sampling lost points, duplicated points, or created invalid indices."
        )

    print(f"Number of input points: {len(points)}")
    print(f"Maximum initial group size (threshold): {threshold}")
    print(f"Alpha: {alpha}")
    print(f"Number of initial groups: {int(np.ceil(len(points) / threshold))}")
    print(f"Number of groups after splitting: {len(groups)}")
    print(f"Actual number of samples: {len(chunks)}")
    print(f"Sample sizes: {[len(chunk) for chunk in chunks]}")
    print(f"Total sampled point indices: {len(sampled_indices)}")
    print(f"Unique sampled point indices: {len(np.unique(sampled_indices))}")

    return chunks, numpy_list



def create_chunks_z_order(
    coord,
    threshold,
    grid_size=0.005,
    order="z",
    alpha=0.2,
):
    """Create samples using distance-aware grouping and group-wise round robin.

    Stage 1:
        Serialize, create initial groups, and split groups at large gaps.

    Stage 2:
        Create samples by round-robin selection across the resulting groups.

    The final number of samples is the maximum size among the resulting
    groups. Sample sizes are not forced to match a predefined target.
    """
    print("Create chunks using serialization")

    points = np.asarray(coord, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("coord must have shape (N, 3)")

    if threshold < 1:
        raise ValueError("threshold must be >= 1")

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    # Stage 1: distance-aware grouping.
    groups = proposed_grouping(
        points,
        threshold=threshold,
        grid_size=grid_size,
        order=order,
        alpha=alpha,
    )

    # Stage 2: sample directly from groups.
    # Do NOT concatenate groups before sampling.
    chunks = round_robin(groups)

    # Preserve the original return structure.
    numpy_list = chunks

    print(f"Number of input points: {len(points)}")
    print(f"Requested number of initial groups: {threshold}")
    print(f"Alpha: {alpha}")
    print(f"Number of groups after splitting: {len(groups)}")
    #print(f"Group sizes: {[len(group) for group in groups]}")
    print(f"Actual number of samples: {len(chunks)}")
    #print(f"Sample sizes: {[len(chunk) for chunk in chunks]}")
    #print(numpy_list)
    #print(type(numpy_list))
    #print(len(numpy_list))
    

    return chunks, numpy_list
