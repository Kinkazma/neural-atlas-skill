"""Zero-dimensional persistence of dense layers and sequential dense networks."""
from collections.abc import Mapping, Sequence

import numpy as np


def _matrix(values):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) < 1 or not np.isfinite(array).all():
        raise ValueError("Expected a finite, nonempty 2D weight matrix")
    return array


def _persistence(matrix, include_essential):
    rows, cols = matrix.shape
    parent = list(range(rows + cols))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    lengths = []
    flat = matrix.ravel()
    for edge in np.argsort(-flat, kind="stable"):
        row, col = divmod(int(edge), cols)
        a, b = root(row), root(rows + col)
        if a != b:
            parent[b] = a
            lengths.append(1.0 - float(flat[edge]))
            if len(lengths) == rows + cols - 1:
                break
    measured = lengths + [1.0] if include_essential else lengths
    score = float(np.linalg.norm(measured))
    return {
        "finite_lifetimes": lengths,
        "essential_included_as_lifetime_one": include_essential,
        "l2": score,
        "l2_over_sqrt_vertex_count_minus_one": score / np.sqrt(rows + cols - 1),
    }


def layer_persistence(weights: Mapping[str, np.ndarray], *, include_essential=False):
    """Reverse edge filtration of absolute weights, scaled by one global maximum."""
    matrices = {name: _matrix(matrix) for name, matrix in weights.items()}
    if not matrices:
        raise ValueError("Expected at least one dense weight matrix")
    scale = max(float(np.abs(matrix).max()) for matrix in matrices.values()) or 1.0
    return {
        name: _persistence(np.abs(matrix) / scale, include_essential)
        for name, matrix in matrices.items()
    }


def path_bottlenecks(weights: Sequence[np.ndarray]):
    """Bottleneck of each strongest input-output path in a sequential dense graph.

    Each matrix is indexed [source, destination]. Center and standardize each
    layer, take its absolute values and scale with the global maximum.
    """
    matrices = [_matrix(matrix) for matrix in weights]
    if not matrices:
        raise ValueError("Expected at least one dense layer")
    standardized = []
    for matrix in matrices:
        std = matrix.std()
        standardized.append(np.abs(matrix - matrix.mean()) / std if std else np.zeros_like(matrix))
    scale = max(float(matrix.max()) for matrix in standardized) or 1.0
    bottlenecks = standardized[0] / scale
    for layer in standardized[1:]:
        if bottlenecks.shape[1] != layer.shape[0]:
            raise ValueError("Adjacent dense layers do not share a compatible hidden dimension")
        next_paths = np.zeros((bottlenecks.shape[0], layer.shape[1]))
        for hidden, edges in enumerate(layer / scale):
            candidate = np.minimum(bottlenecks[:, hidden, None], edges)
            np.maximum(next_paths, candidate, out=next_paths)
        bottlenecks = next_paths
    return bottlenecks


def path_persistence(weights: Sequence[np.ndarray], *, include_essential=False):
    """H0 on the DGP max-min path matrix with a declared essential-bar convention."""
    return _persistence(path_bottlenecks(weights), include_essential)
