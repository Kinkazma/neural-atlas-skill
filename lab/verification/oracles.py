"""Numerical controls independent of the laboratory's persistence implementations."""

from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

LAB = Path(__file__).resolve().parent.parent
SKILL = LAB.parent / ".agents/skills/neural-atlas"
DIGITS = LAB / "evidence" / "fixtures" / "digits-001" / "paired-representations.json"

spec = spec_from_file_location("pack_small_graph_oracle", SKILL / "scripts" / "small_graph_oracle.py")
oracle = module_from_spec(spec)
spec.loader.exec_module(oracle)
GPU_SOURCES = ("rtd/metal.py", "rtd/kernels.metal", "rtd/metal_persistence.py", "rtd/persistence.metal")


def source_fingerprints(*paths):
    return {name: sha256((LAB / name).read_bytes()).hexdigest() for name in paths}


def barcode(matrix):
    result = oracle.persistent_flag_homology(matrix.tolist())["diagrams"]
    return {
        dimension: [[record["birth"], record["death"]] for record in bars]
        for dimension, bars in result.items()
    }


def distances(points, quantile=None):
    count = len(points)
    matrix = np.zeros((count, count), dtype=np.float64)
    for i, j in combinations(range(count), 2):
        matrix[i, j] = matrix[j, i] = math.dist(points[i], points[j])
    if quantile is not None:
        ordered = sorted(matrix.flat)
        position = (matrix.size - 1) * quantile
        lower = math.floor(position)
        upper = math.ceil(position)
        scale = ordered[lower] * (1 - position + lower) + ordered[upper] * (position - lower)
        if scale == 0:
            raise ValueError("zero independent normalization quantile")
        matrix /= scale
    return matrix


def cross_matrix(left, right, definition):
    count = left.shape[0]
    vertices = 2 * count + (definition == "paper")
    weights = np.full((vertices, vertices), np.inf, dtype=np.float64)
    np.fill_diagonal(weights, 0)
    for i, j in combinations(range(vertices), 2):
        weight = np.inf
        if j == 2 * count:
            if i < count:
                weight = 0
        elif j < count:
            weight = left[i, j] if definition == "paper" else 0
        elif i >= count:
            weight = min(left[i - count, j - count], right[i - count, j - count])
        elif definition in ("dense", "legacy_repository") or (
            definition == "paper" and i <= j - count
        ) or (
            definition == "triangular" and i >= j - count
        ):
            weight = left[i, j - count]
        weights[i, j] = weights[j, i] = weight
    if definition == "legacy_repository":
        weights[weights < left.mean() * 1e-6] = 0
    return weights


def compare_barcodes(reference, candidate, tolerance, *, diagonal=False):
    """Compare endpoint multisets, optionally allowing numerical bars near the diagonal."""
    maximum_error = 0.0
    diagonal_matches = 0
    for dimension in ("0", "1"):
        original = sorted(birth for birth, death in reference[dimension] if death is None)
        measured = sorted(birth for birth, death in candidate[dimension] if death is None)
        if len(original) != len(measured):
            raise AssertionError(f"H{dimension} essential class count differs: {original} vs {measured}")
        essential_error = max((abs(x - y) for x, y in zip(original, measured)), default=0.0)
        if essential_error > tolerance:
            raise AssertionError(f"H{dimension} essential birth error {essential_error:g} > {tolerance:g}")

        x = np.array([bar for bar in reference[dimension] if bar[1] is not None]).reshape(-1, 2)
        y = np.array([bar for bar in candidate[dimension] if bar[1] is not None]).reshape(-1, 2)
        m, n = len(x), len(y)
        if m != n and not diagonal:
            raise AssertionError(f"H{dimension} positive finite bar count differs: {m} vs {n}")
        delta = np.abs(x[:, None] - y[None, :]).max(axis=-1)
        cost = delta
        if diagonal:
            cost = np.full((m + n, m + n), float("inf"))
            cost[:m, :n] = delta
            cost[np.arange(m), n + np.arange(m)] = (x[:, 1] - x[:, 0]) / 2
            cost[m + np.arange(n), np.arange(n)] = (y[:, 1] - y[:, 0]) / 2
            cost[m:, n:] = 0
        rows, columns = linear_sum_assignment((cost > tolerance).astype(np.uint8))
        error = float(cost[rows, columns].max(initial=0.0))
        if error > tolerance:
            raise AssertionError(
                f"H{dimension} has no barcode matching within {tolerance:g}; computed error {error:g}"
            )
        maximum_error = max(maximum_error, essential_error, error)
        diagonal_matches += sum(
            1 for i, j in zip(rows, columns) if (i < m and j >= n) or (i >= m and j < n)
        )
    return {"max_abs_endpoint_error": maximum_error, "matched_to_diagonal": diagonal_matches}


def matrix_from_edges(count, edges):
    matrix = np.full((count, count), np.inf, dtype=np.float32)
    np.fill_diagonal(matrix, 0)
    for i, j, weight in edges:
        matrix[i, j] = matrix[j, i] = weight
    return matrix


def small_graphs():
    """Generate exact float32 graphs with missing edges, weight ties and difficult H1."""
    yield "singleton", matrix_from_edges(1, [])
    yield "edgeless", matrix_from_edges(6, [])
    yield "zero_edge_and_missing_edge", matrix_from_edges(5, [(0, 1, 0), (1, 3, 1)])
    yield "essential_h1_at_zero", matrix_from_edges(4, [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 0, 0)])
    eps = np.nextafter(np.float32(1), np.float32(2))
    yield "h1_one_ulp", matrix_from_edges(4, [
        (0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (0, 2, eps), (1, 3, 2),
    ])
    yield "two_disconnected_rings", matrix_from_edges(10, [
        (base + i, base + ((i + 1) % 5), (i % 2) * 0.5) for base in (0, 5) for i in range(5)
    ])
    yield "complete_bipartite_essentials", matrix_from_edges(9, [
        (i, j, 1) for i in range(4) for j in range(4, 9)
    ])
    yield "complete_equal_weights", matrix_from_edges(20, [(i, j, 1) for i, j in combinations(range(20), 2)])
    rng = np.random.default_rng(444)
    for count in (5, 9, 14, 19):
        for replicate in range(4):
            edges = [
                (i, j, (int(rng.integers(0, 11)) / 4 if replicate % 2 else rng.uniform(0, 3)))
                for i, j in combinations(range(count), 2)
                if rng.random() < 0.70
            ]
            yield f"seed444_n{count}_trial{replicate}", matrix_from_edges(count, edges)


def paired_control():
    """Fixed distinct coordinates with stable branches for central differences."""
    rng = np.random.default_rng(99241)
    x = rng.normal(size=(6, 2))
    y = rng.normal(size=(6, 3))
    return x, y, [f"independent-{i}" for i in range(6)]
