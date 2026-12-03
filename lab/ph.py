"""Standalone Vietoris–Rips/weighted flag persistence in H0 and H1 over F2."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from rtd import cpu_distances, flag_diagrams


def _real_array(values, label):
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{label} must contain real numbers")
    return np.asarray(array, dtype=np.float64)


def _matrix(weights):
    matrix = _real_array(weights, "matrix")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not len(matrix):
        raise ValueError("matrix must be nonempty and square")
    if np.isnan(matrix).any() or (matrix < 0.0).any():
        raise ValueError("matrix weights must be nonnegative, with +infinity for absent edges")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("matrix must be symmetric")
    if np.any(np.diag(matrix)):
        raise ValueError("matrix must have a zero diagonal")
    return matrix


def _point_distances(points, max_vertices):
    array = _real_array(points, "points")
    if array.ndim != 2 or 0 in array.shape or not np.isfinite(array).all():
        raise ValueError("points must be a nonempty finite observation-by-feature array")
    if max_vertices is not None and len(array) > max_vertices:
        raise ValueError(f"Metal persistence supports at most {max_vertices} vertices")
    return cpu_distances(array)


def persistent_homology(
    *,
    points=None,
    weights=None,
    backend: str = "cpu",
    threshold: float | None = None,
    verify_cpu: bool = False,
    memory_limit_bytes: int | None = None,
) -> dict:
    """Compute ordinary flag persistence H0/H1 on one cloud or weight matrix.

    All vertices enter at zero. A zero off-diagonal weight is an edge, while
    positive infinity denotes absence. Both reducers use float32 edge weights.
    Supplying a threshold excludes edges above it and retains surviving bars
    with null deaths in the JSON representation.
    """
    if (points is None) == (weights is None):
        raise ValueError("supply exactly one of points and weights")
    if backend not in {"cpu", "metal"}:
        raise ValueError("backend must be cpu or metal")
    if verify_cpu and backend != "metal":
        raise ValueError("verify_cpu compares the Metal result against CPU")
    if memory_limit_bytes is not None and (
        backend != "metal" or type(memory_limit_bytes) is not int or memory_limit_bytes <= 0
    ):
        raise ValueError("memory_limit_bytes must be a positive integer for Metal")
    if threshold is not None and (
        isinstance(threshold, (str, bool)) or not math.isfinite(threshold) or threshold < 0.0
    ):
        raise ValueError("threshold must be finite and nonnegative")

    max_vertices = None
    if backend == "metal":
        from rtd.metal_persistence import MAX_VERTICES, flag_persistence

        max_vertices = MAX_VERTICES
    started = perf_counter()
    matrix = _point_distances(points, max_vertices) if points is not None else _matrix(weights)
    if max_vertices is not None and len(matrix) > max_vertices:
        raise ValueError(f"Metal persistence supports at most {max_vertices} vertices")
    if threshold is not None:
        matrix = np.where(matrix > threshold, np.inf, matrix)
    finite = np.isfinite(matrix)
    if np.max(matrix, where=finite, initial=0.0) > np.finfo(np.float32).max:
        raise ValueError("matrix weights exceed float32 filtration range")
    prepared = perf_counter()
    if backend == "metal":
        options = {} if memory_limit_bytes is None else {"memory_limit_bytes": memory_limit_bytes}
        reduction = flag_persistence(matrix, **options)
        effective = "metal_gpu_f2"
    else:
        reduction = {"barcodes": flag_diagrams(matrix)}
        effective = "ripser.py_cpu_f2"
    elapsed = perf_counter()
    result = {
        "schema_version": "1.0",
        "input_kind": "euclidean_points" if points is not None else "weighted_flag_matrix",
        "vertices": len(matrix),
        "finite_edges": (int(np.count_nonzero(finite)) - len(matrix)) // 2,
        "threshold": threshold,
        "field": 2,
        "dimensions": [0, 1],
        "filtration_dtype": "float32",
        "backends": {
            "requested": backend,
            "reduction": effective,
            "distances": "scipy_cpu_float64" if points is not None else None,
        },
        "timing_seconds": {"prepare": prepared - started, "persistence": elapsed - prepared},
        **reduction,
    }
    if verify_cpu:
        reference = flag_diagrams(matrix)
        if reference != result["barcodes"]:
            raise RuntimeError("Metal and CPU barcodes differ on the same float32 filtration")
        result["parity"] = {"reference": "ripser.py_cpu_f2", "exact_float32_barcode_match": True}
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON number {value}; use null for absent matrix edges")


def _matrix_from_json(rows):
    if not isinstance(rows, list) or not all(isinstance(row, list) for row in rows):
        raise ValueError("matrix must be an array of rows")
    if any(value is not None and type(value) not in (int, float) for row in rows for value in row):
        raise ValueError("matrix values must be numbers or null for an absent edge")
    return [[math.inf if value is None else value for value in row] for row in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="JSON object with points or matrix; matrix null means absent edge")
    parser.add_argument("--backend", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--threshold", type=float, help="Keep edges at or below this weight")
    parser.add_argument("--verify-cpu", action="store_true",
                        help="Compare Metal barcodes to the CPU reference on the same filtration")
    parser.add_argument("--memory-mib", type=int, help="Limit the Metal workspace in MiB")
    parser.add_argument("--output", type=Path, help="Write a new JSON file")
    args = parser.parse_args(argv)
    try:
        source = args.input.read_bytes()
        data = json.loads(source, parse_constant=_invalid_constant)
        if not isinstance(data, dict) or len({"points", "matrix"} & data.keys()) != 1:
            raise ValueError("input must be a JSON object with exactly one of points and matrix")
        result = persistent_homology(
            points=data["points"] if "points" in data else None,
            weights=_matrix_from_json(data["matrix"]) if "matrix" in data else None,
            backend=args.backend,
            threshold=args.threshold,
            verify_cpu=args.verify_cpu,
            memory_limit_bytes=args.memory_mib * 1024**2 if args.memory_mib is not None else None,
        )
        result["input_sha256"] = hashlib.sha256(source).hexdigest()
        rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            sys.stdout.write(rendered)
        else:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(rendered)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, OverflowError) as error:
        parser.exit(2, f"ph: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
