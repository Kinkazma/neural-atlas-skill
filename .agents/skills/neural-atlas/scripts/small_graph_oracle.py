#!/usr/bin/env python3
"""Small independent F2 persistence oracle for filtered flag graphs.

This is a validation oracle, NOT a complete RTD implementation or a production
persistence engine. It enumerates vertices, edges and triangles, then reduces
boundary columns over F2. It reports ordinary H0 and H1 only. Higher simplices
cannot change H0/H1; H2 is deliberately not reported.

All vertices enter at filtration 0. Off-diagonal non-negative weights determine
edge filtrations. A triangle enters at the maximum of its three edge weights.
An explicit zero is an edge. None (JSON null) or positive infinity means an
absent edge, including at the end of the finite filtration. Inputs need not
satisfy the triangle inequality. Equal filtrations are ordered by dimension
(faces first), then lexicographically by vertices. No rounding or epsilon is
introduced. Essential intervals have death=None in Python and null in JSON.

The default and hard cap are 20 vertices. This intentionally tiny bound prevents
using the oracle in place of Ripser. No external packages are required.

CLI examples:
  python small_graph_oracle.py --input matrix.json
  python small_graph_oracle.py --input matrix.json --output diagram.json

JSON input is either a square array or {"matrix": [...]}.
Non-standard JSON NaN/Infinity literals are rejected; use null for missing edges.
Existing output files are never overwritten unless --overwrite is supplied.

Mathematical references (algorithm implemented independently):
  Zomorodian & Carlsson, Computing Persistent Homology (2005),
  https://doi.org/10.1007/s00454-004-1146-y
  Barannikov et al. (2022), Appendix A (simplicial chains over F2),
  https://proceedings.mlr.press/v162/barannikov22a/barannikov22a.pdf
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import itertools
import json
import math
from numbers import Real
from pathlib import Path
import sys
from typing import Any


HARD_MAX_VERTICES = 20
ENGINE_VERSION = "1.0.0"


def _weight(value: Any, row: int, column: int) -> float:
    if value is None:
        return math.inf
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"weight ({row}, {column}) must be a real number or null")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"weight ({row}, {column}) cannot be represented") from exc
    if math.isnan(number) or number < 0:
        raise ValueError(f"weight ({row}, {column}) must be non-negative, not NaN")
    return number


def validate_matrix(matrix: Any, max_vertices: int = HARD_MAX_VERTICES) -> list[list[float]]:
    """Validate without silently symmetrizing, scaling or deleting zero edges."""
    if isinstance(max_vertices, bool) or not isinstance(max_vertices, int):
        raise ValueError("max_vertices must be an integer")
    if not 1 <= max_vertices <= HARD_MAX_VERTICES:
        raise ValueError(f"max_vertices must be between 1 and {HARD_MAX_VERTICES}")
    if not isinstance(matrix, Sequence) or isinstance(matrix, (str, bytes)):
        raise ValueError("matrix must be a square sequence of rows")
    n = len(matrix)
    if not 1 <= n <= max_vertices:
        raise ValueError(f"matrix must have 1 to {max_vertices} vertices; received {n}")
    result = []
    for i, row in enumerate(matrix):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != n:
            raise ValueError(f"matrix must be square; row {i} has invalid shape")
        result.append([_weight(value, i, j) for j, value in enumerate(row)])
    for i in range(n):
        if result[i][i] != 0.0:
            raise ValueError(f"diagonal ({i}, {i}) must be exactly zero")
        for j in range(i):
            if result[i][j] != result[j][i]:
                raise ValueError(f"matrix is asymmetric at ({i}, {j}) and ({j}, {i})")
    return result


def persistent_flag_homology(
    matrix: Any,
    *,
    max_vertices: int = HARD_MAX_VERTICES,
    include_zero_length: bool = False,
) -> dict[str, Any]:
    """Return finite and essential H0/H1 intervals and critical simplex pairs.

    Birth/death simplex representatives can vary under a permutation or a tie
    even when the barcodes agree. For comparison, use the multiset of interval
    endpoints, with an explicitly chosen numerical tolerance outside this oracle.
    """
    weights = validate_matrix(matrix, max_vertices)
    if not isinstance(include_zero_length, bool):
        raise ValueError("include_zero_length must be bool")
    n = len(weights)
    # Each record is (filtration value, dimension, ordered vertex tuple).
    simplices: list[tuple[float, int, tuple[int, ...]]] = [
        (0.0, 0, (i,)) for i in range(n)
    ]
    for i, j in itertools.combinations(range(n), 2):
        if math.isfinite(weights[i][j]):
            simplices.append((weights[i][j], 1, (i, j)))
    for i, j, k in itertools.combinations(range(n), 3):
        value = max(weights[i][j], weights[i][k], weights[j][k])
        if math.isfinite(value):
            simplices.append((value, 2, (i, j, k)))
    simplices.sort(key=lambda item: (item[0], item[1], item[2]))
    simplex_index = {vertices: index for index, (_, _, vertices) in enumerate(simplices)}

    pivot_columns: dict[int, int] = {}
    death_of: dict[int, int] = {}
    positive_columns: list[int] = []
    xor_operations = 0
    for column_index, (_, dimension, vertices) in enumerate(simplices):
        boundary = 0
        if dimension > 0:
            for face in itertools.combinations(vertices, dimension):
                boundary ^= 1 << simplex_index[face]
        # XOR is addition over F2. Each iteration strictly lowers the pivot.
        while boundary:
            pivot = boundary.bit_length() - 1
            previous_column = pivot_columns.get(pivot)
            if previous_column is None:
                break
            boundary ^= previous_column
            xor_operations += 1
        if boundary:
            pivot = boundary.bit_length() - 1
            pivot_columns[pivot] = boundary
            death_of[pivot] = column_index
        else:
            positive_columns.append(column_index)

    diagrams: dict[str, list[dict[str, Any]]] = {"0": [], "1": []}
    omitted_zero_length = {"0": 0, "1": 0}
    for birth_index in positive_columns:
        birth, dimension, birth_simplex = simplices[birth_index]
        if dimension > 1:
            continue
        death_index = death_of.get(birth_index)
        death = None if death_index is None else simplices[death_index][0]
        if death is not None and death < birth:
            raise RuntimeError("internal filtration ordering error")
        if death == birth and not include_zero_length:
            omitted_zero_length[str(dimension)] += 1
            continue
        diagrams[str(dimension)].append({
            "birth": birth,
            "death": death,
            "birth_simplex": list(birth_simplex),
            "death_simplex": None if death_index is None else list(simplices[death_index][2]),
        })
    for intervals in diagrams.values():
        intervals.sort(key=lambda item: (
            item["birth"],
            math.inf if item["death"] is None else item["death"],
            item["birth_simplex"],
        ))

    return {
        "schema_version": "1.0",
        "engine": "small_graph_oracle",
        "engine_version": ENGINE_VERSION,
        "purpose": "tiny_cpu_validation_oracle_not_a_complete_rtd_implementation",
        "coefficient_field": 2,
        "homology_dimensions": [0, 1],
        "homology_convention": "ordinary",
        "interval_convention": "[birth,death)",
        "vertex_birth": 0.0,
        "missing_edge_encoding": "null_or_positive_infinity",
        "simplex_tie_order": "filtration_then_dimension_then_lexicographic_vertices",
        "n_vertices": n,
        "simplex_counts": {
            str(dim): sum(1 for _, d, _ in simplices if d == dim) for dim in range(3)
        },
        "boundary_xor_operations": xor_operations,
        "include_zero_length": include_zero_length,
        "omitted_zero_length": omitted_zero_length,
        "diagrams": diagrams,
    }


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}; use null for missing edges")


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number overflow; use null for missing edges")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="JSON file, or '-' for stdin")
    parser.add_argument("--output", default="-", help="JSON output file, or '-' for stdout")
    parser.add_argument("--max-vertices", type=int, default=HARD_MAX_VERTICES)
    parser.add_argument("--include-zero-length", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="explicitly permit replacing an existing output")
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
        document = json.loads(raw, parse_constant=_reject_json_constant, parse_float=_finite_json_float)
        if isinstance(document, dict):
            if "matrix" not in document:
                raise ValueError("input object must contain a matrix field")
            matrix = document["matrix"]
        else:
            matrix = document
        result = persistent_flag_homology(
            matrix,
            max_vertices=args.max_vertices,
            include_zero_length=args.include_zero_length,
        )
        rendered = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if args.output == "-":
            sys.stdout.write(rendered)
        else:
            mode = "w" if args.overwrite else "x"
            with Path(args.output).open(mode, encoding="utf-8") as handle:
                handle.write(rendered)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"small_graph_oracle: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
