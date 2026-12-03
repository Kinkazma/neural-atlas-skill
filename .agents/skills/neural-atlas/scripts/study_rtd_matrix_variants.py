"""Tiny reproducible experiment, not an RTD package or a GPU implementation.

It isolates two auxiliary-graph formulations described in rtd_spec.md, without
quantile normalization or the historical small-weight clipping. It compares
their H1 barcodes using the independently implemented small graph oracle.
"""
from __future__ import annotations

import importlib.util
import argparse
import itertools
import json
import math
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "small_graph_oracle", ROOT / "scripts" / "small_graph_oracle.py"
)
oracle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(oracle)


def distance_matrix(points):
    return [[math.dist(first, second) for second in points] for first in points]


def auxiliary_matrix(first, second, variant):
    if variant not in {"dense", "triangular"}:
        raise ValueError("unknown variant")
    n = len(first)
    result = [[0.0 for _ in range(2 * n)] for _ in range(2 * n)]
    for i in range(n):
        for j in range(n):
            cross = first[i][j] if variant == "dense" or i <= j else None
            result[n + i][j] = result[j][n + i] = cross
            result[n + i][n + j] = min(first[i][j], second[i][j])
    return result


def h1_record(matrix):
    result = oracle.persistent_flag_homology(matrix)
    bars = [[item["birth"], item["death"]] for item in result["diagrams"]["1"]]
    essential = sum(death is None for _, death in bars)
    total = None if essential else sum(death - birth for birth, death in bars)
    return {"h1_intervals": bars, "h1_total_length": total, "essential_h1": essential}


def compare(first, second, name, with_matrices=False):
    directional = {}
    for direction, left, right in [("xy", first, second), ("yx", second, first)]:
        variants = {}
        for variant in ["dense", "triangular"]:
            matrix = auxiliary_matrix(left, right, variant)
            variants[variant] = h1_record(matrix)
            if with_matrices:
                variants[variant]["matrix"] = matrix
        directional[direction] = variants
    equal = all(
        directional[d]["dense"]["h1_intervals"] == directional[d]["triangular"]["h1_intervals"]
        for d in ["xy", "yx"]
    )
    return {"name": name, "n_points_per_representation": len(first), "directional": directional, "barcodes_equal": equal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write JSON; stdout by default')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    line = [(float(i), 0.0) for i in range(4)]
    collapsed = [(0.0, 0.0)] * 4
    irregular = [(0.1, 0.0), (1.0, 0.2), (0.7, 1.4), (-0.2, 0.9)]
    second = [(0.1, 0.0), (0.7, 1.4), (-0.2, 0.9), (1.0, 0.2)]
    named_pairs = [
        ("identity_square", square, square),
        ("square_vs_line", square, line),
        ("square_vs_collapsed_raw", square, collapsed),
        ("irregular_single_permutation", irregular, second),
    ]
    named_results = []
    for name, x, y in named_pairs:
        named_results.append(compare(distance_matrix(x), distance_matrix(y), name, True))

    random_results = []
    for n in [4, 6, 8]:
        for seed in range(40):
            rng = random.Random(10000 * n + seed)
            x = [[rng.uniform(-1.0, 1.0) for _ in range(3)] for _ in range(n)]
            y = [[rng.uniform(-1.0, 1.0) for _ in range(2)] for _ in range(n)]
            random_results.append(compare(distance_matrix(x), distance_matrix(y), f"euclidean_n{n}_seed{seed}"))

    dx, dy = distance_matrix(irregular), distance_matrix(second)
    baseline = compare(dx, dy, "common_permutation_reference")
    permutation_failures = []
    for permutation in itertools.permutations(range(4)):
        pdx = [[dx[i][j] for j in permutation] for i in permutation]
        pdy = [[dy[i][j] for j in permutation] for i in permutation]
        result = compare(pdx, pdy, str(permutation))
        for direction in ["xy", "yx"]:
            for variant in ["dense", "triangular"]:
                if result["directional"][direction][variant]["h1_intervals"] != baseline["directional"][direction][variant]["h1_intervals"]:
                    permutation_failures.append({"permutation": list(permutation), "direction": direction, "variant": variant})

    report = {
        "schema_version": "1.0",
        "status": "executed_tiny_cpu_oracle_experiment",
        "normalization": "none",
        "historical_small_weight_clipping": False,
        "coefficient_field": 2,
        "homology_dimensions_checked": [1],
        "point_clouds_are_euclidean": True,
        "n_random_cases": len(random_results),
        "n_named_cases": len(named_results),
        "n_common_permutations": math.factorial(4),
        "named_cases": named_results,
        "random_cases": random_results,
        "different_named_cases": [case["name"] for case in named_results if not case["barcodes_equal"]],
        "different_random_cases": [case["name"] for case in random_results if not case["barcodes_equal"]],
        "common_permutation_failures": permutation_failures,
        "limits": [
            "No proof of general equivalence follows from these finite checks.",
            "Only H1 was compared, not H2 or higher dimensions.",
            "No CUDA, Metal, original RTD package or external persistence backend was executed.",
            "Matrices are unnormalized and have no near-zero clipping; these are not complete legacy RTD numerical results.",
        ],
    }
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    try:
        if args.output:
            with args.output.open('w' if args.overwrite else 'x', encoding='utf-8') as handle:
                handle.write(payload)
        else:
            print(payload, end='')
    except OSError as error:
        parser.exit(2, f'error: {error}\n')


if __name__ == "__main__":
    main()
