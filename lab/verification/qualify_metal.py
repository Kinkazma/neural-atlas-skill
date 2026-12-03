"""Exercise the Metal persistence implementation against two CPU references."""

from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np

from rtd import RTDConfig, compare_representations, flag_diagrams

from .oracles import DIGITS, GPU_SOURCES, LAB, barcode, compare_barcodes, matrix_from_edges, small_graphs, source_fingerprints


def check_generators(matrix, result):
    finite = [(birth, death) for birth, death in result["barcodes"]["1"] if death is not None]
    generators = result["generators"]["1"]
    if len(finite) != len(generators):
        raise AssertionError("Generator count does not match finite H1 bar count")
    for (birth, death), (i, j, k, l) in zip(finite, generators, strict=True):
        if any(index < 0 or index >= len(matrix) for index in (i, j, k, l)):
            raise AssertionError("Critical edge index exceeds the input graph")
        if i == j or k == l or matrix[i, j] != birth or matrix[k, l] != death:
            raise AssertionError("A reported critical edge does not reconstruct the published interval")
    return len(generators)


def in_process():
    from rtd.metal_persistence import flag_persistence

    cases, generator_count = [], 0
    xor_count = 0
    start = perf_counter()
    for name, matrix in small_graphs():
        expected = barcode(matrix)
        compare_barcodes(expected, flag_diagrams(matrix), 0.0)
        result = flag_persistence(matrix)
        compare_barcodes(expected, result["barcodes"], 0.0)
        generator_count += check_generators(matrix, result)
        xors = result["statistics"].get("column_xors", 0)
        xor_count += xors
        permutation = np.roll(np.arange(len(matrix))[::-1], 1)
        permuted = flag_persistence(matrix[np.ix_(permutation, permutation)])
        compare_barcodes(expected, permuted["barcodes"], 0.0)
        cases.append({"case": name, "vertices": len(matrix), "essential_h1": sum(death is None for _, death in expected["1"]),
                      "finite_h1": sum(death is not None for _, death in expected["1"]), "column_xors": xors})
    assert xor_count > 0
    # The bipartite graph first has no triangles and creates (n-1)^2 H1 classes.
    # A clique added in the first part at weight 2 fills all these cycles.
    for part in (7, 9, 10, 48):
        edges = [(i, j, 1) for i in range(part) for j in range(part, 2 * part)]
        edges.extend((i, j, 2) for i, j in combinations(range(part), 2))
        matrix = matrix_from_edges(2 * part, edges)
        expected = barcode(matrix) if len(matrix) <= 20 else flag_diagrams(matrix)
        finite_h1 = (part - 1) ** 2
        assert expected["1"] == [[1.0, 2.0]] * finite_h1
        result = flag_persistence(matrix)
        compare_barcodes(expected, result["barcodes"], 0.0)
        generator_count += check_generators(matrix, result)
        statistics = result["statistics"]
        assert statistics["projected_words_per_row"] >= (finite_h1 + 31) // 32
        assert statistics["residual_pairs"] == finite_h1
        cases.append({"case": f"late_bipartite_fill_{part}", "vertices": len(matrix),
                      "statistics": statistics})
    # Disconnected sparse cycles across common word and tile boundaries.
    # Chords tie with zero or unit edges on purpose.
    for count in (31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257):
        edges = [(i, (i + 1) % count, 0 if i % 7 == 0 else 1) for i in range(count)]
        edges.extend((i, i + 2, 1) for i in range(0, count - 2, 3))
        matrix = matrix_from_edges(count, edges)
        result = flag_persistence(matrix)
        compare_barcodes(flag_diagrams(matrix), result["barcodes"], 0.0)
        generator_count += check_generators(matrix, result)
        cases.append({"case": f"stride_{count}", "vertices": count,
                      "statistics": result["statistics"]})

    budget_matrix = matrix_from_edges(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)])
    try:
        flag_persistence(budget_matrix, memory_limit_bytes=1)
    except (MemoryError, ValueError, RuntimeError) as error:
        budget_error = str(error)
        if not any(text in budget_error.lower() for text in ("budget", "limit", "memory", "workspace")):
            raise
    else:
        raise AssertionError("The forced Metal reducer did not honor its memory limit")
    try:
        import torch

        with patch.object(torch.backends.mps, "is_available", return_value=False):
            flag_persistence(budget_matrix)
    except (ImportError, RuntimeError, ValueError) as error:
        disabled_error = str(error)
        if not any(backend in disabled_error.lower() for backend in ("mps", "metal", "gpu")):
            raise
    else:
        raise AssertionError("The forced Metal reducer accepted execution with MPS disabled")

    return {"cases": cases, "generator_endpoints_checked": generator_count,
            "memory_limit_error": budget_error, "forced_metal_unavailable_error": disabled_error,
            "small_graph_suite_residual_column_xors": xor_count,
            "seconds": perf_counter() - start,
            "oracle_equal_weight_graphs": 27, "cpu_reference_boundary_graphs": 13}


def validate_digit_result(cpu, gpu):
    if gpu["status"] != "passed" or "metal" not in gpu["backends"]["persistence"].lower():
        raise AssertionError("The DigitNet GPU call did not identify Metal persistence")
    if cpu["pairing"] != gpu["pairing"] or len(cpu["draws"]) != len(gpu["draws"]):
        raise AssertionError("CPU and GPU results describe different paired observations")
    checks = []
    for a, b in zip(cpu["draws"], gpu["draws"], strict=True):
        if a["indices"] != b["indices"] or a["sample_ids"] != b["sample_ids"]:
            raise AssertionError("CPU and GPU draws use different paired inputs")
        for expected, measured in zip(a["directions"], b["directions"], strict=True):
            checks.append(compare_barcodes(expected["barcodes"], measured["barcodes"], 4e-6, diagonal=True))
    deviation = abs(cpu["score"] - gpu["score"])
    if deviation > 4e-5:
        raise AssertionError(f"Aggregate GPU score error {deviation:g} exceeds 4e-5")
    return {"cpu_score": cpu["score"], "gpu_score": gpu["score"], "score_absolute_delta": deviation,
            "max_abs_endpoint_error": max(check["max_abs_endpoint_error"] for check in checks),
            "matched_to_diagonal": sum(check["matched_to_diagonal"] for check in checks),
            "effective_backends": gpu["backends"], "schema_version": gpu["schema_version"]}


def real_digits():
    raw = DIGITS.read_bytes()
    points = json.loads(raw)
    ids = points["x_ids"]
    if ids != points["y_ids"] or len(ids) != 40:
        raise AssertionError("Expected 40 paired held-out DigitNet feature rows")
    inputs = (points["x"], points["y"], ids, ids)
    cpu_config = RTDConfig(backend="cpu", persistence_backend="cpu")
    cpu = compare_representations(*inputs, cpu_config, evidence_ids=["digits-heldout"])
    # Isolate reduction with CPU distance computation, then check the GPU distance chain.
    same_precision = RTDConfig(backend="cpu", persistence_backend="metal")
    reduced = compare_representations(*inputs, same_precision, evidence_ids=["digits-heldout"])
    isolated = validate_digit_result(cpu, reduced)
    if isolated["score_absolute_delta"] or isolated["max_abs_endpoint_error"]:
        raise AssertionError("Equal finite-weight filtrations should reproduce the CPU barcode exactly")

    command = [sys.executable, "-B", "-m", "rtd", "--input", str(DIGITS.relative_to(LAB)),
               "--backend", "metal", "--persistence", "metal"]
    probe = subprocess.run(command, capture_output=True, encoding="utf-8", cwd=LAB,
                           env=os.environ | {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}, check=True, timeout=45)
    direct = validate_digit_result(cpu, json.loads(probe.stdout))
    return {"source": DIGITS.relative_to(LAB).as_posix(), "sha256": sha256(raw).hexdigest(),
            "n_observations": len(ids), "isolated_reduction": isolated,
            "metal_distance_and_persistence_cli": direct, "command": command}


def standalone_cli():
    # The omitted diagonal must remain absent at every finite filtration value.
    matrix = [[0, 1, None, 1], [1, 0, 1, 2], [None, 1, 0, 1], [1, 2, 1, 0]]
    expected = {"0": [[0, 1]] * 3 + [[0, None]], "1": [[1, None]]}
    with tempfile.TemporaryDirectory(prefix="ph-cli-", dir=LAB / "evidence" / "qualification") as directory:
        source = Path(directory) / "sparse-square.json"
        source.write_text(json.dumps({"matrix": matrix}), encoding="utf-8")
        command = [str(LAB / "atlas-lab"), "ph", "--input", str(source), "--backend", "metal",
                   "--threshold", "1", "--verify-cpu", "--memory-mib", "32"]
        completed = subprocess.run(command, cwd=LAB, capture_output=True, encoding="utf-8", check=True, timeout=45)
        result = json.loads(completed.stdout)
        assert result["parity"]["exact_float32_barcode_match"] is True
        assert result["input_sha256"] == sha256(source.read_bytes()).hexdigest()
        assert result["finite_edges"] == 4 and result["threshold"] == 1
        assert result["backends"]["reduction"] == "metal_gpu_f2"
        compare_barcodes(expected, result["barcodes"], 0.0)
        return {"matrix": matrix, "threshold": 1, "barcodes": result["barcodes"],
                "observed_backend": result["backends"]["reduction"], "verified_float32_cpu": True}


def main():
    paths = (*GPU_SOURCES, "rtd/__init__.py", "rtd/__main__.py", "ph.py")
    hashes = source_fingerprints(*paths)
    results = {"gpu_persistence": in_process(), "observed_digitnet": real_digits(), "standalone_cli": standalone_cli(),
               "source_sha256": hashes}
    assert hashes == source_fingerprints(*paths)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
