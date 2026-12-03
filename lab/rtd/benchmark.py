"""Benchmark CPU and GPU stages for the published paired RTD construction."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
from time import perf_counter

import numpy as np
from ripser import ripser  # Eager import to isolate the first computational call.
import torch

from . import RTDConfig, auxiliary_matrix, compare_representations, cpu_distances
from .metal import apparent_pairs, device_distances, require_mps, shader_library

SEED = 20261128
BACKENDS = ("cpu", "mps", "metal")


def _system_value(command):
    return subprocess.check_output(command, text=True).strip()


def _summary(values):
    return {
        "median": median(values),
        "min": min(values),
        "max": max(values),
        "interquartile_range": float(np.quantile(values, .75) - np.quantile(values, .25)),
    }


def _timing(result, elapsed):
    draw = result["draws"][0]
    stages = {
        "total": elapsed,
        "distance_preparation_compute_and_transfer": draw["timing"]["distances_seconds"],
        "normalization": draw["timing"]["normalization_seconds"],
    }
    for name in ("filtration", "persistence"):
        stages[name] = sum(d["timing"][name + "_seconds"] for d in draw["directions"])
    return stages


def channels_profile(n, channels, repetitions, rng):
    x = rng.standard_normal((n, channels))
    y = np.concatenate((x[:, ::2], rng.standard_normal((n, 24))), axis=1)
    ids = [f"paired-{i}" for i in range(n)]
    records = {name: [] for name in BACKENDS}
    scores = {}
    for iteration in range(repetitions + 2):
        for name in BACKENDS[iteration % 3:] + BACKENDS[:iteration % 3]:
            torch.mps.synchronize()
            start = perf_counter()
            result = compare_representations(
                x, y, ids, ids,
                RTDConfig(backend=name),
                evidence_ids=["rtd_benchmark_deterministic_synthetic"],
            )
            torch.mps.synchronize()
            elapsed = perf_counter() - start
            if result["status"] != "passed":
                raise RuntimeError(result["reason"])
            if iteration >= 2:
                records[name].append(_timing(result, elapsed))
            scores[name] = result["score"]
    cpu64 = cpu_distances(x)
    centered = torch.from_numpy((x - x[0]).astype(np.float32))
    cpu32 = torch.cdist(centered, centered, compute_mode="donot_use_mm_for_euclid_dist").numpy()
    mps = device_distances(x, custom=False)
    metal = device_distances(x, custom=True)
    matrix = auxiliary_matrix(cpu64, cpu_distances(y), "paper")
    pair_timings = []
    for _ in range(repetitions + 2):
        torch.mps.synchronize()
        start = perf_counter()
        pairs = apparent_pairs(matrix)
        torch.mps.synchronize()
        pair_timings.append(perf_counter() - start)
    return {
        "n": n,
        "dimensions": [x.shape[1], y.shape[1]],
        "score_by_backend": scores,
        "distance_max_absolute_errors": {
            "cpu_float64_vs_cpu_float32": float(np.max(np.abs(cpu64 - cpu32))),
            "cpu_float32_vs_mps_float32": float(np.max(np.abs(cpu32 - mps))),
            "cpu_float32_vs_metal_float32": float(np.max(np.abs(cpu32 - metal))),
        },
        "seconds": {
            backend: {
                stage: _summary([record[stage] for record in records[backend]])
                for stage in records[backend][0]
            }
            for backend in BACKENDS
        },
        "apparent_pairs_prototype": {
            "n_matches": len(pairs),
            "seconds_including_host_transfer_and_python_conversion": _summary(pair_timings[2:]),
        },
        "memory_snapshot": {
            "process_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
            "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--channels", type=int, nargs="+", default=[64, 512])
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    require_mps()
    torch.set_num_threads(1)
    torch.mps.synchronize()
    start = perf_counter()
    shader_library()
    compile_seconds = perf_counter() - start
    start = perf_counter()
    device_distances(np.zeros((32, 64)), custom=True)
    torch.mps.synchronize()
    first_dispatch_seconds = perf_counter() - start
    start = perf_counter()
    device_distances(np.zeros((32, 64)), custom=False)
    torch.mps.synchronize()
    first_mps_seconds = perf_counter() - start
    rng = np.random.default_rng(SEED)
    observations = []
    for n in args.sizes:
        for channels in args.channels:
            observations.append(channels_profile(n, channels, args.repetitions, rng))
    report = {
        "provenance": "synthetic_activation_like_matrices",
        "definition": RTDConfig().definition,
        "seed": SEED,
        "warmups": 2,
        "repetitions": args.repetitions,
        "hardware": {
            "architecture": platform.machine(),
            "model": _system_value(["sysctl", "-n", "hw.model"]),
            "chip": _system_value(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "memory_bytes": int(_system_value(["sysctl", "-n", "hw.memsize"])),
            "macos": platform.mac_ver()[0],
        },
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "torch", "ripser")},
        "torch_cpu_threads": torch.get_num_threads(),
        "timing_unit": "seconds",
        "initialization": {
            "native_metal_library_compile_or_cache_load": compile_seconds,
            "first_metal_distance_including_dispatch_conversion": first_dispatch_seconds,
            "first_standard_mps_distance_including_dispatch_conversion": first_mps_seconds,
            "excluded": ["Python process launch", "library imports", "initial device discovery"],
        },
        "observations": observations,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
