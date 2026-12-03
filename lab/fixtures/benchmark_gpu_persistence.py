"""Measure Metal H0/H1 reduction against Ripser on identical flag filtrations."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from rtd import auxiliary_matrix, cpu_distances, flag_diagrams
from rtd.metal_persistence import flag_persistence


def normalized_distances(features):
    matrix = cpu_distances(np.asarray(features, dtype=np.float64))
    return matrix / np.quantile(matrix, 0.9)


def r_cross(x, y):
    return auxiliary_matrix(normalized_distances(x), normalized_distances(y), "paper").astype(np.float32)


def time_once(function):
    before = perf_counter()
    result = function()
    return result, (perf_counter() - before) * 1000


def measures(durations):
    return {"median_ms": statistics.median(durations), "min_ms": min(durations), "max_ms": max(durations)}


def benchmark_case(matrix, repeat, options):
    cpu = lambda: flag_diagrams(matrix)
    gpu = lambda: flag_persistence(matrix, **options)
    reference, _ = time_once(cpu)
    initial, first_ms = time_once(gpu)
    if initial["barcodes"] != reference:
        raise RuntimeError("Metal differs from Ripser on the original float32 filtration")
    cpu_times, gpu_times = [], []
    backends = [(cpu, cpu_times), (gpu, gpu_times)]
    for step in range(repeat):
        for function, durations in backends[::(-1 if step % 2 else 1)]:
            result, duration = time_once(function)
            diagrams = result.get("barcodes", result)
            if diagrams != reference:
                raise RuntimeError("Barcode parity failed on a repeated run")
            durations.append(duration)
    return {
        "vertices": matrix.shape[0],
        "positive_length_h1_intervals": len(reference["1"]),
        "cpu": measures(cpu_times),
        "metal": measures(gpu_times),
        "first_metal_call_ms": first_ms,
        "exact_match": True,
        "metal_statistics": initial["statistics"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="*", default=[16, 32, 64])
    parser.add_argument("--skip-digits", action="store_true")
    parser.add_argument("--independent-features", action="store_true",
                        help="Use one independent 56-channel Gaussian cloud instead of a noisy projection")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or any(n < 2 for n in args.sizes) or (args.memory_mib is not None and args.memory_mib <= 0):
        parser.error("need positive repeat/memory and sizes of at least 2")
    if not args.sizes and args.skip_digits:
        parser.error("select at least one comparison")
    torch.set_num_threads(1)
    rng = np.random.default_rng(5562)
    options = {} if args.memory_mib is None else {"memory_limit_bytes": args.memory_mib * 1024**2}
    result = {
        "schema_version": "1.0", "torch": torch.__version__, "python": platform.python_version(),
        "machine": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "system": platform.mac_ver()[0], "repetitions": args.repeat, "threads_torch_cpu": 1,
        "measurement": "CPU-prepared float32 graph; Metal timing includes sorting/transfer/reduction and readback",
        "cases": [],
    }

    def run(matrix, label, provenance, **details):
        entry = {"case": label, "provenance": provenance, **details}
        try:
            entry.update(benchmark_case(matrix, args.repeat, options))
            entry["status"] = "passed"
        except (ValueError, RuntimeError, MemoryError) as error:
            entry["status"] = "failed"
            entry["reason"] = f"{type(error).__name__}: {error}"
        result["cases"].append(entry)
        print(label, entry["status"], flush=True)

    if not args.skip_digits:
        path = LAB / "evidence/fixtures/digits-001/paired-representations.json"
        source = path.read_bytes()
        data = json.loads(source)
        if data["x_ids"] != data["y_ids"] or len(data["x_ids"]) != len(set(data["x_ids"])):
            raise ValueError("expected unique paired digit observations")
        run(r_cross(data["x"], data["y"]), "DigitNet stem → channels", "observed", observations=len(data["x_ids"]),
            source=path.relative_to(LAB).as_posix(), source_sha256=hashlib.sha256(source).hexdigest())
    for size in args.sizes:
        x = rng.normal(size=(size, 64))
        if args.independent_features:
            y = rng.normal(size=(size, 56))
            label = f"paired independent Gaussians n={size}"
        else:
            y = x[:, :32] + rng.normal(0, 0.45, (size, 32))
            label = f"paired Gaussians n={size}"
        run(r_cross(x, y), label, "synthetic", observations=size, shape=[x.shape[1], y.shape[1]])
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    return 0 if all(entry["status"] == "passed" for entry in result["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
