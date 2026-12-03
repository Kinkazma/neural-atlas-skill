"""Synchronized CPU/MPS latency on real held-out DigitNet inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from digits import DigitNet, dataset


def times(model, batch, device, include_host_transfer, repeats):
    def invoke():
        x = batch.to(device) if include_host_transfer else batch
        out = model(x)
        if include_host_transfer:
            out.cpu()
        if device == "mps":
            torch.mps.synchronize()

    with torch.inference_mode():
        for _ in range(5):
            invoke()
        measurements = []
        for _ in range(repeats):
            started = time.perf_counter_ns()
            invoke()
            measurements.append((time.perf_counter_ns() - started) / 1e6)
    return {"median_ms": statistics.median(measurements), "p90_ms": float(np.percentile(measurements, 90))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = args.fixture_dir / "digits-net.pt"
    fixture = json.loads((args.fixture_dir / "digits-qualification.json").read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != fixture["checkpoint_sha256"]:
        raise ValueError("Unexpected checkpoint SHA-256")
    images, _, _, holdout, data_digest = dataset()
    if data_digest != fixture["dataset_sha256_pixels_u8_plus_targets_i64le"]:
        raise ValueError("Unexpected dataset SHA-256")
    model = DigitNet().eval()
    weights = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(weights)
    gpu = None
    if torch.backends.mps.is_available():
        gpu = DigitNet().eval().to("mps")
        gpu.load_state_dict(weights)
    results = []
    for size in (1, 32, 128):
        batch = images[holdout[:size]]
        row = {"batch_size": size, "cpu": times(model, batch, "cpu", False, 25)}
        if gpu:
            row["mps_resident"] = times(gpu, batch.to("mps"), "mps", False, 25)
            row["mps_roundtrip"] = times(gpu, batch, "mps", True, 25)
        results.append(row)
    out = {"kind": "observed", "device": "Apple MPS when available", "warmups": 5, "repeats": 25,
           "dtype": "float32", "CPU_threads": 2,
           "checkpoint_sha256": digest, "dataset_sha256": data_digest, "measurements": results}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(out, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
