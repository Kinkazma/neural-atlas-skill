"""Check the RTD-AE CLI resume and encoding contracts on the frozen ring fixture."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from .training import load_checkpoint


def _run(*arguments):
    command = [sys.executable, "-m", "rtdae", *(str(item) for item in arguments)]
    return json.loads(subprocess.check_output(command, text=True))


def qualify(continuous: Path, work: Path) -> dict:
    # These settings are the same as the continuous eight-epoch ring
    # qualification. Only the epoch boundary and exact output paths differ.
    train = (
        "fit", "--dataset", "toy", "--device", "cpu", "--generators", "cpu", "--warmup-epochs", 2,
        "--batch-size", 24, "--gradient", "repository", "--distance-scaling", "repository",
        "--learned-scale", "--topology-weight", .02,
    )
    half_file, resumed_file = work / "first.pt", work / "resumed.pt"
    first = _run(*train, "--epochs", 4, "--output", half_file)
    resumed = _run("resume", "--checkpoint", half_file, "--epochs", 4, "--output", resumed_file)
    expected, configuration = load_checkpoint(continuous)
    actual, actual_config = load_checkpoint(resumed_file)
    assert first["epochs_completed"] == 4
    assert actual_config == configuration
    assert actual["epochs_completed"] == expected["epochs_completed"] == 8
    assert actual["model_sha256"] == expected["model_sha256"]
    assert actual["evaluation"] == expected["evaluation"]
    for expected_entry, actual_entry in zip(expected["history"], actual["history"], strict=True):
        assert {k: v for k, v in expected_entry.items() if k != "seconds"} == {
            k: v for k, v in actual_entry.items() if k != "seconds"
        }
    optimizer = actual["optimizer"]
    assert optimizer["param_groups"] == expected["optimizer"]["param_groups"]
    for key, state in optimizer["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, expected["optimizer"]["state"][key][name], atol=0, rtol=0)

    evaluation = _run("evaluate", "--checkpoint", resumed_file)
    assert evaluation["evaluation"] == expected["evaluation"]
    encoding = _run("encode", "--checkpoint", resumed_file, "--reconstruct")
    assert encoding["ids"] == expected["dataset"]["topology_holdout_ids"]
    latents = np.asarray(encoding["latents"])
    reconstructed = np.asarray(encoding["reconstructions"])
    assert latents.shape == (40, 2) and np.isfinite(latents).all()
    assert reconstructed.shape == (40, 5) and np.isfinite(reconstructed).all()
    return {
        "contract": "sherloq.rtdae.roundtrip.v1",
        "provenance": "synthetic",
        "continuous_checkpoint_sha256": hashlib.sha256(continuous.read_bytes()).hexdigest(),
        "epoch_schedule": [4, 4],
        "model_sha256": resumed["model_sha256"],
        "exact_model_match": True,
        "exact_optimizer_match": True,
        "exact_metrics_match": True,
        "encoding_checks": {
            "ids_preserved": True,
            "latent_shape": list(latents.shape),
            "reconstruction_shape": list(reconstructed.shape),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix=".rtdae-roundtrip-", dir=args.continuous.parent) as folder:
        result = qualify(args.continuous, Path(folder))
    content = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content)
    print(content, end="")


if __name__ == "__main__":
    main()
