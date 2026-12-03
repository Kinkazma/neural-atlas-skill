"""Reproduce MPS/Metal fit, resume, evaluate and encode in fresh CLI processes."""

from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import tempfile

import torch

from .oracles import GPU_SOURCES, LAB, source_fingerprints

QUALIFICATION = LAB / "evidence" / "qualification"
FIT_ARGUMENTS = [
    "--dataset", "digits", "--device", "mps", "--generators", "metal", "--epochs", "3",
    "--warmup-epochs", "1", "--every-n-batches", "20", "--batch-size", "32",
    "--eval-examples", "30", "--depth", "2", "--width", "16", "--latent-dim", "3",
    "--gradient", "ordinary", "--seed", "997",
]


def execute(command, *arguments, check=True):
    arguments = [str(value) for value in arguments]
    result = subprocess.run([str(LAB / "atlas-lab"), "rtdae", command, *arguments],
                            cwd=LAB, capture_output=True, encoding="utf-8", timeout=120)
    if not check:
        return result
    if result.returncode:
        raise RuntimeError(f"RTD-AE {command} exited {result.returncode}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def exact_tree(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, torch.Tensor):
        return first.dtype == second.dtype and torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(exact_tree(first[key], second[key]) for key in first)
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(exact_tree(x, y) for x, y in zip(first, second))
    return first == second


def fit_resume(directory):
    full_path = directory / "full.pt"
    prefix_path = directory / "prefix.pt"
    resumed_path = directory / "resumed.pt"
    direct = execute("fit", *FIT_ARGUMENTS, "--output", full_path)
    prefix_arguments = FIT_ARGUMENTS.copy()
    prefix_arguments[prefix_arguments.index("--epochs") + 1] = "1"
    prefix = execute("fit", *prefix_arguments, "--output", prefix_path)
    resumed = execute("resume", "--checkpoint", prefix_path, "--epochs", "2", "--output", resumed_path)

    assert direct["model_sha256"] == resumed["model_sha256"]
    assert direct["evaluation"] == resumed["evaluation"]
    assert direct["epochs_completed"] == resumed["epochs_completed"] == 3
    assert prefix["epochs_completed"] == 1 and prefix["history"][0]["topology_batches"] == 0
    assert all(epoch["topology_batches"] > 0 for epoch in resumed["history"][1:])
    direct_state = torch.load(full_path, weights_only=True, map_location="cpu")
    resumed_state = torch.load(resumed_path, weights_only=True, map_location="cpu")
    assert exact_tree(direct_state["model"], resumed_state["model"])
    assert exact_tree(direct_state["optimizer"], resumed_state["optimizer"])
    assert direct["checkpoint_sha256"] == sha256(full_path.read_bytes()).hexdigest()
    assert resumed["checkpoint_sha256"] == sha256(resumed_path.read_bytes()).hexdigest()

    fresh_eval = execute("evaluate", "--checkpoint", resumed_path)
    assert fresh_eval["evaluation"] == resumed["evaluation"]
    assert fresh_eval["dataset"] == direct["dataset"]
    assert fresh_eval["evaluation"]["topology"]["device"] == "mps"
    assert fresh_eval["dataset"]["provenance"] == "observed"
    assert fresh_eval["dataset"]["train_count"] == 1437
    assert fresh_eval["dataset"]["holdout_count"] == 360
    assert fresh_eval["evaluation"]["mse_examples"] == 360
    assert fresh_eval["evaluation"]["topology_examples"] == 30
    assert all(
        term["generator_engine"] == "metal"
        for direction in fresh_eval["evaluation"]["topology"]["directions"]
        for term in direction["terms"]
    )

    encoded = execute("encode", "--checkpoint", resumed_path, "--reconstruct")
    assert encoded["ids"] == fresh_eval["dataset"]["topology_holdout_ids"]
    assert len(encoded["latents"]) == 30 and all(len(row) == 3 for row in encoded["latents"])
    assert len(encoded["reconstructions"]) == 30 and all(len(row) == 64 for row in encoded["reconstructions"])
    assert math.isfinite(encoded["latent_scale"])
    duplicate_output = execute("resume", "--checkpoint", prefix_path, "--epochs", "2",
                               "--output", resumed_path, check=False)
    assert duplicate_output.returncode != 0 and "exists" in duplicate_output.stderr
    assert resumed["checkpoint_sha256"] == sha256(resumed_path.read_bytes()).hexdigest()

    def concise_eval(evaluation):
        return {
            key: evaluation[key] for key in ("mse", "mse_examples", "topology_examples", "topology_objective",
                                             "distance_spearman", "neighbor_retention")
        }

    return {
        "model_sha256": resumed["model_sha256"], "dataset": fresh_eval["dataset"],
        "binary_model_tensors_match": True, "binary_optimizer_state_matches": True,
        "repeat_evaluation_matches": True, "overwrite_rejected_without_artifact_change": True,
        "completed_epochs": resumed["epochs_completed"],
        "topology_batches_per_epoch": [epoch["topology_batches"] for epoch in resumed["history"]],
        "device": "mps", "generator_engine": "metal",
        "epoch_one_evaluation": concise_eval(prefix["evaluation"]),
        "final_evaluation": concise_eval(fresh_eval["evaluation"]),
        "encode_shape": [len(encoded["latents"]), len(encoded["latents"][0])],
        "reconstruction_shape": [len(encoded["reconstructions"]), len(encoded["reconstructions"][0])],
    }


def main():
    copyable_path = "evidence/qualification/digits-rtdae-local.pt"
    paths = (*GPU_SOURCES, "atlas-lab", "rtdae/__main__.py", "rtdae/model.py", "rtdae/training.py", "rtdae/topology.py")
    hashes = source_fingerprints(*paths)
    with tempfile.TemporaryDirectory(prefix="rtdae-replay-", dir=QUALIFICATION) as temporary:
        report = fit_resume(Path(temporary))
    report["example_commands"] = {
        "Entraîner sur les chiffres manuscrits": ["./atlas-lab", "rtdae", "fit", *FIT_ARGUMENTS, "--output", copyable_path],
        "Évaluer le checkpoint": ["./atlas-lab", "rtdae", "evaluate", "--checkpoint", copyable_path],
    }
    assert hashes == source_fingerprints(*paths)
    report["source_sha256"] = hashes
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
