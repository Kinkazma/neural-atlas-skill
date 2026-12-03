"""Analyze the same balanced held-out digits used by the RTD fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from digits import DigitNet, dataset
import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "atlas"))
from observe import export_observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    base = args.fixture_dir.resolve()
    qualification = json.loads((base / "digits-qualification.json").read_text())
    checkpoint = base / "digits-net.pt"
    checkpoint_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_digest != qualification["checkpoint_sha256"]:
        raise ValueError("Fingerprint mismatch for the model checkpoint")
    points = json.loads((base / "paired-representations.json").read_text())
    x, labels, train, holdout, dataset_digest = dataset()
    if dataset_digest != qualification["dataset_sha256_pixels_u8_plus_targets_i64le"]:
        raise ValueError("Fingerprint mismatch for the dataset")
    ids = points["x_ids"]
    indices = np.array([int(sample_id.removeprefix("sklearn-digits:")) for sample_id in ids])
    if np.intersect1d(train, indices).size or not np.isin(indices, holdout).all():
        raise ValueError("Expected only held-out digit observations")
    if ids != points["y_ids"]:
        raise ValueError("The representation fixture is misaligned")
    model = DigitNet().eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    export_observed(
        args.run_dir,
        model=model, inputs=x[indices], labels=labels[indices], sample_ids=ids,
        feature_modules=["stem", "residual", "channels"], intervention_module="channels",
        model_id="DigitNet", checkpoint_sha256=checkpoint_digest,
        dataset="Chiffres manuscrits, sklearn load_digits",
        evaluation={
            "stratum": "Test, 4 observations par chiffre",
            "qualification": (base / "digits-qualification.json").relative_to(LAB).as_posix(),
            "checkpoint": checkpoint.relative_to(LAB).as_posix(),
            "dataset_sha256": dataset_digest,
            "held_out_total": qualification["holdout_count"],
            "held_out_accuracy_all": qualification["holdout_accuracy"],
            "selection": "Quatre exemples par chiffre, triés par identifiant dans le lot de test.",
        },
        architecture_edges=[("stem", "residual"), ("stem", "channels"),
                            ("residual", "channels"), ("channels", "classifier-logits")],
    )
    print(args.run_dir.resolve() / "ATLAS_EXPORT.json")


if __name__ == "__main__":
    main()
