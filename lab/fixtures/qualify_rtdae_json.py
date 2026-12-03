"""Exercise RTD-AE through the public JSON, checkpoint and encoding commands."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from digits import dataset

LAB = Path(__file__).resolve().parents[1]


def command(*arguments, success=True):
    result = subprocess.run([LAB / "atlas-lab", "rtdae", *map(str, arguments)],
                            cwd=LAB, text=True, capture_output=True, check=success)
    if success:
        return json.loads(result.stdout)
    if result.returncode != 2:
        raise RuntimeError(f"expected documented exit 2: {result.stderr}")
    return result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    features, labels, train, holdout, source_digest = dataset()

    def balanced(split, count):
        return np.concatenate([np.sort(split[labels[split].numpy() == group])[:count] for group in range(10)])

    train = balanced(train, 4)
    holdout = balanced(holdout, 2)
    indices = np.concatenate((train, holdout))
    ids = [f"sklearn-digits:{i}" for i in indices]
    payload = {
        "features": features[indices].flatten(1).tolist(),
        "ids": ids, "train_ids": ids[:len(train)], "holdout_ids": ids[len(train):], "provenance": "observed",
    }

    with tempfile.TemporaryDirectory(prefix=".rtdae-json-smoke-", dir=args.output.resolve().parent) as scratch:
        inputs = Path(scratch) / "digits-subset.json"
        checkpoint = Path(scratch) / "fit.pt"
        data = json.dumps(payload, separators=(",", ":")).encode()
        inputs.write_bytes(data)
        trained = command(
            "fit", "--dataset", "json", "--data", inputs, "--eval-examples", 12,
            "--device", "cpu", "--generators", "metal", "--epochs", 2, "--warmup-epochs", 1,
            "--batch-size", 16, "--gradient", "ordinary", "--output", checkpoint,
        )
        evaluation = command("evaluate", "--checkpoint", checkpoint, "--data", inputs)
        encoded = command("encode", "--checkpoint", checkpoint, "--data", inputs, "--reconstruct")
        assert trained["history"][0]["topology_batches"] == 0
        assert trained["history"][1]["topology_batches"] > 0
        assert evaluation["evaluation"]["mse"] == trained["evaluation"]["mse"]
        assert encoded["checkpoint_sha256"] == trained["checkpoint_sha256"]
        assert encoded["ids"] == ids
        assert np.shape(encoded["latents"]) == (60, 2)
        assert np.shape(encoded["reconstructions"]) == (60, 64)
        assert np.isfinite(encoded["latents"]).all()
        assert np.isfinite(encoded["reconstructions"]).all()
        terms = [term for direction in evaluation["evaluation"]["topology"]["directions"]
                 for term in direction["terms"]]
        assert terms and all(term["generator_engine"] == "metal" for term in terms)

        altered = {**payload, "features": [row[:] for row in payload["features"]]}
        altered["features"][0][0] += 0.1
        inputs.write_text(json.dumps(altered))
        failure = command("evaluate", "--checkpoint", checkpoint, "--data", inputs, success=False)
        if "fingerprints differ" not in failure:
            raise RuntimeError(f"Expected dataset identity rejection: {failure}")
        result = {
            "status": "passed", "provenance": "observed", "dataset_source_sha256": source_digest,
            "json_sha256": hashlib.sha256(data).hexdigest(), "model_sha256": trained["model_sha256"],
            "train_examples": len(train), "holdout_examples": len(holdout),
            "topology_examples": evaluation["evaluation"]["topology_examples"],
            "mse": evaluation["evaluation"]["mse"], "topology_device": "metal", "model_device": "cpu",
            "encoded_rows": len(encoded["ids"]), "encoded_dimension": 2, "reconstruction_dimension": 64,
            "ordered_ids_verified": True, "altered_cohort_rejected": True, "saved_checkpoint_and_reload": True,
        }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    raise SystemExit(main())
