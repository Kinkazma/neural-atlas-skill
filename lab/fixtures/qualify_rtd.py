"""Check RTD against learned representations on 40 paired held-out observations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from jsonschema import Draft202012Validator
import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rtd import RTDConfig, compare_representations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Save diagrams and detailed results to a new file")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    source = args.pairs.read_bytes()
    pair_digest = hashlib.sha256(source).hexdigest()
    pairs = json.loads(source)
    keys = ("x", "y", "x_ids", "y_ids")
    args_for_rtd = [pairs[key] for key in keys]
    spec = LAB.parent / ".agents/skills/neural-atlas/assets/rtd-result.schema.json"
    validator = Draft202012Validator(json.loads(spec.read_text()))
    results = {}
    for backend in (("cpu",) if args.cpu_only else ("cpu", "mps", "metal")):
        result = compare_representations(*args_for_rtd, RTDConfig(backend=backend),
                                         evidence_ids=(f"input-sha256:{pair_digest}",))
        validator.validate(result)
        assert result["status"] == "passed"
        results[backend] = result
    reference = results["cpu"]
    for backend, result in results.items():
        assert result["pairing"] == reference["pairing"]
        for expected, actual in zip(reference["directions"], result["directions"], strict=True):
            np.testing.assert_allclose(actual["score"], expected["score"], atol=1e-5, rtol=1e-5)
    report = {"kind": "observed", "pairs_sha256": pair_digest,
              "observations": len(pairs["x_ids"]), "results": results}
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    print({name: result["score"] for name, result in results.items()})


if __name__ == "__main__":
    main()
