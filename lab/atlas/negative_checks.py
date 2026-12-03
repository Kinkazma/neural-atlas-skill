"""Exercise boundary checks without modifying archived evidence."""

import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from atlas import LAB_ROOT, read_json, sha256_file, validate_export
from representation import linear_cka, persistence


def rejects(action):
    try:
        action()
    except ValueError:
        return True
    return False


def run():
    toy_run = LAB_ROOT / "runs" / "toy-residual-001"
    validate_export(read_json(toy_run / "ATLAS_EXPORT.json"))
    digest = read_json(toy_run / "experiment.json")["source_sha256"]
    assert digest == sha256_file(Path(__file__).with_name("toy.py"))
    case = np.array([[1, 2], [3, 2], [2, 1]], dtype=float)
    checks = {
        "mismatched_observations_rejected": rejects(
            lambda: linear_cka(["a", "b", "c"], case, ["c", "b", "a"], case)
        ),
    }
    with patch.dict(sys.modules, {"ripser": None}):
        unavailable = persistence(["a", "b", "c"], {"layer": case}, "synthetic")
        checks["optional_missing_backend_explicit"] = (
            unavailable["status"] == "unavailable" and unavailable["backend"] is None
        )
    with tempfile.TemporaryDirectory(dir=LAB_ROOT / "evidence/atlas") as location:
        path = Path(location) / "proof.json"
        path.write_text("{}")
        item = {"id": "demo", "path": path.relative_to(LAB_ROOT).as_posix(), "sha256": sha256_file(path),
                "provenance": "synthetic", "size_bytes": path.stat().st_size}
        export = {"schema_version": "1.0", "provenance": "synthetic", "nodes": [],
                  "graphs": [], "metrics": [], "artifacts": [item]}
        validate_export(export)
        path.write_text("[]")
        checks["proof_digest_change_rejected"] = rejects(lambda: validate_export(export))
        path.unlink()
        path.symlink_to("/etc/hosts")
        checks["proof_symlink_escape_rejected"] = rejects(lambda: validate_export(export))
    print(json.dumps(checks, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(run())
