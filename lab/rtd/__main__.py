"""Compare paired matrices from a JSON document."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from . import compare_representations, RTDConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Write a new JSON file instead of stdout")
    parser.add_argument("--backend", choices=("auto", "cpu", "mps", "metal"))
    parser.add_argument("--persistence", choices=("cpu", "metal"))
    args = parser.parse_args()
    try:
        source = args.input.read_bytes()
        payload = json.loads(source)
        config = dict(payload.get("config", {}))
        if args.backend is not None:
            config["backend"] = args.backend
        if args.persistence is not None:
            config["persistence_backend"] = args.persistence
        result = compare_representations(
            payload["x"],
            payload["y"],
            payload["x_ids"],
            payload["y_ids"],
            RTDConfig(**config),
            evidence_ids=payload.get("evidence_ids", [f"input-sha256:{hashlib.sha256(source).hexdigest()}"]),
        )
        rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            sys.stdout.write(rendered)
        else:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(rendered)
        return 0 if result["status"] == "passed" else 2
    except (ImportError, OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(2, f"rtd: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
