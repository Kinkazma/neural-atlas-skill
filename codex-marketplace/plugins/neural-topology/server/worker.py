"""Private subprocess entry point for Neural Topology's fixed numerical operations."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import platform
import sys

TOOLS = Path(__file__).resolve().parent


def capabilities():
    import torch
    from rtd.metal_persistence import DEFAULT_MEMORY_LIMIT_BYTES, MAX_VERTICES

    return {
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "metal_available": bool(
            torch.backends.mps.is_available() and callable(getattr(torch.mps, "compile_shader", None))
        ),
        "homology_degrees": [0, 1],
        "coefficient_field": 2,
        "metal_vertices_maximum": MAX_VERTICES,
        "metal_workspace_default_bytes": DEFAULT_MEMORY_LIMIT_BYTES,
        "rtdae_actions": ["fit", "evaluate", "resume", "encode"],
    }


def execute(operation, payload):
    if not isinstance(payload, dict):
        raise TypeError("tool arguments must be an object")
    if operation == "neural_topology_capabilities":
        return capabilities()
    if operation in {"persistent_homology", "representation_topology_divergence"}:
        from topology_tools import execute as run
    elif operation in {
        "fit_rtd_autoencoder", "evaluate_rtd_autoencoder", "resume_rtd_autoencoder", "encode_rtd_autoencoder",
    }:
        from rtdae_tools import execute as run
    else:
        raise ValueError("unknown Neural Topology operation")
    return run(operation, payload)


def main():
    lab = Path(sys.argv[1]).resolve(strict=True)
    sys.path[:0] = [str(TOOLS), str(lab)]
    try:
        request = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            result = execute(request["operation"], request["payload"])
        message = json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False)
    except (ImportError, KeyError, MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
        message = json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"[:800]},
                             ensure_ascii=False)
    print(message)


if __name__ == "__main__":
    main()
