#!/usr/bin/env python3
"""Collect local, read-only diagnostics. Python >=3.10; no third-party dependency.

Default execution never imports torch or other scientific libraries. The explicit
--probe-torch option runs an isolated, bounded CPU/MPS check in this interpreter.
This is a local capability report, not validation of TruFor or of another Mac.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

PACKAGES = (
    "numpy", "scipy", "scikit-learn", "torch", "torchvision", "nnsight",
    "captum", "torch-pruning", "torchlens", "ripser", "persim", "giotto-ph",
    "netrep", "tensorly", "tensorly-torch", "holonomy-lib", "mlx",
    "jupyter-server", "jupyter-server-mcp", "channelexplorer", "safetensors",
)
TOOLS = {
    "git": ["--version"], "node": ["--version"], "npm": ["--version"],
    "uv": ["--version"], "rustc": ["--version"], "cargo": ["--version"],
    "clang": ["--version"], "xcodebuild": ["-version"],
    "xcrun": ["--version"], "brew": ["--version"],
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_process(command: list[str], timeout: float, env: dict | None = None) -> dict:
    """Run an argv vector without a shell. Bound duration and reported output."""
    started = time.monotonic()
    try:
        proc = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, errors="replace", timeout=timeout, env=env)
        return {"status": "completed", "returncode": proc.returncode,
                "elapsed_seconds": round(time.monotonic() - started, 6),
                "stdout": proc.stdout[-12000:], "stderr": proc.stderr[-4000:]}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "timeout_seconds": timeout,
                "elapsed_seconds": round(time.monotonic() - started, 6)}
    except (OSError, ValueError) as exc:
        return {"status": "error", "error_type": type(exc).__name__,
                "message": str(exc)[:1000]}


def package_metadata() -> dict:
    result = {}
    for name in PACKAGES:
        try:
            result[name] = {"status": "installed_metadata_only",
                            "version": importlib.metadata.version(name)}
        except importlib.metadata.PackageNotFoundError:
            result[name] = {"status": "unavailable", "version": None}
        except Exception as exc:
            result[name] = {"status": "error", "error_type": type(exc).__name__}
    return result


def memory_information() -> dict:
    """Read memory counters only; never run a global process/environment dump."""
    result = {"total_bytes": None, "available_bytes": None, "source": None}
    if platform.system() == "Darwin":
        sysctl = shutil.which("sysctl")
        if sysctl:
            probe = run_process([sysctl, "-n", "hw.memsize"], 3)
            try:
                if probe.get("returncode") == 0:
                    result.update(total_bytes=int(probe["stdout"].strip()),
                                  source="sysctl hw.memsize")
            except (KeyError, ValueError):
                pass
        result["available_note"] = "Not inferred from total RAM; query macOS pressure separately for large runs."
    elif platform.system() == "Linux":
        try:
            counters = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, value = line.split(":", 1)
                if key in {"MemTotal", "MemAvailable"}:
                    counters[key] = int(value.split()[0]) * 1024
            result.update(total_bytes=counters.get("MemTotal"),
                          available_bytes=counters.get("MemAvailable"),
                          source="/proc/meminfo")
        except (OSError, ValueError):
            pass
    return result


TORCH_PROBE = r'''
import json, platform, time
result = {"status": "unavailable", "tests": [], "scope": "tiny local float32 matrix product only"}
try:
    import torch
except ModuleNotFoundError as exc:
    result.update(status="unavailable" if exc.name == "torch" else "error",
                  error_type=type(exc).__name__, message=str(exc)[:1000])
except Exception as exc:
    result.update(status="error", error_type=type(exc).__name__, message=str(exc)[:1000])
else:
    result["torch_version"] = str(torch.__version__)
    backend = getattr(torch.backends, "mps", None)
    result["mps_is_built"] = bool(backend and backend.is_built())
    result["mps_is_available"] = bool(backend and backend.is_available())
    for device in ("cpu", "mps"):
        if device == "mps" and not result["mps_is_available"]:
            result["tests"].append({"device": "mps", "status": "unavailable"})
            continue
        try:
            a = torch.tensor([[1., 2.], [3., 4.]], device=device, dtype=torch.float32)
            b = torch.tensor([[2., 0.], [1., 2.]], device=device, dtype=torch.float32)
            if device == "mps": torch.mps.synchronize()
            start = time.perf_counter()
            c = a @ b
            if device == "mps": torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            observed_device = c.device.type
            expected = torch.tensor([[4., 4.], [10., 8.]], dtype=torch.float32)
            error = float(torch.max(torch.abs(c.detach().cpu() - expected)))
            ok = bool(torch.isfinite(c.detach().cpu()).all()) and error <= 1e-5 and observed_device == device
            result["tests"].append({"device": device, "observed_device": observed_device,
                "status": "passed" if ok else "failed", "dtype": "float32",
                "max_abs_error": error, "absolute_tolerance": 1e-5,
                "elapsed_seconds": elapsed, "timing_is_benchmark": False,
                "fallbacks": "disabled_for_probe"})
        except Exception as exc:
            result["tests"].append({"device": device, "status": "error",
                "error_type": type(exc).__name__, "message": str(exc)[:1000]})
    failures = any(t["status"] in {"failed", "error"} for t in result["tests"])
    result["status"] = "failed" if failures else "completed"
print(json.dumps(result, allow_nan=False))
'''


def probe_torch(timeout: float) -> dict:
    child_env = os.environ.copy()
    parent_fallback = child_env.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
    child_env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    execution = run_process([sys.executable, "-I", "-c", TORCH_PROBE], timeout, child_env)
    if execution["status"] != "completed":
        return execution
    lines = execution.get("stdout", "").strip().splitlines()
    try:
        report = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        return {"status": "error", "message": "Torch worker did not produce a JSON result.",
                "returncode": execution["returncode"],
                "stderr_tail": execution.get("stderr", "")[-2000:]}
    report["worker_returncode"] = execution["returncode"]
    report["parent_mps_fallback_enabled"] = parent_fallback
    report["fallback_disabled_for_probe"] = True
    if execution["returncode"] != 0:
        report["status"] = "error"
    if execution.get("stderr"):
        report["stderr_tail"] = execution["stderr"][-2000:]
    return report


def collect(args: argparse.Namespace) -> dict:
    workspace = Path(args.workspace).expanduser().resolve()
    if not workspace.is_dir():
        raise ValueError("--workspace must be an existing directory")
    disk = shutil.disk_usage(workspace)
    result = {
        "schema_version": "1.0", "kind": "atlas_preflight",
        "generated_at_utc": utc_now(), "status": "completed",
        "scope": "Observed execution host only; no claim about TruFor or another machine.",
        "machine": {"system": platform.system(), "release": platform.release(),
                    "macos_version": platform.mac_ver()[0] or None,
                    "architecture": platform.machine(), "logical_cpu_count": os.cpu_count(),
                    "memory": memory_information()},
        "python": {"executable": sys.executable, "version": platform.python_version(),
                   "implementation": platform.python_implementation(),
                   "in_virtual_environment": sys.prefix != sys.base_prefix},
        "workspace": str(workspace),
        "disk": {"total_bytes": disk.total, "used_bytes": disk.used, "free_bytes": disk.free},
        "packages": package_metadata(), "tools": {},
        "torch_probe": {"status": "not_requested"},
        "network_used": False,
    }
    for name, argv in TOOLS.items():
        executable = shutil.which(name)
        item = {"path": executable, "status": "available" if executable else "unavailable"}
        if executable and not args.no_tool_versions:
            # Version inspection must not trigger package-manager updates or a
            # rustup toolchain download selected by the surrounding project.
            version_env = os.environ.copy()
            version_env.update(HOMEBREW_NO_AUTO_UPDATE="1", HOMEBREW_NO_ANALYTICS="1",
                               NPM_CONFIG_UPDATE_NOTIFIER="false", RUSTUP_AUTO_INSTALL="0",
                               RUSTUP_NO_UPDATE_CHECK="1")
            observed = run_process([executable, *argv], args.tool_timeout, version_env)
            item["version_probe"] = observed
        result["tools"][name] = item
    if args.probe_torch:
        result["torch_probe"] = probe_torch(args.timeout)
    return result


def emit_json(report: dict, output: str | None, overwrite: bool) -> None:
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(payload, end="")
        return
    target = Path(output).expanduser()
    # Mode x is race-safe and prevents accidental replacement of a previous run.
    with target.open("w" if overwrite else "x", encoding="utf-8") as stream:
        stream.write(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default=".", help="Existing directory whose free space is measured")
    parser.add_argument("--probe-torch", action="store_true", help="Explicitly import torch in an isolated worker and test CPU/MPS")
    parser.add_argument("--timeout", type=float, default=30, help="Torch worker timeout, seconds (0.1 to 60)")
    parser.add_argument("--tool-timeout", type=float, default=3, help="Per version command timeout, seconds (0.1 to 10)")
    parser.add_argument("--no-tool-versions", action="store_true", help="Locate tools but do not invoke their version commands")
    parser.add_argument("--output", help="Write JSON to this path instead of stdout; parent directory must exist")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly permit replacing --output")
    args = parser.parse_args(argv)
    if not 0.1 <= args.timeout <= 60 or not 0.1 <= args.tool_timeout <= 10:
        parser.error("timeouts must be within their documented bounds")
    try:
        emit_json(collect(args), args.output, args.overwrite)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__,
                          "message": str(exc)[:1000]}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
