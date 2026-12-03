#!/usr/bin/env python3
"""Opt-in functional checks of local packages, each in a separate subprocess.

Examples:
  python smoke_core.py --list-groups
  python smoke_core.py --groups numpy ripser tensorly torch captum netrep
  python smoke_core.py --groups torch captum --device mps --timeout 45

No installation, network operation, checkpoint loading or TruFor test occurs.
Exit codes: 0 all requested groups passed; 1 failure/error/timeout; 2 unavailable
or invalid request. Missing packages never count as successful tests.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

GROUPS = {
    "numpy": {"imports": ["numpy"], "packages": ["numpy"], "device": "cpu"},
    "ripser": {"imports": ["numpy", "ripser", "persim"], "packages": ["numpy", "ripser", "persim"], "device": "cpu"},
    "tensorly": {"imports": ["numpy", "tensorly"], "packages": ["numpy", "tensorly"], "device": "cpu"},
    "torch": {"imports": ["torch"], "packages": ["torch"], "device": "selected"},
    "captum": {"imports": ["torch", "captum"], "packages": ["torch", "captum"], "device": "selected"},
    "netrep": {"imports": ["numpy", "netrep"], "packages": ["numpy", "netrep"], "device": "cpu"},
}


class CapabilityUnavailable(Exception):
    pass


def check(name: str, condition, **metrics) -> dict:
    return {"name": name, "passed": bool(condition), **metrics}


def test_numpy(modules: dict, device: str) -> tuple[list[dict], dict]:
    np = modules["numpy"]
    points = np.array([[0., 0.], [3., 4.], [0., 4.]], dtype=np.float64)
    squared_norms = np.sum(points * points, axis=1)
    squared = squared_norms[:, None] + squared_norms[None, :] - 2 * points @ points.T
    distances = np.sqrt(np.maximum(squared, 0))
    expected = np.array([[0., 5., 4.], [5., 0., 3.], [4., 3., 0.]])
    error = float(np.max(np.abs(distances - expected)))
    return [check("pairwise_distances_known_triangle", error <= 1e-12,
                  max_abs_error=error, absolute_tolerance=1e-12),
            check("finite_symmetric_zero_diagonal", np.isfinite(distances).all()
                  and np.allclose(distances, distances.T, atol=1e-12)
                  and np.allclose(np.diag(distances), 0, atol=1e-12))], {"device": "cpu", "dtype": "float64"}


def test_ripser(modules: dict, device: str) -> tuple[list[dict], dict]:
    np, ripser, persim = modules["numpy"], modules["ripser"], modules["persim"]
    points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    diagrams = ripser.ripser(points, maxdim=1)["dgms"]
    finite = [d[np.isfinite(d[:, 1])] for d in diagrams]
    essential = [int(np.count_nonzero(np.isinf(d[:, 1]))) for d in diagrams]
    h0, h1 = finite
    checks = [
        check("square_H0_three_unit_merges", h0.shape == (3, 2)
              and np.allclose(h0[:, 0], 0, atol=1e-6)
              and np.allclose(h0[:, 1], 1, atol=1e-6)),
        check("square_H0_one_essential_class", essential[0] == 1, observed=essential[0]),
        check("square_H1_unit_to_sqrt2", h1.shape == (1, 2)
              and np.allclose(h1, [[1., np.sqrt(2.)]], atol=1e-6),
              expected_birth=1., expected_death=float(np.sqrt(2.)), absolute_tolerance=1e-6),
        check("square_H1_no_essential_class", essential[1] == 0, observed=essential[1]),
    ]
    # Non-finite deaths never enter Persim: their counts are checked separately.
    identity = [float(persim.bottleneck(d, d)) for d in finite]
    checks.append(check("finite_diagram_identity", all(x == 0 for x in identity), distances=identity))
    diagonal = float(persim.bottleneck(np.array([[1., 3.]]), np.empty((0, 2))))
    checks.append(check("matching_to_diagonal", abs(diagonal - 1) <= 1e-12,
                        observed=diagonal, expected=1.))
    reordered = ripser.ripser(points[[2, 0, 3, 1]], maxdim=1)["dgms"]
    reordered_finite = [d[np.isfinite(d[:, 1])] for d in reordered]
    permutation = [float(persim.bottleneck(a, b)) for a, b in zip(finite, reordered_finite)]
    reordered_essential = [int(np.isinf(d[:, 1]).sum()) for d in reordered]
    checks.append(check("sample_permutation_invariance", max(permutation) <= 1e-6
                        and essential == reordered_essential, distances=permutation))
    duplicate_points = np.vstack([points, points[0]])
    distance_matrix = np.linalg.norm(duplicate_points[:, None] - duplicate_points[None, :], axis=2)
    duplicates = ripser.ripser(distance_matrix, distance_matrix=True, maxdim=1)["dgms"]
    duplicate_h1 = duplicates[1][np.isfinite(duplicates[1][:, 1])]
    checks.append(check("zero_off_diagonal_distances_preserved", float(persim.bottleneck(h1, duplicate_h1)) <= 1e-6
                        and int(np.isinf(duplicates[0][:, 1]).sum()) == 1))
    truncated = ripser.ripser(points, maxdim=1, thresh=0.9)["dgms"]
    censored_h0 = int(np.isinf(truncated[0][:, 1]).sum())
    checks.append(check("finite_threshold_essential_count", censored_h0 == 4, observed=censored_h0))
    return checks, {"device": "cpu", "input_dtype": "float64",
                    "essential_classes": {"H0": essential[0], "H1": essential[1]},
                    "essential_policy": "Report/check separately; exclude explicitly from finite-diagram distances.",
                    "scope": "Vietoris-Rips smoke checks, not validation of an RTD implementation."}


def test_tensorly(modules: dict, device: str) -> tuple[list[dict], dict]:
    np, tl = modules["numpy"], modules["tensorly"]
    tl.set_backend("numpy")
    decomposition = importlib.import_module("tensorly.decomposition")
    a = np.array([1., 2., 3.]); b = np.array([-1., 1.]); c = np.array([2., 1., -1., 0.5])
    tensor = np.einsum("i,j,k->ijk", a, b, c)
    tucker = decomposition.tucker(tensor, rank=[1, 1, 1], init="svd", tol=1e-10)
    cp = decomposition.parafac(tensor, rank=1, init="svd", n_iter_max=100, tol=1e-10)
    errors = {
        "tucker_rank_one": float(np.linalg.norm(tl.tucker_to_tensor(tucker) - tensor) / np.linalg.norm(tensor)),
        "cp_rank_one": float(np.linalg.norm(tl.cp_to_tensor(cp) - tensor) / np.linalg.norm(tensor)),
    }
    return [check(name, np.isfinite(error) and error <= 1e-8,
                  relative_error=error, relative_tolerance=1e-8) for name, error in errors.items()], {
                      "device": "cpu", "backend": "numpy", "dtype": "float64",
                      "scope": "Known rank-one tensor; no convolution speed claim."}


def require_device(torch, device: str) -> None:
    if device == "mps":
        mps = getattr(torch.backends, "mps", None)
        if not mps or not mps.is_available():
            raise CapabilityUnavailable("MPS is unavailable in this interpreter on this host.")


def test_torch(modules: dict, device: str) -> tuple[list[dict], dict]:
    torch = modules["torch"]
    require_device(torch, device)
    x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device=device, requires_grad=True)
    weights = torch.tensor([[2., 0.], [1., 2.]], dtype=torch.float32, device=device)
    result = x @ weights
    result.sum().backward()
    if device == "mps": torch.mps.synchronize()
    error = float(torch.max(torch.abs(result.detach().cpu() - torch.tensor([[4., 4.], [10., 8.]]))))
    grad_error = float(torch.max(torch.abs(x.grad.detach().cpu() - torch.tensor([[2., 3.], [2., 3.]]))))
    return [check("forward_known_matrix_product", error <= 1e-5, max_abs_error=error, absolute_tolerance=1e-5),
            check("backward_known_gradient", grad_error <= 1e-5, max_abs_error=grad_error, absolute_tolerance=1e-5),
            check("requested_device", result.device.type == device and x.grad.device.type == device,
                  requested=device, observed=result.device.type)], {
                      "device": device, "dtype": "float32", "mps_fallback": "disabled_in_worker",
                      "scope": "Tiny forward/backward only; not all operators or TruFor."}


def test_captum(modules: dict, device: str) -> tuple[list[dict], dict]:
    torch = modules["torch"]
    require_device(torch, device)
    attr = importlib.import_module("captum.attr")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(2, 2, bias=False)
            self.readout = torch.nn.Linear(2, 1, bias=False)
            with torch.no_grad():
                self.projection.weight.copy_(torch.eye(2))
                self.readout.weight.copy_(torch.tensor([[2., 3.]]))

        def forward(self, inputs):
            return self.readout(torch.relu(self.projection(inputs))).squeeze(-1)

    model = Model().to(device).eval()
    inputs = torch.tensor([[1., 2.]], device=device)
    attribution = attr.LayerFeatureAblation(model, model.projection).attribute(inputs, layer_baselines=0)
    if device == "mps": torch.mps.synchronize()
    expected = torch.tensor([[2., 6.]])
    observed = attribution.detach().cpu()
    error = float(torch.max(torch.abs(observed - expected))) if observed.shape == expected.shape else float("inf")
    output = float(model(inputs).detach().cpu()[0])
    return [check("scalar_target", abs(output - 8) <= 1e-5, observed=output, expected=8.),
            check("layer_channel_ablation_known_contributions", error <= 1e-5,
                  max_abs_error=error if error != float("inf") else None, absolute_tolerance=1e-5,
                  observed_shape=list(observed.shape), expected_shape=[1, 2]),
            check("requested_device", attribution.device.type == device,
                  requested=device, observed=attribution.device.type)], {
                      "device": device, "dtype": "float32", "baseline": 0,
                      "target": "scalar 2*x0 + 3*x1 for positive toy inputs",
                      "scope": "Controlled ablation, not proof of causal usefulness on real data."}


def test_netrep(modules: dict, device: str) -> tuple[list[dict], dict]:
    np = modules["numpy"]
    metrics = importlib.import_module("netrep.metrics")
    rng = np.random.default_rng(137)
    x = rng.normal(size=(24, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    y = x @ rotation
    fitted = metrics.LinearMetric(alpha=1.0, center_columns=True, zero_pad=True)
    fitted.fit(x[:16], y[:16])
    distance = float(fitted.score(x[16:], y[16:]))
    padded = np.column_stack([y, np.zeros(len(y))])
    pad_metric = metrics.LinearMetric(alpha=1.0, center_columns=True, zero_pad=True)
    pad_metric.fit(x[:16], padded[:16])
    pad_distance = float(pad_metric.score(x[16:], padded[16:]))
    return [check("held_out_rotation_invariance", np.isfinite(distance) and abs(distance) <= 1e-6,
                  distance=distance, absolute_tolerance=1e-6),
            check("unequal_dimension_zero_padding", np.isfinite(pad_distance) and abs(pad_distance) <= 1e-6,
                  distance=pad_distance, absolute_tolerance=1e-6)], {
                      "device": "cpu", "dtype": "float64", "fit_samples": 16,
                      "held_out_samples": 8, "invariance": "orthogonal alignment, alpha=1"}


TESTS = {"numpy": test_numpy, "ripser": test_ripser, "tensorly": test_tensorly,
         "torch": test_torch, "captum": test_captum, "netrep": test_netrep}


def run_worker(group: str, device: str) -> dict:
    result = {"group": group, "status": "error", "checks": [], "versions": {}}
    started = time.monotonic()
    try:
        modules = {}
        for module_name in GROUPS[group]["imports"]:
            try:
                modules[module_name] = importlib.import_module(module_name)
            except ModuleNotFoundError as exc:
                if exc.name == module_name:
                    raise CapabilityUnavailable("Package not available: " + module_name) from exc
                raise
        for distribution in GROUPS[group]["packages"]:
            try:
                result["versions"][distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                result["versions"][distribution] = None
        checks, detail = TESTS[group](modules, device)
        result.update(checks=checks, detail=detail,
                      status="passed" if checks and all(c["passed"] for c in checks) else "failed")
    except CapabilityUnavailable as exc:
        result.update(status="unavailable", message=str(exc))
    except Exception as exc:
        result.update(status="error", error_type=type(exc).__name__, message=str(exc)[:1500])
    result["elapsed_seconds"] = round(time.monotonic() - started, 6)
    return result


def run_isolated(group: str, device: str, timeout: float) -> dict:
    child_env = os.environ.copy()
    child_env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    command = [sys.executable, "-I", str(Path(__file__).resolve()), "--_worker", group, "--device", device]
    try:
        proc = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, errors="replace", env=child_env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"group": group, "status": "timeout", "timeout_seconds": timeout, "checks": []}
    except OSError as exc:
        return {"group": group, "status": "error", "error_type": type(exc).__name__,
                "message": str(exc)[:1000], "checks": []}
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"group": group, "status": "error", "message": "Worker did not produce JSON.",
                "returncode": proc.returncode, "stderr_tail": proc.stderr[-2000:], "checks": []}
    if proc.returncode != 0:
        result["status"] = "error"
        result["returncode"] = proc.returncode
    if proc.stderr:
        result["stderr_tail"] = proc.stderr[-2000:]
    return result


def overall_status(results: list[dict]) -> tuple[str, int]:
    if not results:
        return "not_run", 2
    if any(r["status"] in {"error", "failed", "timeout"} for r in results):
        return "failed", 1
    if any(r["status"] != "passed" for r in results):
        return "incomplete", 2
    return "passed", 0


def emit_json(report: dict, output: str | None, overwrite: bool) -> None:
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(payload, end="")
    else:
        with Path(output).expanduser().open("w" if overwrite else "x", encoding="utf-8") as stream:
            stream.write(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=sorted(GROUPS))
    parser.add_argument("--list-groups", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu",
                        help="Backend for torch/Captum only; other groups use CPU")
    parser.add_argument("--timeout", type=float, default=30, help="Per-group timeout, seconds (0.1 to 60)")
    parser.add_argument("--output", help="JSON output path; parent directory must exist")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--_worker", choices=sorted(GROUPS), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._worker:
        print(json.dumps(run_worker(args._worker, args.device), allow_nan=False))
        return 0
    if not 0.1 <= args.timeout <= 60:
        parser.error("--timeout must be between 0.1 and 60 seconds")
    if args.list_groups:
        report, code = {"schema_version": "1.0", "kind": "available_smoke_groups", "groups": GROUPS}, 0
    else:
        if not args.groups:
            parser.error("explicitly choose --groups, or use --list-groups; no packages were imported")
        selected = list(dict.fromkeys(args.groups))
        results = [run_isolated(group, args.device, args.timeout) for group in selected]
        status, code = overall_status(results)
        report = {"schema_version": "1.0", "kind": "atlas_smoke_tests",
                  "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "status": status, "python_executable": sys.executable,
                  "host": {"system": platform.system(), "architecture": platform.machine()},
                  "requested_device": args.device, "results": results,
                  "scope": "Synthetic local functional checks only; no TruFor or other-host validation.",
                  "network_used": False, "mps_fallback_disabled_in_workers": True}
    try:
        emit_json(report, args.output, args.overwrite)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__,
                          "message": str(exc)[:1000]}), file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
