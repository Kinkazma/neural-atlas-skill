"""Experimental piecewise RTD loss with CPU critical edge selection."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import torch

from . import _sparse_filtration, _text_ids


def _torch_distances(points: torch.Tensor) -> torch.Tensor:
    if points.device.type == "cpu":
        return torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
    # PyTorch 2.8 implements forward cdist on MPS but not its direct backward.
    # N*N*C is explicitly bounded before entering this differentiable path.
    differences = points[:, None, :] - points[None, :, :]
    return torch.linalg.vector_norm(differences, dim=-1)


def _scale(matrix: torch.Tensor, quantile: float | None) -> torch.Tensor:
    if quantile is None:
        return matrix
    ordered = matrix.flatten().sort().values
    index = (ordered.numel() - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    # Keep normalization in autograd. This is the linear quantile on the
    # complete square, including the diagonal and both copies of each edge.
    scale = torch.lerp(ordered[lower], ordered[upper], index - lower)
    value = float(scale.detach())
    if not math.isfinite(value) or value == 0:
        raise ValueError("degenerate_scale: zero or unrepresentable normalization quantile")
    return matrix / scale


def _torch_graph(first, second, definition):
    n = first.shape[0]
    indices = torch.arange(n, device=first.device)
    include = indices[:, None] <= indices[None, :]
    cross = torch.where(include, first, torch.inf)
    minimum = torch.minimum(first, second)
    if definition == "triangular":
        return torch.cat((
            torch.cat((torch.zeros_like(first), cross.T), dim=1),
            torch.cat((cross, minimum), dim=1),
        ))
    zeros = first.new_zeros((n, 1))
    missing = first.new_full((n, 1), torch.inf)
    return torch.cat((
        torch.cat((first, cross, zeros), dim=1),
        torch.cat((cross.T, minimum, missing), dim=1),
        torch.cat((zeros.T, missing.T, first.new_zeros((1, 1))), dim=1),
    ))


def critical_edges(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Giotto-PH's checked finite H1 bar coordinates and critical edges."""
    from gph import ripser_parallel

    result = ripser_parallel(
        _sparse_filtration(matrix), metric="precomputed",
        maxdim=1, coeff=2, n_threads=1, return_generators=True,
    )
    bars = result["dgms"][1]
    if not np.isfinite(bars).all():
        raise RuntimeError("essential H1 detected in a full R-Cross filtration")
    pairs = result["gens"][1][0]
    if pairs.shape != (len(bars), 4):
        raise RuntimeError("Giotto-PH returned an unexpected number of critical edges")
    if np.any(pairs < 0) or np.any(pairs >= matrix.shape[0]):
        raise RuntimeError("Giotto-PH returned an out-of-range critical edge")
    selected = np.column_stack((matrix[pairs[:, 0], pairs[:, 1]], matrix[pairs[:, 2], pairs[:, 3]]))
    if not np.array_equal(selected.astype(np.float32), bars):
        raise RuntimeError("Giotto-PH critical edge indices do not reconstruct the barcode")
    return bars, pairs


def differentiable_rtd(
    x: torch.Tensor,
    y: torch.Tensor,
    x_ids: Sequence[str],
    y_ids: Sequence[str],
    *,
    definition: str = "paper",
    quantile: float | None = 0.9,
    freeze_x: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Sum H1 lifetimes at the selected critical edges and average directions.

    Giotto-PH selects pairs on CPU float32 weights. Autograd gathers the
    corresponding values from the original graph, including the derivatives
    of distance, linear quantile and minimum. The returned gradient describes
    the local branch while the critical choices are stable.
    """
    ids = _text_ids(x_ids, "x_ids")
    if ids != _text_ids(y_ids, "y_ids"):
        raise ValueError("x_ids and y_ids must be identical and in the same order")
    if definition not in ("paper", "triangular"):
        raise ValueError("differentiable RTD supports paper and triangular definitions")
    if quantile is not None and not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must be in (0, 1] or None for raw distances")
    if not 2 <= len(ids) <= 256:
        raise ValueError("experimental gradient route supports 2–256 observations")
    for label, item in (("x", x), ("y", y)):
        if (
            not isinstance(item, torch.Tensor) or item.ndim != 2
            or item.shape[0] != len(ids) or item.shape[1] == 0
            or item.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError(f"{label} must be a float32/float64 N-by-C tensor")
        if not bool(torch.isfinite(item).all()):
            raise ValueError(f"{label} must contain finite features")
    if x.device != y.device or x.dtype != y.dtype or x.device.type not in ("cpu", "mps"):
        raise ValueError("both tensors must share dtype and CPU or MPS device")
    if x.device.type == "mps":
        from .metal import require_mps

        require_mps()
        if len(ids)**2 * max(x.shape[1], y.shape[1]) > 8_000_000:
            raise ValueError("MPS gradient work exceeds the bounded 8M-coordinate workspace")

    reference = x.detach() if freeze_x else x
    first = _scale(_torch_distances(reference), quantile)
    second = _scale(_torch_distances(y), quantile)
    if not bool(torch.isfinite(first).all()) or not bool(torch.isfinite(second).all()):
        raise ValueError("nonfinite normalized distances in gradient path")
    lengths = []
    trace = []
    for d, e in ((first, second), (second, first)):
        graph = _torch_graph(d, e, definition)
        bars, pairs = critical_edges(graph.detach().cpu().numpy())
        i, j, k, l = torch.as_tensor(pairs.T.copy(), device=graph.device)
        # An empty gather retains a valid zero gradient for graphs with no bars.
        endpoints = torch.stack((graph[i, j], graph[k, l]), dim=1)
        lengths.append((endpoints[:, 1] - endpoints[:, 0]).sum())
        error = np.max(np.abs(endpoints.detach().cpu().numpy() - bars), initial=0.0)
        trace.append({
            "critical_edges": pairs.tolist(),
            "selection_barcodes": bars.tolist(),
            "max_abs_selection_rounding": float(error),
        })

    return (lengths[0] + lengths[1]) * 0.5, {
        "definition": definition,
        "quantile": quantile,
        "device": x.device.type,
        "autograd_dtype": str(x.dtype),
        "cpu_selection_dtype": "float32",
        "freeze_x": freeze_x,
        "coefficient_field": 2,
        "directions": trace,
    }
