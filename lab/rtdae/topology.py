"""RTD-AE H1 objectives and gradient conventions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
import torch

from rtd import _text_ids
from rtd.gradient import _scale, _torch_distances, critical_edges


@dataclass(frozen=True)
class AELossConfig:
    filtration: str = "minimum"
    construction: str = "repository-dense"
    gradient: str = "ordinary"
    quantile: float | None = None
    card: int | None = 50
    p: float = 1.0
    generators: str = "cpu"
    distance_scaling: str = "none"
    smooth_neighbors: int = 0
    smooth_beta: float = 1.0

    def __post_init__(self):
        if self.filtration not in ("minimum", "maximum", "minmax"):
            raise ValueError("filtration must be minimum, maximum or minmax")
        if self.construction not in ("repository-dense", "paper-triangular"):
            raise ValueError("unknown R-Cross construction")
        if self.gradient not in ("ordinary", "repository", "paper-bypass"):
            raise ValueError("unknown gradient policy")
        if self.gradient == "repository" and self.construction != "repository-dense":
            raise ValueError("repository endpoint routing uses the dense repository construction")
        if self.gradient == "paper-bypass" and self.filtration != "minimum":
            raise ValueError("paper bypass is defined on the minimum block")
        if self.quantile is not None and not 0 < self.quantile <= 1:
            raise ValueError("quantile must be in (0, 1]")
        if self.card is not None and (type(self.card) is not int or self.card < 1):
            raise ValueError("card must be a positive integer or None")
        if not math.isfinite(self.p) or self.p < 1:
            raise ValueError("lifetime exponent p must be finite and at least 1")
        if self.generators not in ("cpu", "metal"):
            raise ValueError("generators must be cpu or metal")
        if self.distance_scaling not in ("none", "repository"):
            raise ValueError("distance_scaling must be none or repository")
        if type(self.smooth_neighbors) is not int or self.smooth_neighbors < 0:
            raise ValueError("smooth_neighbors must be a nonnegative integer")
        if not 0 <= self.smooth_beta <= 1:
            raise ValueError("smooth_beta must be in [0, 1]")
        if not self.smooth_neighbors and self.smooth_beta != 1:
            raise ValueError("smooth_beta needs a positive smooth_neighbors")


class _BypassedMinimum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, reference, movable):
        ctx.save_for_backward(reference, movable)
        return torch.minimum(reference, movable)

    @staticmethod
    def backward(ctx, gradient):
        reference, movable = ctx.saved_tensors
        # Use the sign condition in Appendix I; the true minimum sets the
        # forward filtration. The teacher is detached by the caller.
        share = torch.where(movable == reference, 0.5, (movable < reference).to(movable.dtype))
        return None, gradient * torch.where(gradient < 0, 1.0, share)


def _blocks(first, second, mode, construction, gradient, reference_first):
    if mode == "minimum":
        cross = first
        if gradient == "paper-bypass":
            reference, movable = (first, second) if reference_first else (second, first)
            bottom = _BypassedMinimum.apply(reference, movable)
            # A single upper-face parameter receives both orientations before
            # applying the sign-conditioned backward rule.
            upper = torch.triu(bottom, diagonal=1)
            bottom = upper + upper.T
        else:
            bottom = torch.minimum(first, second)
    else:
        cross = torch.maximum(first, second)
        bottom = first if construction == "paper-triangular" else second
    return cross, bottom


def _graph(cross, bottom, construction):
    if construction == "paper-triangular":
        n = cross.shape[0]
        positions = torch.arange(n, device=cross.device)
        cross = torch.where(positions[:, None] <= positions[None, :], cross, torch.inf)
    zeros = torch.zeros_like(cross)
    return torch.cat((torch.cat((zeros, cross.T), dim=1), torch.cat((cross, bottom), dim=1)), dim=0)


def _routed_endpoints(graph, first, second, index, mode, reference_first):
    movable = second if reference_first else first
    if mode == "minimum":
        surrogate = _graph(first, movable, "repository-dense")
        return graph[index[0], index[1]], surrogate[index[2], index[3]]
    surrogate = _graph(movable, second, "repository-dense")
    return surrogate[index[0], index[1]], graph[index[2], index[3]]


def _generators(graph, engine):
    if engine == "cpu":
        return (*critical_edges(graph.detach().cpu().numpy()), "giotto-ph-cpu")
    from rtd.metal_persistence import flag_persistence

    result = flag_persistence(graph.detach().cpu().numpy())
    bars = np.asarray(result["barcodes"]["1"], dtype=np.float32).reshape(-1, 2)
    if not np.isfinite(bars).all():
        raise RuntimeError("Metal returned an essential H1 class in R-Cross filtration")
    pairs = np.asarray(result["generators"]["1"], dtype=np.int64).reshape(-1, 4)
    return bars, pairs, "metal"


def _longest(bars, pairs, card):
    if bars.shape != (len(pairs), 2) or pairs.shape != (len(bars), 4):
        raise RuntimeError("H1 generators do not align with H1 bars")
    order = np.lexsort((pairs[:, 3], pairs[:, 2], pairs[:, 1], pairs[:, 0], -(bars[:, 1] - bars[:, 0])))
    selected = order if card is None else order[:card]
    tied_cutoff = False
    if card is not None and len(order) > card:
        durations = bars[order, 1] - bars[order, 0]
        tied_cutoff = bool(durations[card - 1] == durations[card])
    return bars[selected], pairs[selected], tied_cutoff


def _smoothed(latent, distances, config):
    # Use the directed k-NN neighborhood in latent space with row index as
    # the deterministic secondary key; smoothing is applied to gradients.
    k = config.smooth_neighbors
    if not k or not latent.requires_grad or config.smooth_beta == 1:
        return latent
    detached = distances.detach().clone()
    detached.fill_diagonal_(torch.inf)
    neighbors = detached.argsort(dim=1, stable=True)[:, :k]
    alias = latent.clone()
    alias.register_hook(lambda grad: config.smooth_beta * grad
                        + (1 - config.smooth_beta) * grad[neighbors].mean(dim=1))
    return alias


def rtd_ae_loss(
    reference: torch.Tensor,
    latent: torch.Tensor,
    reference_ids: Sequence[str],
    latent_ids: Sequence[str],
    config: AELossConfig = AELossConfig(),
    *,
    latent_scale: torch.Tensor | None = None,
    details: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Apply an RTD-AE objective to a frozen teacher and its paired embedding.

    Combinatorial H1 selection uses detached weights. Gathering edge values
    from the graph keeps autograd on the piecewise differentiable branch.
    """
    ids = _text_ids(reference_ids, "reference_ids")
    if ids != _text_ids(latent_ids, "latent_ids"):
        raise ValueError("reference and latent observations must have identical ordered IDs")
    n = len(ids)
    if not 2 <= n <= 256:
        raise ValueError("RTD-AE supports 2–256 paired observations per batch")
    if config.smooth_neighbors >= n:
        raise ValueError("smooth_neighbors must be smaller than the number of observations")
    for name, points in (("reference", reference), ("latent", latent)):
        if (not isinstance(points, torch.Tensor) or points.ndim != 2 or points.shape[0] != n
                or not points.shape[1] or points.dtype not in (torch.float32, torch.float64)):
            raise ValueError(f"{name} must be a finite float32/64 N-by-C tensor")
        if not bool(torch.isfinite(points).all()):
            raise ValueError(f"{name} must contain only finite values")
    if reference.device != latent.device or reference.dtype != latent.dtype:
        raise ValueError("reference and latent must use the same device and dtype")
    if latent.device.type not in ("cpu", "mps"):
        raise ValueError("RTD-AE supports CPU and MPS tensors")
    if latent.device.type == "mps":
        from rtd.metal import require_mps

        require_mps()
        if n*n*max(reference.shape[1], latent.shape[1]) > 8_000_000:
            raise ValueError("MPS distance computation exceeds the 8M-coordinate workspace")
    first = _torch_distances(reference.detach())
    points = latent
    if config.smooth_neighbors and config.smooth_beta != 1 and latent.requires_grad:
        with torch.no_grad():
            distances = _torch_distances(latent.detach())
        points = _smoothed(latent, distances, config)
    second = _torch_distances(points)
    if config.distance_scaling == "repository":
        first = first / math.sqrt(reference.shape[1])
        second = second / math.sqrt(n)
    if latent_scale is not None:
        if latent_scale.numel() != 1 or latent_scale.device != latent.device or latent_scale.dtype != latent.dtype:
            raise ValueError("latent_scale must be a scalar on the latent device and dtype")
        value = float(latent_scale.detach())
        if not math.isfinite(value) or value <= 0:
            raise ValueError("latent_scale must be positive and finite")
        if config.quantile is not None:
            raise ValueError("independent distance quantiles cancel an explicit latent_scale")
        second = second * latent_scale
    first, second = _scale(first, config.quantile), _scale(second, config.quantile)
    if not bool(torch.isfinite(first).all()) or not bool(torch.isfinite(second).all()):
        raise ValueError("distance matrices must be finite before R-Cross assembly")

    modes = ("minimum", "maximum") if config.filtration == "minmax" else (config.filtration,)
    direction_rows = []
    direction_values = []
    for reference_first, left, right in ((True, first, second), (False, second, first)):
        value = latent.sum() * 0
        rows = []
        for mode in modes:
            cross, bottom = _blocks(left, right, mode, config.construction, config.gradient, reference_first)
            graph = _graph(cross, bottom, config.construction)
            bars, pairs, engine = _generators(graph, config.generators)
            available_bars = len(bars)
            bars, pairs, cutoff_tied = _longest(bars, pairs, config.card)
            index = torch.as_tensor(pairs.T.copy(), device=graph.device)
            true_birth, true_death = graph[index[0], index[1]], graph[index[2], index[3]]
            if not np.array_equal(
                torch.stack((true_birth, true_death), dim=1).detach().cpu().numpy().astype(np.float32), bars
            ):
                raise RuntimeError("critical edges do not reconstruct their selection barcodes")
            birth, death = true_birth, true_death
            if config.gradient == "repository":
                birth, death = _routed_endpoints(graph, left, right, index, mode, reference_first)
            objective = (death - birth).abs().pow(config.p).sum()
            selected_score = (true_death - true_birth).abs().pow(config.p).sum().detach()
            value = value + objective
            tied_minmax = 0
            if details and len(pairs):
                decision = first.detach() == second.detach()
                used = torch.cat((index[:2], index[2:]), dim=1)
                eligible = (used[0] >= n) & (used[1] >= n) if mode == "minimum" else (
                    (used[0] < n) != (used[1] < n)
                )
                ii, jj = used[:, eligible] % n
                tied_minmax = int((decision[ii, jj] & (ii != jj)).sum())
            row = {
                "filtration": mode,
                "generator_engine": engine,
                "generator_input_dtype": "float32",
                "bars_available": available_bars,
                "bars_retained": len(bars),
                "card_cutoff_tie": cutoff_tied,
                "selected_minmax_ties": tied_minmax if details else None,
                "objective": float(objective.detach()),
                "selected_bar_score": float(selected_score),
            }
            if details:
                row.update(
                    critical_edges=pairs.tolist(), selection_barcodes=bars.tolist(),
                    objective_endpoints=torch.stack((birth, death), dim=1).detach().cpu().tolist(),
                )
            rows.append(row)
        direction_values.append(value)
        direction_rows.append({
            "direction": "reference_to_latent" if reference_first else "latent_to_reference",
            "objective": float(value.detach()),
            "terms": rows,
        })
    return (direction_values[0] + direction_values[1]) * 0.5, {
        "contract": "rtdae.h1.v1",
        "coefficient_field": 2,
        "configuration": asdict(config),
        "observations": n,
        "teacher_frozen": True,
        "device": latent.device.type,
        "dtype": str(latent.dtype),
        "selection_detached": True,
        "ties": "engine edge representatives; canonical lifetime/edge order at truncation; equal min/max splits 50/50",
        "directions": direction_rows,
    }
