"""Exact ordinary H0/H1 persistence on an Apple GPU for float32 flag weights.

The host validates the graph and sorts finite edges. Metal performs union-find,
apparent pair elimination and all residual column reductions over F2.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from .metal import require_mps

MAX_VERTICES = 1024
DEFAULT_MEMORY_LIMIT_BYTES = 512 * 1024**2
CANDIDATE_TILE = 1 << 19
PROJECTION_TILE = 1 << 14


class MetalPersistenceLimitError(RuntimeError):
    """The given graph requires more than the requested Metal workspace."""


@lru_cache(maxsize=1)
def _persistence_library():
    torch = require_mps()
    if not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("PyTorch does not provide the required Metal shader compiler")
    source = Path(__file__).with_name("persistence.metal").read_text(encoding="utf-8")
    return torch.mps.compile_shader(source)


def _prepare_edges(matrix):
    matrix = np.asarray(matrix)
    if (
        matrix.ndim != 2 or not 1 <= len(matrix) <= MAX_VERTICES
        or matrix.shape[0] != matrix.shape[1] or matrix.dtype.kind not in "fiu"
    ):
        raise ValueError(f"expected a square real graph with 1–{MAX_VERTICES} vertices")
    if (
        np.isnan(matrix).any() or np.any(matrix < 0)
        or not np.array_equal(matrix, matrix.T) or np.any(np.diag(matrix) != 0)
    ):
        raise ValueError("expected symmetric nonnegative weights and an exactly zero diagonal")

    n = len(matrix)
    first, second = np.triu_indices(n, k=1)
    weights = matrix[first, second]
    finite = np.isfinite(weights)
    weights = weights[finite]
    if weights.max(initial=0) > np.finfo(np.float32).max:
        raise ValueError("filtration weights exceed float32 range")
    weights = weights.astype(np.float32)
    first = first[finite]
    second = second[finite]
    order = np.lexsort((second, first, weights))
    edges = np.column_stack((first[order], second[order])).astype(np.int32)
    rank = np.full((n, n), -1, dtype=np.int32)
    edge_order = np.arange(len(edges), dtype=np.int32)
    rank[edges[:, 0], edges[:, 1]] = edge_order
    rank[edges[:, 1], edges[:, 0]] = edge_order
    return weights[order], edges, rank


def _check_workspace(bytes_needed: int, limit: int) -> None:
    if bytes_needed > limit:
        raise MetalPersistenceLimitError(
            f"Metal persistence workspace requires {bytes_needed:,} bytes, "
            f"but its configured limit is {limit:,} bytes"
        )


def _render(n, weights, edges, kind, death):
    tree_weights = weights[kind == -1]
    h0 = [[0., float(v)] for v in tree_weights if v > 0]
    h0.extend([[0., None] for _ in range(n - len(tree_weights))])

    finite = []
    essential = [float(w) for w in weights[kind == -2]]
    for rank in np.flatnonzero(kind >= 0):
        birth = float(weights[rank])
        partner = int(death[kind[rank]])
        if partner == -1:
            essential.append(birth)
            continue
        if not rank <= partner < len(weights):
            raise RuntimeError("Metal persistence returned an invalid pivot index")
        end = float(weights[partner])
        if end > birth:
            critical = [*edges[rank].tolist(), *edges[partner].tolist()]
            finite.append((birth, end, critical))

    finite.sort()
    h1 = [[birth, end] for birth, end, _ in finite]
    h1.extend([birth, None] for birth in essential)
    h1.sort(key=lambda bar: (bar[0], float("inf") if bar[1] is None else bar[1]))
    return {"0": h0, "1": h1}, {"1": [pair for _, _, pair in finite]}


def flag_persistence(matrix, *, memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES) -> dict:
    """Return barcodes, critical edge pairs for finite H1 bars, and GPU statistics.

    Arcs of weight +infinity are absent. Zero weights are valid. The critical
    edges follow ascending filtration weight, then lexicographic edges. The
    GPU matches the exact filtration induced by the float32 input weights.
    The explicit workspace limit covers owned GPU buffers, not PyTorch's cache.
    """
    if type(memory_limit_bytes) is not int or memory_limit_bytes <= 0:
        raise ValueError("memory_limit_bytes must be a positive integer")
    start = perf_counter()
    weights, edges, rank = _prepare_edges(matrix)
    n, e_count = len(rank), len(edges)
    prep_seconds = perf_counter() - start

    torch = require_mps()
    gpu_start = perf_counter()
    if not e_count:
        bars, generators = _render(n, weights, edges, np.empty(0, dtype=np.int32), [])
        return {
            "barcodes": bars,
            "generators": generators,
            "statistics": {
                "device": "mps", "vertices": n, "finite_edges": 0,
                "projection_only": True, "workspace_bytes": 0,
                "workspace_limit_bytes": memory_limit_bytes, "workspace_fraction": 0.,
                "host_order_seconds": prep_seconds, "device_seconds": 0.,
                "host_result_seconds": perf_counter() - gpu_start,
                "computed_filtration": "complete", "gpu_stages_executed": False,
                "residual_edge_candidates": 0, "unfillable_cycle_edges": 0,
                "apparent_pair_cancellations": 0, "expansion_rows": 0,
                "projected_words_per_row": 0, "screened_tiles": 0,
                "reduced_triangle_columns": 0, "residual_pairs": 0, "column_xors": 0,
            },
        }

    base_bytes = 4 * (n * n + 9 * e_count + 2 * n + 3)
    _check_workspace(base_bytes, memory_limit_bytes)
    kernels = _persistence_library()

    def upload(array):
        return torch.from_numpy(array).to("mps")

    def empty(size):
        return torch.empty(size, dtype=torch.int32, device="mps")

    rank_gpu = upload(rank)
    edges_gpu = upload(edges)
    relation = empty((e_count, 2))
    in_triangle = empty(e_count)
    parent = upload(np.arange(n, dtype=np.int32))
    tree_rank = upload(np.zeros(n, dtype=np.int32))
    kind = empty(e_count)
    expansion_row = empty(e_count)
    level = empty(e_count)
    build_level = empty(e_count)
    summary = upload(np.array([0, 0, -1], dtype=np.int32))

    kernels.classify_edges(edges_gpu, rank_gpu, relation, in_triangle, n, threads=(e_count,))
    for first in range(0, e_count, PROJECTION_TILE):
        kernels.project_cycle_basis(
            edges_gpu, relation, in_triangle, parent, tree_rank, kind, expansion_row,
            level, build_level, summary, first, min(first + PROJECTION_TILE, e_count),
            threads=(1,),
        )
    residual, rows, first_birth = summary.cpu().tolist()
    kind_cpu = kind.cpu().numpy()
    scheduled_level = build_level.cpu().numpy() if residual else None
    del in_triangle, parent, tree_rank, level, build_level, summary

    processed = xors = killed = tiles = 0
    workspace = base_bytes
    death_cpu = np.empty(0, dtype=np.int32)
    if residual:
        words = (residual + 31) // 32
        tile_edges = min(e_count - first_birth, max(1, CANDIDATE_TILE // n))
        mask_words = (tile_edges * n + 31) // 32
        reduce_bytes = 4 * (
            n * n + 6 * e_count + rows + rows * words + residual * words
            + 2 * words + residual + 4 + mask_words
        )
        workspace = max(workspace, reduce_bytes)
        _check_workspace(workspace, memory_limit_bytes)
        if max(rows * words, residual * words) >= 2**32:
            raise MetalPersistenceLimitError("Metal persistence workspace exceeds a 32-bit kernel index")

        scheduled = np.flatnonzero(scheduled_level >= 0).astype(np.int32)
        order = np.argsort(scheduled_level[scheduled], kind="stable")
        scheduled = scheduled[order]
        if scheduled.size != rows:
            raise RuntimeError("Metal persistence unexpectedly lost a projection row")
        scheduled_gpu = upload(scheduled)
        levels = scheduled_level[scheduled]
        schedule_breaks = np.r_[0, np.flatnonzero(np.diff(levels)) + 1, len(levels)]
        expansion = empty((rows, words))
        for first, end in zip(schedule_breaks[:-1], schedule_breaks[1:]):
            kernels.expand_projected_edges(
                scheduled_gpu, kind, relation, expansion_row, expansion, int(first), words,
                threads=(int(end - first) * words,),
            )

        mask = empty(mask_words)
        reduced = empty((residual, words))
        work = empty(words)
        death = upload(np.full(residual, -1, dtype=np.int32))
        pivots = empty(words)
        counters = upload(np.zeros(4, dtype=np.int32))
        for first in range(first_birth, e_count, tile_edges):
            length = min(tile_edges, e_count - first) * n
            active_words = (length + 31) // 32
            kernels.filter_triangles(
                edges_gpu, rank_gpu, relation, expansion_row, expansion, counters,
                mask, n, words, first, length, residual,
                threads=(active_words * 32,), group_size=(128,),
            )
            kernels.reduce_residual(
                edges_gpu, rank_gpu, expansion_row, expansion, mask, reduced, work,
                pivots, death, counters, n, words, first, active_words, residual,
                threads=(32,), group_size=(32,),
            )
            if first + tile_edges < e_count:
                kernels.normalize_expansion(
                    expansion, reduced, pivots, counters, words, residual,
                    threads=(32 * rows,), group_size=(128,),
                )
            tiles += 1
            if tiles % 8 == 0 and int(counters[0].cpu()) == residual:
                break
        death_cpu = death.cpu().numpy()
        killed, processed, xors, _ = counters.cpu().tolist()
        if np.count_nonzero(death_cpu != -1) != killed:
            raise RuntimeError("Metal persistence returned inconsistent pivot counts")

    device_seconds = perf_counter() - gpu_start
    start = perf_counter()
    bars, generators = _render(n, weights, edges, kind_cpu, death_cpu)
    return {
        "barcodes": bars,
        "generators": generators,
        "statistics": {
            "device": "mps",
            "computed_filtration": "complete",
            "gpu_stages_executed": True,
            "vertices": n,
            "finite_edges": e_count,
            "residual_edge_candidates": residual,
            "unfillable_cycle_edges": int(np.count_nonzero(kind_cpu == -2)),
            "apparent_pair_cancellations": int(np.count_nonzero(kind_cpu == -3)),
            "expansion_rows": rows,
            "projected_words_per_row": (residual + 31) // 32,
            "workspace_bytes": workspace,
            "workspace_limit_bytes": memory_limit_bytes,
            "workspace_fraction": workspace / memory_limit_bytes,
            "screened_tiles": tiles,
            "reduced_triangle_columns": processed,
            "residual_pairs": killed,
            "column_xors": xors,
            "projection_only": residual == 0,
            "host_order_seconds": prep_seconds,
            "device_seconds": device_seconds,
            "host_result_seconds": perf_counter() - start,
        },
    }
