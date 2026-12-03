"""Native Metal shaders dispatched through PyTorch's MPS runtime."""

from functools import lru_cache
import os
from pathlib import Path

import numpy as np


def require_mps():
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0"):
        raise RuntimeError("disable PYTORCH_ENABLE_MPS_FALLBACK for an explicit MPS backend")
    return torch


@lru_cache(maxsize=1)
def shader_library():
    torch = require_mps()
    compile_shader = getattr(torch.mps, "compile_shader", None)
    if compile_shader is None:
        raise RuntimeError("this PyTorch build has no torch.mps.compile_shader")
    shader = Path(__file__).with_name("kernels.metal").read_text(encoding="utf-8")
    return compile_shader(shader)


def _mps_points(matrix, torch):
    if torch.is_tensor(matrix) and matrix.device.type == "mps":
        values = matrix.to(dtype=torch.float32)
        return (values - values[0]).contiguous()
    # Preserve small separations after large common translations for f64
    # host inputs. An original f32 tensor can only preserve its recorded values.
    centered = np.asarray(matrix - matrix[0], dtype=np.float32, order="C")
    if not np.isfinite(centered).all():
        raise ValueError("centered coordinates exceed the GPU float32 range")
    return torch.from_numpy(centered).to("mps")


def device_distances(matrix, *, custom: bool) -> np.ndarray:
    """Evaluate direct Euclidean distances on MPS and transfer to host."""
    torch = require_mps()
    points = _mps_points(matrix, torch)
    n, channels = points.shape
    if custom:
        if 32 * n * n >= 2**32 or n * channels >= 2**32:
            raise ValueError("input exceeds the Metal distance kernel index range")
        distances = torch.empty((n, n), device="mps", dtype=torch.float32)
        shader_library().paired_distances(
            points, distances, n, channels, threads=(32 * n * n,), group_size=(128,)
        )
    else:
        distances = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")

    # The host consumer needs the whole matrix. This transfer waits on GPU
    # work before returning; benchmark code also synchronizes outside calls.
    result = distances.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("GPU distance overflow. Rescale feature coordinates.")
    return result


def apparent_pairs(matrix: np.ndarray) -> list[tuple[tuple[int, int], tuple[int, int, int]]]:
    """Bounded prototype. Its output is diagnostic and is not fed to Ripser."""
    torch = require_mps()
    if (
        matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
        or not 1 <= matrix.shape[0] <= 1024
        or np.isnan(matrix).any() or np.any(matrix < 0)
        or not np.array_equal(matrix, matrix.T) or np.any(np.diag(matrix) != 0)
    ):
        raise ValueError("expected symmetric nonnegative hollow graph with 1–1024 vertices")
    finite = np.isfinite(matrix)
    if matrix[finite].max() > np.finfo(np.float32).max:
        raise ValueError("edge weights exceed float32 range")
    weights = torch.from_numpy(np.ascontiguousarray(matrix, dtype=np.float32)).to("mps")
    candidates = torch.empty(weights.shape, device="mps", dtype=torch.int32)
    n = matrix.shape[0]
    shader_library().apparent_edge_triangle_pairs(weights, candidates, n, threads=(n * n,))
    partners = candidates.cpu().numpy()
    rows, columns = np.nonzero(partners >= 0)
    return [
        ((int(i), int(j)), tuple(sorted((int(i), int(j), int(partners[i, j])))))
        for i, j in zip(rows, columns)
    ]


def filtration_weights(first: np.ndarray, second: np.ndarray, definition: str) -> np.ndarray:
    """Assemble the untruncated cone or triangular matrix on Metal float32.

    Experimental host-to-host operation. Each argument already contains
    normalized Euclidean distances; the caller chooses normalization.
    """
    if definition not in ("paper", "triangular"):
        raise ValueError("Metal filtration supports paper and triangular modes")
    n = first.shape[0] if first.ndim == 2 else 0
    if not 1 <= n <= 1024:
        raise ValueError("Metal filtration supports 1–1024 paired observations")
    for distance in (first, second):
        if (
            distance.shape != (n, n) or not np.isfinite(distance).all()
            or np.any(distance < 0) or not np.array_equal(distance, distance.T)
            or np.any(np.diag(distance) != 0)
        ):
            raise ValueError("expected two finite, symmetric, hollow, nonnegative matrices")
        if distance.max() > np.finfo(np.float32).max:
            raise ValueError("filtration weights exceed float32 range")
    torch = require_mps()
    d = torch.from_numpy(np.ascontiguousarray(first, dtype=np.float32)).to("mps")
    e = torch.from_numpy(np.ascontiguousarray(second, dtype=np.float32)).to("mps")
    cone = int(definition == "paper")
    m = 2 * n + cone
    output = torch.empty((m, m), device="mps", dtype=torch.float32)
    shader_library().assemble_filtration(d, e, output, n, cone, threads=(m * m,))
    return output.cpu().numpy()
