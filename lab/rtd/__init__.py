"""Representation Topology Divergence for paired observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial.distance import pdist, squareform

DEFINITIONS = {
    "paper": "rtd.barannikov2022.cone.h1.v1",
    "triangular": "rtd.triangular.h1.v1",
    "legacy_repository": "rtd.repository.dense-clipped.h1.v1",
}


@dataclass(frozen=True)
class RTDConfig:
    """Configuration for exact filtration on each selected sample."""

    definition: str = "paper"
    normalization: str = "quantile"
    quantile: float = 0.9
    backend: str = "auto"
    sample_size: int | None = None
    repetitions: int = 1
    seed: int = 0
    persistence_backend: str = "cpu"

    def __post_init__(self) -> None:
        if self.definition not in DEFINITIONS:
            raise ValueError(f"unknown RTD definition {self.definition!r}")
        if self.normalization not in ("quantile", "none"):
            raise ValueError("normalization must be quantile or none")
        if not 0.0 < self.quantile <= 1.0:
            raise ValueError("quantile must be in (0, 1]")
        if self.backend not in ("auto", "cpu", "mps", "metal"):
            raise ValueError("backend must be auto, cpu, mps or metal")
        if self.persistence_backend not in ("cpu", "metal"):
            raise ValueError("persistence_backend must be cpu or metal")
        if self.sample_size is not None and (
            type(self.sample_size) is not int or self.sample_size < 2
        ):
            raise ValueError("sample_size must be an integer >= 2")
        if type(self.repetitions) is not int or self.repetitions < 1:
            raise ValueError("repetitions must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


def _text_ids(ids: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(ids, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of identifiers")
    entries = tuple(ids)
    if any(not isinstance(item, str) or not item for item in entries):
        raise ValueError(f"{label} must contain nonempty strings")
    if len(entries) != len(set(entries)):
        raise ValueError(f"{label} must contain unique identifiers")
    return entries


def _real_matrix(value, label: str, backend: str):
    torch = sys.modules.get("torch")
    if torch is not None and torch.is_tensor(value):
        if value.is_complex() or value.dtype == torch.bool:
            raise ValueError(f"{label} must contain real-valued features")
        if backend in ("mps", "metal") and value.device.type == "mps":
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{label} must contain finite features")
            return value.detach()
        value = value.detach().to(device="cpu", dtype=torch.float64).numpy()

    matrix = np.asarray(value)
    if matrix.dtype.kind not in "fiu":
        raise ValueError(f"{label} must contain real-valued features")
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label} must contain finite features")
    return matrix


def cpu_distances(matrix: np.ndarray) -> np.ndarray:
    """Euclidean distances via direct coordinate differences in float64."""
    distances = squareform(pdist(matrix, metric="euclidean"))
    if not np.isfinite(distances).all():
        raise ValueError("CPU distance overflow. Rescale feature coordinates.")
    return distances


def auxiliary_matrix(first: np.ndarray, second: np.ndarray, definition: str) -> np.ndarray:
    """Filtration weights for the complete directional R-Cross construction.

    Inputs are symmetric, nonnegative, hollow, finite dissimilarity matrices.
    Direction first -> second; missing edges are positive infinity.
    """
    n = first.shape[0]
    minimum = np.minimum(first, second)
    if definition == "paper":
        result = np.full((2 * n + 1, 2 * n + 1), np.inf)
        # Original vertices A, duplicate vertices A', then the cone point O.
        cross = first.copy()
        cross[np.tril_indices(n, -1)] = np.inf
        result[:n, :n] = first
        result[:n, n:2 * n] = cross
        result[n:2 * n, :n] = cross.T
        result[n:2 * n, n:2 * n] = minimum
        result[:n, -1] = 0.0
        result[-1, :n] = 0.0
        result[-1, -1] = 0.0
        return result

    if definition not in ("triangular", "legacy_repository"):
        raise ValueError(f"unknown RTD definition {definition!r}")
    result = np.zeros((2 * n, 2 * n))
    result[n:, :n] = first
    if definition == "triangular":
        result[n:, :n][np.tril_indices(n, -1)] = np.inf
    result[:n, n:] = result[n:, :n].T
    result[n:, n:] = minimum
    if definition == "legacy_repository":
        result[result < first.mean() * 1e-6] = 0.0
    return result


def _sparse_filtration(matrix: np.ndarray) -> coo_matrix:
    # Only off-diagonal allowed edges are inserted. A COO constructor using
    # explicit coordinates retains stored zeros. Converting the dense weights
    # with coo_matrix(matrix) would omit these edges and change the filtration.
    rows, columns = np.triu_indices(matrix.shape[0], 1)
    weights = matrix[rows, columns]
    finite = np.isfinite(weights)
    if finite.any() and weights[finite].max() > np.finfo(np.float32).max:
        raise ValueError("filtration weights exceed Ripser float32 range")
    return coo_matrix(
        (weights[finite].astype(np.float32), (rows[finite], columns[finite])),
        shape=matrix.shape,
    )


def flag_diagrams(matrix: np.ndarray) -> dict[str, list[list[float | None]]]:
    """Compute ordinary H0/H1 without treating zero edges as absent."""
    from ripser import ripser

    result = ripser(_sparse_filtration(matrix), distance_matrix=True, maxdim=1, coeff=2)
    diagrams = {}
    for dimension, values in enumerate(result["dgms"]):
        bars = sorted(
            (float(birth), float(death)) for birth, death in values if birth < death
        )
        diagrams[str(dimension)] = [
            [birth, death if math.isfinite(death) else None] for birth, death in bars
        ]
    return diagrams


def _direction(
    first, second, definition: str, source: str, target: str, persistence_backend: str,
) -> dict:
    start = perf_counter()
    auxiliary = auxiliary_matrix(first, second, definition)
    filtration_seconds = perf_counter() - start
    start = perf_counter()
    persistence_details = {}
    if persistence_backend == "metal":
        from .metal_persistence import flag_persistence

        gpu = flag_persistence(auxiliary)
        diagrams = gpu["barcodes"]
        persistence_details = {
            "critical_edges": gpu["generators"],
            "persistence_statistics": gpu["statistics"],
        }
    else:
        diagrams = flag_diagrams(auxiliary)
    persistence_seconds = perf_counter() - start
    essential = {
        dimension: sum(death is None for _, death in bars)
        for dimension, bars in diagrams.items()
    }
    score = None
    if essential["1"] == 0:
        score = math.fsum(death - birth for birth, death in diagrams["1"])
    return {
        "from": source,
        "to": target,
        "score": score,
        "barcodes": diagrams,
        "essential_classes": essential,
        **persistence_details,
        "timing": {
            "filtration_seconds": filtration_seconds,
            "persistence_seconds": persistence_seconds,
        },
    }


def _draw_indices(n: int, config: RTDConfig) -> list[np.ndarray]:
    if config.sample_size is None or config.sample_size == n:
        if config.repetitions != 1:
            raise ValueError("multiple draws require sample_size smaller than the population")
        return [np.arange(n)]
    if config.sample_size > n:
        raise ValueError("sample_size cannot exceed the population")
    rng = np.random.default_rng(config.seed)
    return [
        np.sort(rng.choice(n, config.sample_size, replace=False))
        for _ in range(config.repetitions)
    ]


def compare_representations(
    x,
    y,
    x_ids: Sequence[str],
    y_ids: Sequence[str],
    config: RTDConfig = RTDConfig(),
    *,
    evidence_ids: Sequence[str],
) -> dict:
    """Compare two finite observation-by-feature arrays with identical ordered IDs.

    The evidence IDs refer to the caller's provenance records for the inputs.
    No gradients are captured. CPU computes quantiles and prepares the graph.
    The distance and persistence engines are selected independently. A requested
    Metal engine either succeeds or reports an error.
    """
    start = perf_counter()
    x_ids = _text_ids(x_ids, "x_ids")
    y_ids = _text_ids(y_ids, "y_ids")
    evidence_ids = _text_ids(evidence_ids, "evidence_ids")
    if x_ids != y_ids:
        raise ValueError("x_ids and y_ids must be identical and in the same order")
    if not evidence_ids:
        raise ValueError("at least one evidence ID is required")
    n = len(x_ids)
    if n < 2:
        raise ValueError("RTD requires a minimum of two paired observations")

    if config.persistence_backend == "metal":
        from .metal_persistence import MAX_VERTICES

        draw_size = n if config.sample_size is None else config.sample_size
        cone = int(config.definition == "paper")
        if draw_size <= n and 2 * draw_size + cone > MAX_VERTICES:
            maximum = (MAX_VERTICES - cone) // 2
            raise ValueError(
                f"Metal RTD allows at most {maximum} paired observations per draw "
                f"for definition {config.definition!r}. Set sample_size <= {maximum}."
            )
    indices = _draw_indices(n, config)

    backend = "cpu" if config.backend == "auto" else config.backend
    x = _real_matrix(x, "x", backend)
    y = _real_matrix(y, "y", backend)
    if any(item.ndim != 2 or item.shape[0] != n or item.shape[1] == 0 for item in (x, y)):
        raise ValueError("x and y must be N-by-C arrays with N matching identifiers")

    if backend == "cpu":
        pairwise = cpu_distances
        distance_engine = "scipy.spatial.distance.pdist"
    else:
        from .metal import device_distances

        def pairwise(matrix):
            return device_distances(matrix, custom=backend == "metal")

        distance_engine = (
            "sherloq_mps_custom_metal" if backend == "metal" else "torch.cdist_mps_direct"
        )

    result = {
        "schema_version": "1.0",
        "status": "passed",
        "definition_id": DEFINITIONS[config.definition],
        "normalization": {
            "method": config.normalization,
            "quantile": config.quantile if config.normalization == "quantile" else None,
            "domain": "whole_square_including_diagonal",
            "interpolation": "linear",
            "scope": "per_draw_per_representation",
        },
        "pairing": {
            "n_observations": n,
            "ids_sha256": sha256(
                json.dumps(x_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "seed": config.seed,
            "draw_size": len(indices[0]),
            "repetitions": config.repetitions,
            "coverage": "full_population" if len(indices[0]) == n else "paired_subsamples",
        },
        "backends": {
            "requested": config.backend,
            "distances": distance_engine,
            "quantile": "numpy_cpu",
            "filtration": "numpy_cpu",
            "persistence_requested": config.persistence_backend,
            "persistence": (
                "sherloq_metal_gpu_f2" if config.persistence_backend == "metal" else "ripser.py_cpu_f2"
            ),
        },
        "precision": {
            "distance_dtype": "float64" if backend == "cpu" else "float32",
            "normalization_dtype": "float64",
            "persistence_dtype": "float32",
            "threshold": None,
            "coefficients": "F2",
        },
        "essential_classes": {},
        "evidence_ids": list(evidence_ids),
        "draws": [],
        "directions": [],
        "score": None,
        "reason": None,
    }
    for index in indices:
        draw = {"indices": index.tolist(), "sample_ids": [x_ids[i] for i in index]}
        result["draws"].append(draw)
        step = perf_counter()
        # Preserve the no-copy path for full coverage. torch index_select needs
        # device-specific indices only when inputs are already on MPS.
        first_input = x if len(index) == n else _sample(x, index)
        second_input = y if len(index) == n else _sample(y, index)
        first = pairwise(first_input).astype(np.float64, copy=False)
        second = pairwise(second_input).astype(np.float64, copy=False)
        draw["timing"] = {"distances_seconds": perf_counter() - step}

        step = perf_counter()
        if config.normalization == "quantile":
            scales = [float(np.quantile(item, config.quantile)) for item in (first, second)]
        else:
            scales = [1.0, 1.0]
        draw["scales"] = scales
        if 0.0 in scales:
            result["status"] = "degenerate_scale"
            result["reason"] = "At least one draw has a zero normalization quantile."
            break
        first = first / scales[0]
        second = second / scales[1]
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise ValueError("normalized distances exceed float64 range")
        draw["timing"]["normalization_seconds"] = perf_counter() - step
        draw["directions"] = [
            _direction(first, second, config.definition, "x", "y", config.persistence_backend),
            _direction(second, first, config.definition, "y", "x", config.persistence_backend),
        ]
        if any(item["score"] is None for item in draw["directions"]):
            result["status"] = "failed"
            result["reason"] = "Essential H1 detected in a full R-Cross filtration."
            break

    if result["status"] == "passed":
        result["directions"] = [
            {
                "from": source,
                "to": target,
                "score": math.fsum(draw["directions"][i]["score"] for draw in result["draws"])
                / len(result["draws"]),
            }
            for i, (source, target) in enumerate((("x", "y"), ("y", "x")))
        ]
        result["score"] = math.fsum(item["score"] for item in result["directions"]) / 2.0
    result["essential_classes"] = {
        direction: {
            dimension: [
                draw["directions"][i]["essential_classes"][dimension]
                for draw in result["draws"]
                if "directions" in draw
            ]
            for dimension in ("0", "1")
        }
        for i, direction in enumerate(("x_to_y", "y_to_x"))
    }
    result["timing"] = {"total_seconds": perf_counter() - start}
    return result


def _sample(matrix, index: np.ndarray):
    if isinstance(matrix, np.ndarray):
        return matrix[index]
    import torch

    device_index = torch.from_numpy(index).to(matrix.device)
    return matrix.index_select(0, device_index)
