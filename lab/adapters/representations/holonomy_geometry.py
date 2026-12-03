"""HolonomyLib persistence and Forman curvature on compact held-out data."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
import torch
from holonomy_lib.discrete_geometry import forman_ricci_augmented
from holonomy_lib.topology import persistence_diagrams


def distances(points):
    return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)


def graph(d, k):
    neighbors = d.copy()
    np.fill_diagonal(neighbors, np.inf)
    choices = np.argsort(neighbors, axis=1, kind="stable")[:, :k]
    adjacency = np.zeros_like(d, dtype=bool)
    adjacency[np.arange(len(d))[:, None], choices] = True
    return adjacency | adjacency.T


def persistence(cases):
    scale = np.quantile(cases, .9, axis=(1, 2))
    if np.any(scale == 0):
        return None
    values = (cases / scale[:, None, None]).astype(np.float32)
    diagrams, valid = persistence_diagrams(
        torch.from_numpy(values), max_dim=1, input_is_distance=True, reduction_backend="python",
    )
    result = {}
    for i, role in enumerate(("authentic", "edited")):
        bars = {}
        for dim, (dgm, include) in enumerate(zip(diagrams, valid)):
            pairs = sorted(tuple(pair) for pair in dgm[i, include[i]].tolist() if pair[0] < pair[1])
            bars[str(dim)] = [[a, b if math.isfinite(b) else None] for a, b in pairs]
        result[role] = {"normalization_quantile": float(scale[i]), "barcodes": bars}
    return result


def curvature(cases):
    out = []
    n = cases.shape[1]
    edges = np.triu_indices(n, k=1)
    for k in (2, 3, 4):
        a, b = [graph(case, k) for case in cases]
        const = np.stack((a, b)).astype(np.float64)
        degrees = const.sum(axis=2)
        expected = (4 - degrees[:, :, None] - degrees[:, None, :] + 3 * (const @ const)) * const
        actual = forman_ricci_augmented(torch.from_numpy(const)).numpy()
        np.testing.assert_array_equal(actual, expected)
        da, db = a[edges], b[edges]
        shared = da & db
        aa, bb = [array[edges] for array in actual]
        out.append({
            "neighbors": k,
            "authentic_edges": int(da.sum()),
            "edited_edges": int(db.sum()),
            "shared_edges": int(shared.sum()),
            "edge_jaccard": float(shared.sum() / (da | db).sum()),
            "authentic_median_curvature": float(np.median(aa[da])),
            "edited_median_curvature": float(np.median(bb[db])),
            "shared_median_absolute_curvature_change": float(np.median(np.abs(aa[shared] - bb[shared])))
                if np.any(shared) else None,
            "kernel_matches_augmented_triangle_formula": True,
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = json.loads(args.input.read_text(encoding="utf-8"))
    result = {
        "source_sha256": source["source_sha256"],
        "implementation": "holonomy_lib.topology.persistence_diagrams and holonomy_lib.discrete_geometry.forman_ricci_augmented",
        "holonomy_lib_version": importlib.metadata.version("holonomy-lib"),
        "torch": str(torch.__version__),
        "backend": "CPU; CPython set-column persistence reduction",
        "distance_scope": "same ordered held-out images in a shared development PCA basis",
        "neighborhood": "undirected union k-nearest-neighbor graph; stable ties in image-ID order",
        "stages": {},
    }
    for stage, regions in source["compact_heldout_embeddings"].items():
        result["stages"][stage] = {}
        for region, doc in regions.items():
            x, y = (np.asarray(doc[k], dtype=np.float64) for k in ("authentic", "edited"))
            if len(doc["ids"]) != len(x) or x.shape != y.shape:
                raise ValueError("paired coordinates differ")
            cases = np.stack([distances(values) for values in (x, y)])
            result["stages"][stage][region] = {
                "pair_ids": doc["ids"], "dims": x.shape[1],
                "persistent_homology": persistence(cases),
                "augmented_forman": curvature(cases),
            }
    content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content)


if __name__ == "__main__":
    main()
