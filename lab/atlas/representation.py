"""Paired linear CKA and CPU persistence for the atlas."""

import importlib.metadata
import math

import numpy as np


def linear_cka(left_ids, left, right_ids, right):
    if left_ids != right_ids or len(set(left_ids)) != len(left_ids) or len(left_ids) != len(left) or len(left_ids) != len(right):
        raise ValueError("Identifiants appariés uniques et ordonnés requis pour CKA.")
    first = left - np.mean(left, axis=0)
    second = right - np.mean(right, axis=0)
    xx = np.linalg.norm(first.T @ first, "fro")
    yy = np.linalg.norm(second.T @ second, "fro")
    denominator = xx * yy
    return float(np.linalg.norm(first.T @ second, "fro") ** 2 / denominator) if denominator else None


def persistence(sample_ids, matrices, provenance):
    common = {
        "provenance": provenance, "sample_ids": sample_ids, "filtration": "Vietoris–Rips",
        "dimensions": [0, 1], "distance": "euclidean", "coefficient": 2,
        "normalization": None, "representation": "moyenne spatiale par canal",
        "essential_death_encoding": None,
    }
    try:
        from ripser import ripser
    except ModuleNotFoundError as error:
        if error.name != "ripser":
            raise
        return common | {"status": "unavailable", "reason": "Le module ripser est absent.", "backend": None}
    layers = {}
    for name, matrix in matrices.items():
        diagrams = ripser(matrix, maxdim=1, coeff=2)["dgms"]
        layers[name] = [
            [[float(birth), float(death) if math.isfinite(death) else None] for birth, death in diagram]
            for diagram in diagrams
        ]
    return common | {"status": "computed", "backend": "cpu/ripser.py",
                     "version": importlib.metadata.version("ripser"), "diagrams": layers}

