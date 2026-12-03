"""Build a measured signed site-similarity graph from paired network observations."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

THRESHOLDS = (0.4, 0.6, 0.8)


def prepare(source_path):
    source = source_path.read_bytes()
    captured = json.loads(source)
    if captured["provenance"] != "observed":
        raise ValueError("A measured activation report is required")
    pairs = captured["pairs"]
    site_ids = [site["name"] for site in captured["capture_sites"]]
    if len(pairs) < 2 or not site_ids:
        raise ValueError("Provide at least two measured pairs and one capture site")
    if len({row["id"] for row in pairs}) != len(pairs):
        raise ValueError("Observations must have distinct pair IDs")
    if len(set(site_ids)) != len(site_ids):
        raise ValueError("Activation site identifiers must be distinct")
    matrix = []
    for row in pairs:
        values = []
        for name in site_ids:
            original = row["original"]["capture"][name]
            edited = row["edited"]["capture"][name]
            a = original["roi_channel_rms_mean"] - original["outside_channel_rms_mean"]
            b = edited["roi_channel_rms_mean"] - edited["outside_channel_rms_mean"]
            values.append(b - a)
        matrix.append(values)
    data = np.array(matrix, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError("Measured activation profiles contain a nonfinite value")
    centered = data - data.mean(axis=0)
    length = np.linalg.norm(centered, axis=0)
    edges, absent = [], []
    for i, j in combinations(range(len(site_ids)), 2):
        if length[i] == 0 or length[j] == 0:
            absent.append([site_ids[i], site_ids[j]])
            continue
        rho = float(np.clip((centered[:, i] @ centered[:, j]) / (length[i] * length[j]), -1, 1))
        edges.append([site_ids[i], site_ids[j], rho])
    return {
        "type": "observed_undirected_signed_similarity",
        "model": captured["identity"]["model_id"],
        "checkpoint_sha256": captured["identity"]["checkpoint_sha256"],
        "cohort_sha256": captured["cohort_sha256"],
        "observations_sha256": sha256(source).hexdigest(),
        "mechanism": "Pearson on paired image-level double differences (RMS_roi - RMS_outside)_edited - same_original",
        "pair_ids": [row["id"] for row in pairs],
        "thresholds": THRESHOLDS,
        "undefined_pairs": absent,
        "nodes": [{"id": name, "median": float(np.median(data[:, index])),
                   "x": math.cos(2 * math.pi * index / len(site_ids)),
                   "y": math.sin(2 * math.pi * index / len(site_ids))}
                  for index, name in enumerate(site_ids)],
        "edges": edges,
        "expected_counts": {str(threshold): sum(abs(edge[2]) >= threshold for edge in edges) for threshold in THRESHOLDS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the standalone graph")
    args = parser.parse_args()
    data = prepare(args.observations)
    if not (HERE / "graph.bundle.js").is_file():
        parser.error("install the viewer dependencies with install.py first")
    from shutil import copyfile
    args.output.mkdir(parents=True, exist_ok=False)
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (args.output / "activation-graph.json").write_text(raw, encoding="utf-8")
    (args.output / "data.js").write_text("globalThis.activationGraph = " + raw + ";\n", encoding="utf-8")
    (args.output / "index.html").write_text((HERE / "graph.html").read_text().replace("<!--COUNT-->", str(len(data["pair_ids"]))), encoding="utf-8")
    copyfile(HERE / "graph.bundle.js", args.output / "graph.bundle.js")
    print(args.output / "index.html")


if __name__ == "__main__":
    main()
