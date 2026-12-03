"""Verify a local Pulsar MCP Ball Mapper sweep on paired TruFor changes."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tomllib

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "installation" / "mcp"))
from mcp_smoke import client, payload


async def sweep(source, config, parent):
    sample = source["pulsar_input"]
    rows = sample["coordinates"]
    tags = sample["metadata"]
    fields = [f"pc{i + 1}" for i in range(len(rows[0]))]
    with TemporaryDirectory(prefix=".pulsar-geometry-", dir=parent) as temp:
        folder = Path(temp)
        inp = folder / "paired-displacements.csv"
        out = folder / "labels.csv"
        with inp.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        async with client(config, {"PULSAR_STORE_DIR": str(folder / "store")}) as server:
            imported = await payload(server, "ingest_dataset", {"path": str(inp)})
            dataset = {"dataset_id": imported["dataset_id"]}
            geometry = await payload(server, "characterize_dataset", dataset)
            configuration = await payload(server, "create_config", {**dataset, "intent": "paired_displacements"})
            graph = await payload(server, "run_topological_sweep", {**dataset, "include_config_yaml": True})
            run = {"run_id": graph["run_id"]}
            diagnosis = await payload(server, "diagnose_cosmic_graph", run)
            groups = await payload(server, "generate_cluster_dossier", {
                **run, "method": "components", "max_clusters": len(rows),
            })
            names = {str(group["cluster_id"]): f"component {group['cluster_id']}"
                     for group in groups["clusters"]}
            exported = await payload(server, "export_labeled_data", {
                **run, "cluster_assignment_id": groups["cluster_assignment_id"],
                "cluster_names": names, "output_path": str(out),
            })
        with out.open(encoding="utf-8", newline="") as stream:
            assigned = list(csv.DictReader(stream))
        if not (
            len(assigned) == len(rows) == len(tags) == exported["row_count"] == geometry["n_samples"]
            and geometry["n_features"] == len(fields)
        ):
            raise RuntimeError("Pulsar row or feature counts differ from input")
        counts, agreements, labels = defaultdict(Counter), defaultdict(set), []
        for row, expected, tag in zip(assigned, rows, tags):
            if any(not math.isclose(float(row[key]), value, abs_tol=1e-6, rel_tol=1e-6)
                   for key, value in zip(fields, expected)):
                raise RuntimeError("Pulsar export does not preserve coordinate row alignment")
            group = row["topological_cluster_id"]
            counts[group][tag["region"]] += 1
            agreements[tag["pair_id"]].add(group)
            labels.append({**tag, "component": group})
        config_yaml = graph.get("config_yaml", configuration.get("config_yaml", ""))
        return {
            "source_sha256": source["source_sha256"], "stage": sample["stage"],
            "implementation": "Pulsar 0.7.0 local stdio MCP",
            "method": "actual run_topological_sweep (ball-map grid and cosmic graph); components exported and verified",
            "projection": sample["format"],
            "input_rows": len(rows), "projected_features": len(fields),
            "input_csv_sha256": sha256(inp.read_bytes()).hexdigest(),
            "configuration_yaml": config_yaml,
            "construction_threshold": graph.get("construction_threshold"),
            "component_morphology": diagnosis["component_morphology"],
            "edges": diagnosis["scale"]["n_edges"],
            "region_counts_by_component": {key: dict(value) for key, value in counts.items()},
            "paired_regions_in_same_component": sum(len(tags) == 1 for tags in agreements.values()),
            "labels": labels,
            "export_sha256": sha256(out.read_bytes()).hexdigest(),
            "limitations": "descriptive graph on a compact projection; two regional rows from each source pair",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    project_config = tomllib.loads((LAB.parent / ".atlas-installed" / "config.toml").read_text())
    config = project_config["mcp_servers"]["neural_atlas_pulsar"]
    result = asyncio.run(asyncio.wait_for(sweep(source, config, args.output.parent.resolve()), timeout=90))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
