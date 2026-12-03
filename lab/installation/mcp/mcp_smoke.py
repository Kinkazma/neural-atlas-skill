#!/usr/bin/env python3
"""Qualify the project MCP entries on synthetic data and public documentation."""

import argparse
import asyncio
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import tomllib

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]


def client(config: dict, overrides: dict | None = None) -> Client:
    env = {name: os.environ[name] for name in config.get("env_vars", []) if name in os.environ}
    env.update(config.get("env", {}))
    env.update(overrides or {})
    return Client(StdioTransport(config["command"], config["args"], env=env, cwd=config["cwd"]))


async def payload(server: Client, tool: str, args: dict) -> dict:
    result = await server.call_tool(tool, args)
    data = result.structured_content or result.data
    if not isinstance(data, dict):
        raise ValueError(f"{tool} returned no structured object")
    return data


async def pulsar(config: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix=".pulsar-smoke-", dir=HERE) as tmp:
        folder = Path(tmp)
        inputs = folder / "three_groups.csv"
        outputs = folder / "labels.csv"
        with inputs.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["x", "y", "z"])
            writer.writerows((group * 10 + i / 8, group * 10 + (i * 3 % 7) / 8,
                              group * 10 + (i * 5 % 7) / 8)
                             for group in range(3) for i in range(12))

        async with client(config, {"PULSAR_STORE_DIR": str(folder / "store")}) as server:
            tools = await server.list_tools()
            ingested = await payload(server, "ingest_dataset", {"path": str(inputs)})
            data_args = {"dataset_id": ingested["dataset_id"]}
            description = await payload(server, "characterize_dataset", data_args)
            await payload(server, "create_config", {**data_args, "intent": "three_groups"})
            sweep = await payload(server, "run_topological_sweep", data_args)
            run_args = {"run_id": sweep["run_id"]}
            diagnostics = await payload(server, "diagnose_cosmic_graph", run_args)
            dossier = await payload(server, "generate_cluster_dossier", {**run_args, "method": "components"})
            names = {str(entry["cluster_id"]): f"Group {entry['cluster_id']}" for entry in dossier["clusters"]}
            exported = await payload(server, "export_labeled_data", {
                **run_args, "cluster_assignment_id": dossier["cluster_assignment_id"],
                "cluster_names": names, "output_path": str(outputs),
            })

        with outputs.open(newline="", encoding="utf-8") as stream:
            labels = list(csv.DictReader(stream))
        sizes = sorted(Counter(row["topological_cluster_id"] for row in labels).values())
        group_labels = [{row["topological_cluster_id"] for row in labels[12*i:12*(i+1)]} for i in range(3)]
        if (description["n_samples"] != 36 or description["n_features"] != 3
                or exported["row_count"] != 36 or sizes != [12, 12, 12]
                or any(len(group) != 1 for group in group_labels)
                or len(set().union(*group_labels)) != 3):
            raise ValueError("Pulsar synthetic groups or export did not match their expected membership")
        return {"status": "validated", "tool_count": len(tools), "input_shape": [36, 3],
                "components": diagnostics["component_morphology"]["top_component_sizes"],
                "edge_count": diagnostics["scale"]["n_edges"],
                "threshold": sweep["construction_threshold"], "csv_rows": exported["row_count"],
                "csv_sha256": hashlib.sha256(outputs.read_bytes()).hexdigest(),
                "membership_checked": True}


async def jupyter(config: dict) -> dict:
    results = []
    for values in ([1, 2, 3], [2, 4, 6]):
        async with client(config) as server:
            if [tool.name for tool in await server.list_tools()] != ["summarize_sample"]:
                raise ValueError("Jupyter registered an unexpected tool set")
            results.append(await payload(server, "summarize_sample", {"values": values}))
    if [(row["count"], row["mean"], row["sample_stdev"]) for row in results] != [(3, 2, 1), (3, 4, 2)]:
        raise ValueError("Unexpected statistics from Jupyter")
    return {"status": "validated", "fresh_stdio_sessions": 2, "results": results,
            "kernel_persistence": "not_tested"}


async def context7(config: dict) -> dict:
    query = "How do I register a typed Python function as a FastMCP tool?"
    async with client(config) as server:
        tools = sorted(tool.name for tool in await server.list_tools())
        if not {"query-docs", "resolve-library-id"}.issubset(tools):
            raise ValueError("Context7 did not expose both public-documentation tools")
        result = {"status": "available", "tools": tools, "credential_forwarded": bool(os.getenv("CONTEXT7_API_KEY"))}
        try:
            docs = await server.call_tool("query-docs", {"libraryId": "/jlowin/fastmcp", "query": query})
        except Exception as error:
            result["documentation_status"] = "blocked"
            # Report the known error classification without dumping arbitrary server output.
            message = str(error)
            result["error"] = "upstream_fetch_failed" if "fetch failed" in message.lower() else type(error).__name__
            return result
        text = "\n".join(item.text for item in docs.content if item.type == "text")
        if "fastmcp" not in text.lower() or not any(word in text for word in ("@mcp.tool", "Source:", "@server.tool")):
            result["documentation_status"] = "blocked" if "fetch failed" in text.lower() else "response_not_verified"
            return result
        result.update(status="validated", documentation_status="passed", library="/jlowin/fastmcp",
                      response_sha256=hashlib.sha256(text.encode()).hexdigest())
        return result


async def check(qualify, config: dict) -> dict:
    async with asyncio.timeout(90):
        return await qualify(config)


async def main() -> dict:
    config_file = PROJECT / ".atlas-installed/config.toml"
    with config_file.open("rb") as stream:
        configs = tomllib.load(stream)["mcp_servers"]
    checks = (pulsar, jupyter, context7)
    rows = await asyncio.gather(*(check(test, configs[f"neural_atlas_{test.__name__}"]) for test in checks))
    return {"schema_version": "1.0", "provenance": "synthetic", "tool_checks": {
        check.__name__: result for check, result in zip(checks, rows)
    }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = json.dumps(asyncio.run(main()), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(evidence)
    print(evidence, end="")
