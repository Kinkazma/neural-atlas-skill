#!/usr/bin/env python3
"""Check the local Neural Topology plugin from an independent working directory."""

import argparse
import asyncio
from contextlib import suppress
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

LAB = Path(__file__).resolve().parent.parent
PROJECT = LAB.parent
DEFAULT_ROOT = LAB.parent / ".atlas-installed" / "marketplace" / "plugins" / "neural-topology"
PH = "persistent_homology"
RTD = "representation_topology_divergence"
FIT = "fit_rtd_autoencoder"
EVALUATE = "evaluate_rtd_autoencoder"
RESUME = "resume_rtd_autoencoder"
ENCODE = "encode_rtd_autoencoder"
CAPABILITIES = "neural_topology_capabilities"
REQUIRED = {PH, RTD, FIT, EVALUATE, RESUME, ENCODE, CAPABILITIES}

SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]
COLLAPSED = [[0], [0], [0], [0]]
IDS = ["rang-α", "rang-2", "rang-3", "rang-4"]
SQUARE_GRAPH = [[0, 1, None, 1], [1, 0, 1, 2], [None, 1, 0, 1], [1, 2, 1, 0]]


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def manifest_transport(root, workspace):
    manifest = load_json(root / "mcp.json")
    name, server = next(iter(manifest["mcpServers"].items()))

    def expand(value):
        return value.replace("${PLUGIN_ROOT}", str(root))

    assert server.get("type", "stdio") == "stdio"
    env = {key: expand(value) for key, value in server.get("env", {}).items()}
    config = StdioTransport(
        expand(server["command"]), [expand(arg) for arg in server.get("args", [])],
        env=env, cwd=str(workspace),
    )
    return name, config


async def call(client, name, args):
    result = await client.call_tool(name, args, timeout=120)
    response = result.structured_content or result.data
    if not isinstance(response, dict):
        raise ValueError(f"MCP {name} did not return a structured object")
    if set(response) == {"result"} and isinstance(response["result"], dict):
        return response["result"]
    return response


async def reject(client, name, args, message=None):
    result = await client.call_tool(name, args, raise_on_error=False, timeout=30)
    if not result.is_error:
        raise AssertionError(f"MCP {name} unexpectedly accepted a negative control")
    if message is not None:
        reason = "\n".join(item.text for item in result.content if item.type == "text").lower()
        if message not in reason:
            raise AssertionError(f"MCP {name} rejected the call but omitted diagnostic {message!r}: {reason[:220]}")
    return True


def locate(document, key):
    if not isinstance(document, dict):
        raise AssertionError(f"Expected a JSON object when looking for {key}")
    if key in document:
        return document[key]
    # Some file outputs store the scientific payload in the compact response envelope.
    if isinstance(document.get("result"), dict):
        return locate(document["result"], key)
    raise AssertionError(f"Missing key {key}; available keys: {sorted(document)}")


def ensure_independent(workspace):
    assert not workspace.resolve().is_relative_to(PROJECT.resolve())
    assert not any((workspace / name).exists() for name in (".codex", "AGENTS.md", ".git"))


async def qualify_ph(client, workspace):
    circle = workspace / "square result.json"
    ph_call = {"points": SQUARE, "backend": "metal", "verify_cpu": True, "output_path": str(circle)}
    response = await call(client, PH, ph_call)
    result = load_json(circle)
    bars = locate(result, "barcodes")
    assert len(bars["1"]) == 1 and bars["1"][0][0] == 1
    assert math.isclose(bars["1"][0][1], math.sqrt(2), rel_tol=2e-7, abs_tol=0)
    assert bars["0"] == [[0.0, 1.0]] * 3 + [[0.0, None]]
    assert "metal" in locate(result, "backends")["reduction"].lower()
    assert locate(result, "parity")["exact_float32_barcode_match"] is True

    before = digest(circle)
    await reject(client, PH, ph_call, "exist")
    assert digest(circle) == before

    weighted_input = workspace / "arêtes pondérées.json"
    weighted_output = workspace / "cycle essentiel.json"
    write_json(weighted_input, {"matrix": SQUARE_GRAPH})
    await call(client, PH, {"input_path": str(weighted_input), "threshold": 1, "output_path": str(weighted_output)})
    sparse_result = load_json(weighted_output)
    assert locate(sparse_result, "barcodes")["1"] == [[1.0, None]]
    assert locate(sparse_result, "finite_edges") == 4
    assert locate(sparse_result, "threshold") == 1

    illegal_output = workspace / "should-not-exist.json"
    await reject(client, PH, {"points": SQUARE, "matrix": SQUARE_GRAPH, "output_path": str(illegal_output)})
    assert not illegal_output.exists()
    await reject(client, PH, {"input_path": str(workspace / "nonexistent.json")})
    await reject(client, PH, {"points": SQUARE, "output_path": "relative-test-output.json"}, "absolute")
    assert not (workspace / "relative-test-output.json").exists()
    await reject(client, PH, {"matrix": [[0, 1], [2, 0]]}, "symmetric")
    return {
        "metal_square_h1": bars["1"], "cpu_threshold_square_h1": locate(sparse_result, "barcodes")["1"],
        "cpu_metal_parity": True, "structured_response_keys": sorted(response),
        "exclusive_output_preserved_sha256": before, "negative_controls": 5,
    }


async def qualify_rtd(client, workspace):
    target = workspace / "RTD inline.json"
    rtd_args = {"x": SQUARE, "y": COLLAPSED, "x_ids": IDS, "y_ids": IDS, "normalization": "none",
                "distance_backend": "cpu", "persistence_backend": "metal", "verify_cpu": True,
                "output_path": str(target)}
    response = await call(client, RTD, rtd_args)
    result = load_json(target)
    assert locate(result, "status") == "passed"
    assert locate(result, "score") == 1.5
    assert "metal" in locate(result, "backends")["persistence"].lower()
    assert [item["score"] for item in locate(result, "directions")] == [3.0, 0.0]
    observed_ids = locate(result, "draws")[0]["sample_ids"]
    assert observed_ids == IDS

    await reject(client, RTD, {**rtd_args, "output_path": None, "y_ids": IDS[::-1]})
    await reject(client, RTD, {**rtd_args, "output_path": None, "x_ids": [IDS[0]] * 4, "y_ids": [IDS[0]] * 4})
    degenerate = await call(client, RTD, {**rtd_args, "output_path": None, "normalization": "quantile",
                                          "verify_cpu": False, "persistence_backend": "cpu"})
    assert locate(degenerate, "status") == "degenerate_scale"
    assert locate(degenerate, "score") is None

    input_file = workspace / "RTD observations.json"
    file_target = workspace / "RTD document.json"
    write_json(input_file, {"x": SQUARE, "y": COLLAPSED, "x_ids": IDS, "y_ids": IDS,
                            "config": {"backend": "cpu", "persistence_backend": "cpu", "normalization": "none"}})
    await call(client, RTD, {"input_path": str(input_file), "output_path": str(file_target)})
    file_result = load_json(file_target)
    assert locate(file_result, "score") == 1.5 and locate(file_result, "draws")[0]["sample_ids"] == IDS
    return {
        "score": locate(result, "score"), "scores_by_direction": [3.0, 0.0],
        "paired_unicode_ids_preserved": True, "inline_and_file_input": True,
        "collapsed_quantile": "degenerate_scale", "negative_controls": 2,
        "structured_response_keys": sorted(response),
    }


def artifact_matches(path, descriptor):
    assert Path(descriptor["path"]).resolve() == path.resolve()
    assert path.stat().st_size == descriptor["size_bytes"]
    assert digest(path) == descriptor["sha256"]


async def qualify_ae(client, workspace):
    initial = workspace / "réseau jouet.pt"
    resumed = workspace / "réseau repris.pt"
    evaluation_file = workspace / "mesures sur retenue.json"
    encoding_file = workspace / "activations appariées.json"
    training = {"epochs": 1, "warmup_epochs": 0, "batch_size": 16, "eval_examples": 12}
    fit_result = await call(client, FIT, {"dataset": "toy", "training": training,
                                         "topology": {"generators": "metal"}, "output_path": str(initial)})
    assert fit_result["epochs_completed"] == 1 and fit_result["dataset"]["provenance"] == "synthetic"
    assert fit_result["evaluation"]["topology_examples"] == 12
    assert fit_result["evaluation"]["topology"]["directions"][0]["terms"][0]["generator_engine"] == "metal"
    assert initial.is_file() and fit_result["checkpoint_sha256"] == digest(initial)
    before = digest(initial)

    resume_result = await call(client, RESUME, {"epochs": 1, "checkpoint_path": str(initial),
                                                "output_path": str(resumed)})
    assert resume_result["epochs_completed"] == 2 and digest(initial) == before
    assert resumed.is_file() and resume_result["checkpoint_sha256"] == digest(resumed)
    assert resume_result["model_sha256"] != fit_result["model_sha256"]

    evaluated = await call(client, EVALUATE, {"checkpoint_path": str(resumed), "output_path": str(evaluation_file)})
    assert evaluated["evaluation"] == resume_result["evaluation"]
    assert evaluated["model_sha256"] == resume_result["model_sha256"]
    artifact_matches(evaluation_file, evaluated["artifact"])

    source = workspace / "encodage personnalisé.json"
    ordered = ["alpha-retour", "échantillon-2", "omega"]
    write_json(source, {"ids": ordered, "features": [[0.3, 0.1, 0.2, 0.0, 0.4],
                                                     [-0.5, 1, 0.7, -0.4, -0.3],
                                                     [0.2, 0, 0, 0, -0.3]]})
    forward = {"checkpoint_path": str(resumed), "data_path": str(source), "reconstruct": True}
    inline_encoded = await call(client, ENCODE, forward)
    assert inline_encoded["artifact"] is None and inline_encoded["latent_shape"] == [3, 2]
    assert not {"latents", "reconstructions", "ids", "samples"} & set(inline_encoded)
    saved = await call(client, ENCODE, {**forward, "output_path": str(encoding_file)})
    artifact_matches(encoding_file, saved["artifact"])
    encoded = load_json(encoding_file)
    assert encoded["ids"] == ordered and saved["reconstruction_shape"] == [3, 5]
    assert all(len(row) == 5 for row in encoded["reconstructions"])
    assert len(encoded["latents"]) == 3 and all(len(row) == 2 for row in encoded["latents"])

    before_output = digest(encoding_file)
    await reject(client, ENCODE, {**forward, "output_path": str(encoding_file)}, "exist")
    assert digest(encoding_file) == before_output
    await reject(client, EVALUATE, {"checkpoint_path": str(workspace / "missing.pt")})
    await reject(client, EVALUATE, {"checkpoint_path": str(workspace)}, "regular file")
    await reject(client, FIT, {"dataset": "toy", "training": training, "output_path": str(initial)}, "exist")
    assert digest(initial) == before
    await reject(client, RESUME, {"checkpoint_path": str(initial), "output_path": str(initial), "epochs": 1}, "exist")
    assert digest(initial) == before
    occupied = workspace / "checkpoint-linked.pt"
    occupied.symlink_to(initial)
    await reject(client, RESUME, {"checkpoint_path": str(resumed), "output_path": str(occupied), "epochs": 1}, "exist")
    assert occupied.is_symlink() and digest(initial) == before
    return {
        "epochs_completed": 2, "checkpoint_hashes_verified": True, "original_checkpoint_preserved": True,
        "heldout_roundtrip_exact": True, "generator_engine": "metal",
        "latent_shape": saved["latent_shape"], "reconstruction_shape": saved["reconstruction_shape"],
        "saved_encoding_ids_in_order": True, "unrequested_arrays_omitted": True,
        "nonregular_checkpoint_rejected": True, "existing_output_symlink_preserved": True, "negative_controls": 6,
    }


async def qualify_protocol(plugin_root, workspace):
    ensure_independent(workspace)
    name, transport = manifest_transport(plugin_root, workspace)
    async with Client(transport, timeout=120) as client:
        offered = {tool.name: tool for tool in await client.list_tools()}
        assert REQUIRED == offered.keys(), offered.keys()
        assert all(offered[name].description for name in REQUIRED)
        assert {"backend", "matrix", "points"} <= offered[PH].input_schema["properties"].keys()
        assert {"checkpoint_path", "output_path"} <= offered[RESUME].input_schema["properties"].keys()

        async with asyncio.timeout(90):
            capabilities = await call(client, CAPABILITIES, {})
            assert capabilities["metal_available"] and capabilities["homology_degrees"] == [0, 1]
            assert capabilities["coefficient_field"] == 2
            assert capabilities["rtdae_actions"] == ["fit", "evaluate", "resume", "encode"]
            ph = await qualify_ph(client, workspace)
            rtd = await qualify_rtd(client, workspace)
            ae = await qualify_ae(client, workspace)

    async with Client(transport, timeout=30) as client:
        assert {tool.name for tool in await client.list_tools()} == offered.keys()
        observed = await call(client, EVALUATE, {"checkpoint_path": str(workspace / "réseau repris.pt")})
        assert observed["evaluation"]["topology_examples"] == 12
    manifest = load_json(plugin_root / "plugin.json")
    return {"server_name": name, "plugin_version": manifest["version"], "plugin_root": str(plugin_root),
            "launch_manifest_sha256": digest(plugin_root / "mcp.json"),
            "tools": sorted(offered), "capabilities": capabilities, "outside_sherloq": True,
            "fresh_stdio_session_reload": True, "ph": ph, "rtd": rtd, "rtd_ae": ae}


async def qualify_native_discovery(codex, server_name, marketplace, workspace):
    ensure_independent(workspace)
    process = await asyncio.create_subprocess_exec(
        codex, "app-server", "--stdio", cwd=workspace,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )

    async def request(method, *, identity=None, parameters=None):
        message = {"jsonrpc": "2.0", "method": method}
        if identity is not None:
            message["id"] = identity
        if parameters is not None:
            message["params"] = parameters
        process.stdin.write((json.dumps(message) + "\n").encode())
        await process.stdin.drain()
        if identity is None:
            return None
        while True:
            line = await process.stdout.readline()
            if not line:
                raise RuntimeError(f"Codex App Server exited before replying to {method}")
            response = json.loads(line)
            if response.get("id") != identity:
                continue
            if "error" in response:
                raise RuntimeError(f"{method} returned {response['error']['message']}")
            return response["result"]

    try:
        async with asyncio.timeout(35):
            init = await request("initialize", identity=1, parameters={
                "clientInfo": {"name": "neural-topology-qualification", "version": "1.0"},
                "capabilities": {"experimentalApi": True},
            })
            await request("initialized")
            package = await request("plugin/read", identity=2, parameters={
                "marketplacePath": str(marketplace), "pluginName": "neural-topology",
            })
            response = await request("mcpServerStatus/list", identity=3, parameters={
                "serverName": server_name, "detail": "toolsAndAuthOnly", "limit": 1,
            })
        detail = package["plugin"]
        summary = detail["summary"]
        assert summary["installed"] is True and summary["enabled"] is True
        assert server_name in detail["mcpServers"]
        skills = [row["name"] for row in detail["skills"] if row["enabled"]]
        assert "neural-topology:neural-topology-analysis" in skills
        servers = [row for row in response["data"] if row["name"] == server_name]
        if len(servers) != 1:
            raise AssertionError(f"No installed server named {server_name} reported by Codex App Server")
        offered = servers[0]["tools"]
        tools = {value["name"] for value in offered.values()}
        if REQUIRED != tools:
            raise AssertionError(f"Codex App Server tool list mismatch: {sorted(REQUIRED ^ tools)}")
        assert servers[0].get("toolsError") is None
        assert servers[0].get("serverCapabilities") is not None
        return {
            "client": "codex app-server stdio", "client_user_agent": init["userAgent"],
            "plugin_id": summary["id"], "plugin_version": summary["localVersion"],
            "plugin_installed_and_enabled": True, "active_skills": skills,
            "server_name": server_name, "tools": sorted(tools), "outside_sherloq": True,
            "server_initialized": True, "new_conversation_created": False,
        }
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.communicate(), 3)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--native-server", help="Check the specified installed Codex App Server MCP name")
    marketplace = DEFAULT_ROOT.parents[1] / ".agents" / "plugins" / "marketplace.json"
    parser.add_argument("--native-marketplace", type=Path, default=marketplace)
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="neural-topology – external workspace ") as temporary:
        workspace = Path(temporary)
        if args.native_server:
            report = asyncio.run(qualify_native_discovery(args.codex, args.native_server, args.native_marketplace.resolve(), workspace))
        else:
            report = asyncio.run(qualify_protocol(args.plugin_root.resolve(), workspace))
    contents = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(contents)
    print(contents, end="")


if __name__ == "__main__":
    main()
