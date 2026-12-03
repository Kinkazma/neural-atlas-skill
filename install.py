#!/usr/bin/env python3
"""Install Neural Atlas and optionally configure it for a Codex project."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib

from verify import verify_files

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "lab"
LOCAL = ROOT / ".atlas-installed"
MCP = LAB / "installation/mcp"
PLUGIN = "neural-topology@neural-atlas-local"
MARKET = "neural-atlas-local"
PY = LAB / ".venv/bin/python"
SDK = MCP / ".venv/bin/python"
GRAPH = LAB / "readers/graph"

def run(*args, cwd=ROOT):
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)

def read_command(*args):
    result = subprocess.run(args, text=True, capture_output=True, check=True)
    return json.loads(result.stdout)

def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        try:
            stream.write(data)
            stream.close()
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)

def python_env(folder, version):
    interp = folder / "bin/python"
    if not interp.exists():
        if folder.exists():
            raise ValueError(f"Incomplete or occupied environment: {folder}")
        run("uv", "venv", "--python", version, folder)
    installed = subprocess.check_output([interp, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], text=True).strip()
    if installed != version:
        raise ValueError(f"{folder} needs Python {version}, found {installed}")
    return interp

def dependencies():
    for exe in ("uv", "node", "npm", "git"):
        if not shutil.which(exe):
            raise ValueError(f"Missing {exe}. See the installation prerequisites in README.md.")
    if int(subprocess.check_output(["node","-p","process.versions.node.split('.')[0]"],text=True)) < 22:
        raise ValueError("Use Node.js 22 or later.")
    mac = sys.platform == "darwin" and platform.machine() == "arm64"
    for folder, version, lock in [(LAB / ".venv", "3.11", LAB / "installation/core.lock"),
                                   (MCP / ".venv", "3.11", MCP / "requirements.lock"),
                                   (LAB / ".venv-holonomy", "3.12", LAB / "installation/holonomy.lock")]:
        py = python_env(folder, version)
        if lock.name == "requirements.lock":
            run("uv", "pip", "sync", "--python", py, "--require-hashes", lock)
        elif mac:
            run("uv", "pip", "sync", "--python", py, lock)
        else:
            if sys.platform.startswith("linux"):
                run("uv", "pip", "install", "--python", py, "--index-url", "https://download.pytorch.org/whl/cpu",
                    "torch==2.8.0", *(["torchvision==0.23.0"] if lock.name=="core.lock" else []))
            run("uv", "pip", "install", "--python", py, "-r", lock.with_suffix(".in"))
    channels = python_env(LAB / ".venv-channel-metrics", "3.12")
    run("uv", "pip", "install", "--python", channels, "numpy==1.26.4", "nptyping==2.5.0")
    # The published metrics use NumPy and nptyping. The separate dashboard is outside this module.
    run("uv", "pip", "install", "--python", channels, "--only-binary", ":all:", "--no-deps",
        "--require-hashes", "-r", LAB / "installation/channel-metrics.lock")
    for folder in (MCP, GRAPH):
        run("npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund", cwd=folder)
    run(GRAPH / "node_modules/.bin/esbuild", "sigma_graph.js", "--bundle", "--platform=browser", "--format=iife",
        "--outfile=graph.bundle.js", "--minify", cwd=GRAPH)

def marketplace():
    source = ROOT / "codex-marketplace"
    target = LOCAL / "marketplace"
    # Codex copies plugins into its cache. A generated absolute runtime path survives that copy.
    shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    path = target / "plugins/neural-topology/mcp.json"
    manifest = json.loads(path.read_text())
    manifest["mcpServers"]["neural_topology"]["env"] = {"NEURAL_TOPOLOGY_LAB": str(LAB)}
    put(path, (json.dumps(manifest, indent=2) + "\n").encode())
    return target

def servers(target):
    node = shutil.which("node")
    path = MCP / "node_modules"
    return {
        "neural_atlas_pulsar": {"command":node, "args":[str(path / "@krv-labs/pulsar/bin/pulsar.js"),"mcp"],
            "cwd":str(MCP), "env":{"PULSAR_STORE_DIR":str(LOCAL / "pulsar-store")},
            "startup_timeout_sec":35, "tool_timeout_sec":120},
        "neural_atlas_context7":{"command":node,"args":[str(path / "@upstash/context7-mcp/dist/index.js"),"--transport","stdio"],
            "cwd":str(MCP),"env_vars":["CONTEXT7_API_KEY"],"env":{"OTEL_SDK_DISABLED":"true"},
            "enabled_tools":["resolve-library-id","query-docs"],"startup_timeout_sec":45,"tool_timeout_sec":60},
        "neural_atlas_jupyter":{"command":str(SDK),"args":[str(MCP / "jupyter_stdio.py")],"cwd":str(MCP),
            "enabled_tools":["summarize_sample"],"env":{"PYTHONDONTWRITEBYTECODE":"1"},"startup_timeout_sec":50,"tool_timeout_sec":30},
        "neural_topology":{"command":"sh","args":[str(target / "plugins/neural-topology/server/start.sh")],
            "cwd":str(target / "plugins/neural-topology"),"env":{"NEURAL_TOPOLOGY_LAB":str(LAB)},
            "startup_timeout_sec":45,"tool_timeout_sec":900}
    }

def config_update(path, requested):
    original = path.read_bytes() if path.is_file() else b""
    existing = tomllib.loads(original.decode()).get("mcp_servers", {})
    lines = []
    for name, values in requested.items():
        if name in existing:
            if existing[name] != values:
                raise ValueError(f"The target already configures {name} differently in {path}. Choose a fresh project or reconcile that entry.")
            continue
        lines.append(f"\n[mcp_servers.{name}]")
        for key, value in values.items():
            if key != "env":
                lines.append(key + " = " + json.dumps(value, ensure_ascii=False))
        if values.get("env"):
            lines.append(f"[mcp_servers.{name}.env]")
            lines.extend(key + " = " + json.dumps(val, ensure_ascii=False) for key,val in values["env"].items())
    result = original + (("\n" if original and not original.endswith(b"\n") else "") + "\n".join(lines) + "\n").encode() if lines else original
    tomllib.loads(result.decode())
    return result

def skill_files(source, target):
    updates = {}
    for file in source.rglob("*"):
        if not file.is_file() or "__pycache__" in file.parts or file.name in ("ATLAS_INSTALLATION.txt",".DS_Store"):
            continue
        dest = target / file.relative_to(source)
        content = file.read_bytes()
        if dest.exists() and dest.read_bytes() != content:
            raise ValueError(f"A different skill already occupies {dest}")
        if not dest.exists():
            updates[dest] = content
    return updates

def register(project, mode, target):
    all_servers = servers(target)
    put(LOCAL / "config.toml", config_update(LOCAL / "empty-config", all_servers))
    if mode == "cli":
        return
    project.mkdir(parents=True, exist_ok=True)
    project_config = project / ".codex/config.toml"
    plugins = {}
    if mode == "codex":
        if not shutil.which("codex"):
            raise ValueError("Codex CLI with plugin support is required, or use --mode project.")
        catalogs = read_command("codex","plugin","marketplace","list","--json")["marketplaces"]
        plugins = {m["name"]:m for m in catalogs}
        if MARKET in plugins and Path(plugins[MARKET]["root"]).resolve() != target.resolve():
            raise ValueError(f"{MARKET} already comes from a different installation. Use --mode project in a separate project.")
    selected = {k:v for k,v in all_servers.items() if mode=="project" or k!="neural_topology"}
    project_config.parent.mkdir(exist_ok=True)
    # Preserve unrelated config text and do not race another installation into the same project.
    with (project_config.parent / ".neural-atlas-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        settings = config_update(project_config, selected)
        skills = project / ".agents/skills"
        source = ROOT / ".agents/skills/neural-atlas"
        operations = skill_files(source, skills / source.name)
        locator = skills / source.name / "ATLAS_INSTALLATION.txt"
        pointer = (str(ROOT) + "\n").encode()
        if locator.exists() and locator.read_bytes() != pointer:
            raise ValueError(f"The project skill already uses a different installation: {locator}")
        operations[locator] = pointer
        if mode == "project":
            extra = target / "plugins/neural-topology/skills/neural-topology-analysis"
            operations.update(skill_files(extra, skills / extra.name))
        else:
            if MARKET not in plugins:
                run("codex","plugin","marketplace","add",target)
            installed = read_command("codex","plugin","list","--marketplace",MARKET,"--json")["installed"]
            if not any(row.get("pluginId")==PLUGIN and row.get("enabled") for row in installed):
                run("codex","plugin","add",PLUGIN)
        for dest, content in operations.items():
            put(dest, content)
        put(project_config, settings)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, default=ROOT, help="target project; defaults to this repository")
    ap.add_argument("--mode", choices=("codex","project","cli"), default="cli",
                    help="native Codex plugin plus project services, project-only discovery, or command line")
    args=ap.parse_args()
    verify_files(ROOT)
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dependencies()
        target=marketplace()
        run(PY,"-B",ROOT / "examples.py")
        register(args.project.expanduser().resolve(), args.mode, target)
    print("Open lab/atlas/index.html to browse the examples.")
    if args.mode != "cli":
        print(f"Codex integration installed in {args.mode} mode.")

if __name__=="__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as e:
        raise SystemExit(str(e))

