#!/usr/bin/env python3
"""Start an isolated Jupyter Server and bridge its MCP extension to stdio."""

import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent


def serve(runtime: Path) -> None:
    from jupyter_server.serverapp import ServerApp
    from traitlets.config import Config

    class AtlasServer(ServerApp):
        def load_config_file(self, suppress_errors: bool = True) -> None:
            return None

        def migrate_config(self) -> None:
            return None

    config = Config()
    config.ServerApp.ip = "127.0.0.1"
    config.ServerApp.port = 0
    config.ServerApp.open_browser = False
    config.ServerApp.terminals_enabled = False
    config.ServerApp.root_dir = str(runtime)
    config.ServerApp.jpserver_extensions = {"jupyter_server_mcp": True}
    config.MCPExtensionApp.mcp_name = "Neural Atlas Jupyter MCP"
    config.MCPExtensionApp.mcp_port = 0
    config.MCPExtensionApp.mcp_tools = ["jupyter_tools:summarize_sample"]
    config.MCPExtensionApp.use_tool_discovery = False
    config.MCPExtensionApp.use_middleware_discovery = False
    config.MCPServer.host = "127.0.0.1"
    server = AtlasServer(config=config)
    server.initialize(argv=[], find_extensions=False)
    server.start()


def endpoint_for(child: subprocess.Popen, runtime: Path) -> str:
    info_path = runtime / f"jpserver-mcp-{child.pid}.json"
    deadline = time.monotonic() + 30
    while not info_path.is_file():
        if child.poll() is not None:
            raise RuntimeError(f"Jupyter Server stopped during startup ({child.returncode})")
        if time.monotonic() >= deadline:
            raise TimeoutError("Jupyter MCP did not publish its endpoint within 30 seconds")
        time.sleep(0.05)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    endpoint = urlsplit(info["url"])
    if (info["pid"] != child.pid or endpoint.scheme != "http"
            or endpoint.hostname != "127.0.0.1" or not endpoint.port or endpoint.path != "/mcp"):
        raise RuntimeError("Jupyter MCP endpoint does not match the dedicated loopback server")
    return endpoint.geturl()


def on_termination(_signal, _frame):
    raise SystemExit(0)


def main() -> None:
    from jupyter_server_mcp.proxy import run_proxy

    signal.signal(signal.SIGTERM, on_termination)
    with tempfile.TemporaryDirectory(prefix=".jupyter-runtime-", dir=HERE) as tmp:
        runtime = Path(tmp)
        env = os.environ.copy()
        env["JUPYTER_RUNTIME_DIR"] = tmp
        env["JUPYTER_CONFIG_DIR"] = tmp
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--serve", tmp],
            cwd=HERE, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            asyncio.run(run_proxy(endpoint_for(child, runtime)))
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(Path(sys.argv[2]))
    else:
        main()
