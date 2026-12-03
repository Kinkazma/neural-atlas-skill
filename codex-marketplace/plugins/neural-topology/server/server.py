"""Local stdio MCP server for reusable topology operations."""

import os
from pathlib import Path

from fastmcp import FastMCP

from runtime import NumericalRunner
import rtdae_tools
import topology_tools


def main():
    runner = NumericalRunner(Path(os.environ["NEURAL_TOPOLOGY_LAB"]))
    server = FastMCP(
        "Neural Topology",
        instructions=(
            "Compute topology with local numerical engines on this machine. "
            "Use unique aligned observation IDs for RTD and independent held-out data for RTD-AE. "
            "Use only local files authorized for the current task and choose new paths for outputs."
        ),
    )

    @server.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    async def neural_topology_capabilities() -> dict:
        """Inspect local CPU/Metal availability and supported persistence degrees before running a topology analysis."""
        return await runner.request("neural_topology_capabilities", {})

    topology_tools.register(server, runner)
    rtdae_tools.register(server, runner)
    server.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
