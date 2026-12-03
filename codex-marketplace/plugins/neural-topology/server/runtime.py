"""Run the existing local numerical engine in a bounded child process."""

import asyncio
import json
import os
from pathlib import Path

from fastmcp.exceptions import ToolError

REQUEST_BYTES = 8 * 1024**2
RESPONSE_BYTES = 512 * 1024
OPERATIONS = frozenset({
    "neural_topology_capabilities",
    "persistent_homology",
    "representation_topology_divergence",
    "fit_rtd_autoencoder",
    "evaluate_rtd_autoencoder",
    "resume_rtd_autoencoder",
    "encode_rtd_autoencoder",
})


class NumericalRunner:
    def __init__(self, lab: Path):
        self.lab = lab.resolve(strict=True)
        self.python = self.lab / ".venv/bin/python"
        self.worker = Path(__file__).with_name("worker.py").resolve(strict=True)
        if not self.python.is_file():
            raise RuntimeError("The configured Neural Topology numerical environment was not found")
        self.active = asyncio.Semaphore(1)

    async def request(self, operation: str, payload: dict, *, timeout: int = 120) -> dict:
        if operation not in OPERATIONS or not 1 <= timeout <= 840:
            raise ToolError("Invalid Neural Topology operation or deadline")
        try:
            encoded = json.dumps(
                {"operation": operation, "payload": payload}, ensure_ascii=False, allow_nan=False,
                separators=(",", ":"),
            ).encode()
        except (TypeError, ValueError) as error:
            raise ToolError("Use finite numbers and JSON-compatible inputs") from error
        if len(encoded) > REQUEST_BYTES:
            raise ToolError("Use a local file for large numerical inputs")
        env = {
            "PATH": os.defpath,
            "HOME": str(Path.home()),
            "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
            "HF_HUB_OFFLINE": "1",
            "PYTORCH_ENABLE_MPS_FALLBACK": "0",
            "OPENBLAS_NUM_THREADS": "2",
        }
        async with self.active:
            try:
                process = await asyncio.create_subprocess_exec(
                    self.python, "-I", "-B", self.worker, self.lab,
                    cwd=self.lab, env=env,
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as error:
                raise ToolError("Could not start the local Neural Topology engine") from error
            try:
                async with asyncio.timeout(timeout):
                    stdout, stderr = await process.communicate(encoded)
            except TimeoutError as error:
                raise ToolError("The numerical request exceeded its time budget. Try a smaller sample or resume from a checkpoint.") from error
            finally:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await asyncio.shield(process.wait())

        if process.returncode != 0 or len(stdout) > RESPONSE_BYTES:
            detail = stderr.decode(errors="replace").strip().splitlines()[-1:] if process.returncode else []
            if detail:
                raise ToolError(f"The local engine stopped: {detail[0][:400]}")
            raise ToolError("The local engine did not return a bounded result")
        try:
            reply = json.loads(stdout)
            if reply["ok"]:
                return reply["result"]
            raise ToolError(reply["error"])
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ToolError("Invalid response from the local Neural Topology engine") from error
