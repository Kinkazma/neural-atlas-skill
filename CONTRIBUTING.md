# Development

Start with the command-line installation in the README. Keep each experiment in its own output directory and use a small fixture whose result can be checked independently. Changes to a computation should preserve the stated inputs, units and conventions or describe the new ones. [Experiment protocol](docs/experiments.md) · [Numerical conventions](lab/docs/MATHEMATICAL_SPEC.md).

Run the checks from the repository root once the lab is installed.

```sh
./lab/atlas-lab status --require-ready
(
  cd lab
  .venv/bin/python -B -m unittest rtd.test_rtd rtd.test_metal_persistence
)
```

The persistence tests compare against a small independent oracle. Metal-specific cases require a compatible backend. The MCP qualification exercises the registered topology operations from a temporary workspace outside the checkout. Run it after installation to check the stdio integration.

```sh
lab/installation/mcp/.venv/bin/python -B -m lab.verification.qualify_topology_plugin
```

Keep the source manifest in sync with Git-tracked files. After staging adds and removals, run `python3 -B verify.py --refresh-manifest` and include the updated `MANIFEST.sha256`. Keep local environments, project configuration and generated runs outside the source inventory.
