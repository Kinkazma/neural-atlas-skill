# Installation and project setup

Run the installation commands from the repository root. The installer uses a POSIX shell and needs Python 3.11 or later, uv, Git, and Node.js 22 or later with npm. Git resolves the pinned NetRep revision. The installer sets up Python 3.11 for the lab and Jupyter MCP, and separate Python 3.12 environments for Holonomy Lib and the ChannelExplorer metrics. The dependencies are downloaded on the first install. [Python requirements](../lab/installation/core.in) · [MCP dependencies](../lab/installation/mcp/package.json).

| Mode | Command | Where the tools are available |
| --- | --- | --- |
| Command line | `python3 -B install.py` | In this checkout. Creates the lab environments and builds the examples and HTML reader. |
| Codex project | `python3 -B install.py --mode project --project ../model-study` | Registers both skills and the MCP tools in the chosen project. |
| Codex plugin | `python3 -B install.py --mode codex --project ../model-study` | Registers Neural Topology with the local Codex plugin catalogue and the additional services in the project. This mode requires the Codex CLI with `codex plugin` support. |

Project mode keeps the registration in the chosen project. In project and plugin modes, omitting `--project` configures the Neural Atlas checkout as a Codex project. Open a new Codex chat there after the install. Existing entries that use different settings are reported for review. Keep the checkout at the path where you installed it. If you move it, remove its previous registration from the receiving project before reinstalling.

The CPU backend works without any GPU dependency. The optional Metal path uses PyTorch MPS and `torch.mps.compile_shader`. An installation with Metal available also builds a topology report from the local comparisons. The report states which computational backend ran. [Topology guide](../lab/docs/TOPOLOGIE_LOCALE.md).

## Local commands

```sh
python3 -B verify.py
./lab/atlas-lab status --require-ready
./lab/atlas-lab --help
```

`verify.py` checks the source inventory against its SHA-256 manifest. The runtime status also imports the numerical modules and validates the two example exports. Open `lab/atlas/index.html` from the installed checkout to view the examples. The examples and their reports can be generated again by running `python3 -B examples.py` after installation. [Atlas entry point](../lab/atlas/index.html).

## MCP operations

| Server in project mode | Operations available to the agent | Use |
| --- | ---: | --- |
| Neural Topology | 7 | Persistent homology, paired representation comparison and RTD-AE |
| Pulsar 0.7.0 | 34 | Dataset exploration, topological graphs, temporal analysis and exports |
| Jupyter Server MCP | 1 | Summarize a local numeric sample with `summarize_sample` |
| Context7 | 2 | Resolve a library ID and query its documentation |

| Operation in Neural Topology | Result |
| --- | --- |
| `neural_topology_capabilities` | Available distance, persistence and training backends |
| `persistent_homology` | H₀ and H₁ intervals for a point cloud or a weighted graph |
| `representation_topology_divergence` | Directional barcodes and RTD for matched observation IDs |
| `fit_rtd_autoencoder` | Training receipt and checkpoint |
| `evaluate_rtd_autoencoder` | Reconstruction and topology measurements on the reserved inputs |
| `resume_rtd_autoencoder` | Additional training from a checked checkpoint |
| `encode_rtd_autoencoder` | Coordinates for observations, with IDs in the same order |

The MCP table lists callable operations. The tool catalogue also covers installed Python libraries and references used in experiments. Context7 uses the network when queried for documentation and accepts a `CONTEXT7_API_KEY` from the environment. The numerical commands and generated readers run locally. [Neural Topology implementation](../codex-marketplace/plugins/neural-topology/server) · [Instruments and references](tools.md).
