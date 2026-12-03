---
name: neural-topology-analysis
description: Use for persistent homology of point clouds or weighted graphs, topology comparisons of paired datasets, model layers or embeddings with RTD, or learning topology-preserving embeddings with RTD-AE. Works locally on CPU and Apple Metal and applies to any project with suitable numeric data.
---

# Neural Topology

Choose the operation that matches the scientific question.

| Question | MCP tool |
|---|---|
| When do connected components merge or loops appear and disappear in this cloud or weighted graph? | `persistent_homology` |
| How does topology change between two representations of the same observations after compression, projection, training or preprocessing? | `representation_topology_divergence` |
| Can a lower-dimensional representation preserve structure while reconstructing the input? | `fit_rtd_autoencoder`, then `evaluate_rtd_autoencoder` and `encode_rtd_autoencoder` |
| How do I continue the same optimizer run? | `resume_rtd_autoencoder` |
| Can this machine use the Metal reducer? | `neural_topology_capabilities` |

For persistent homology, declare the input distances and filtration threshold.
H0 represents components and H1 represents loops. An interval with an open
death survived the observed filtration. The tools use ordinary flag
persistence over F₂ in these two degrees.

For RTD, validate ordered, unique observation IDs on both sides. Declare the
normalization, sampling policy and seed. Inspect both directional scores and
which backend performed the distances and reduction. RTD measures differences
in topology on the given observations.

For RTD-AE, identify the training and held-out sets before fitting. Track
reconstruction and topology separately. A reconstruction-only control can help
interpret a change in the topology term when drawing a scientific conclusion.
Keep the checkpoint and data fingerprint for evaluation or resume. Specify
new output paths for durable reports, checkpoints or embeddings.

Use absolute local paths supplied or established in the current task. Keep
large, private arrays in files and return a compact summary whenever possible.
CPU is the default. Explicit Metal requests use GPU reduction within the
supported bounds. For a numerical check, compare reducers on the same
float32 filtration rather than changing the distance calculation at the same time.
