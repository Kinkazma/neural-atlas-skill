# Instruments and references

The Neural Atlas catalogue has 29 entries. The topology engine and the evidence reader are part of the lab. The installer also provides 14 libraries and three services, with another ten entries covering methods, guides and reference implementations. In a Codex project, the topology engine and the three services have MCP interfaces. The reader opens in a browser. [MCP operations](installation.md#mcp-operations).

PyTorch handles model execution and CPU/MPS operations. NumPy, SciPy and scikit-learn support the numerical routines and the handwritten digits example. [Registered tools and primary sources](../.agents/skills/neural-atlas/references/tools-registry.json) · [Python dependencies](../lab/installation/core.in).

## Included implementations

| Component | Use | Source |
| --- | --- | --- |
| Neural Atlas topology engine | H₀/H₁ persistent homology, RTD for paired representations, and RTD-AE training, evaluation and encoding | [Persistence](../lab/ph.py) · [RTD](../lab/rtd) · [RTD-AE](../lab/rtdae) |
| Neural Atlas evidence reader | Inspect activations, interventions, maps and graphs alongside the observations and their evidence | [Generic atlas](../lab/atlas) · [Paired study reader](../lab/readers/paired) |

## Installed libraries and services

| Component | Use in Neural Atlas | Primary source |
| --- | --- | --- |
| NNsight | Trace execution and intervene in a selected activation | [NDIF team](https://github.com/ndif-team/nnsight) |
| TorchLens | Inventory PyTorch operations and their intermediate tensors | [John Mark Taylor and Nikolaus Kriegeskorte](https://github.com/johnmarktaylor91/torchlens) |
| Captum | Attribute outputs to features, for example with gradient × activation | [Narine Kokhlikyan and colleagues](https://github.com/meta-pytorch/captum) |
| Ripser.py | Compute CPU persistence diagrams for point clouds and weighted filtrations | [Christopher Tralie, Nathaniel Saul and Rann Bar-On](https://github.com/scikit-tda/ripser.py) |
| giotto-ph | Find critical edges for the CPU topology loss used by RTD-AE | [Julián Burella Pérez and colleagues](https://github.com/giotto-ai/giotto-ph) |
| Persim | Compare persistent-homology diagrams | [scikit-tda](https://github.com/scikit-tda/persim) |
| NetRep | Compare the geometry of representations with matched observations | [Alex H. Williams, Erin Kunz, Simon Kornblith and Scott W. Linderman](https://github.com/ahwillia/netrep) |
| Holonomy Lib | Explore the geometry of local alignments in an isolated Python environment | [James Vaught and Synoros](https://github.com/Synoros-io/holonomy_lib) |
| Torch-Pruning | Find groups of dependent parameters and apply structured pruning with DepGraph | [Gongfan Fang and colleagues](https://github.com/VainF/Torch-Pruning) |
| TensorLy | Examine tensor decompositions and their reconstruction error | [Jean Kossaifi and colleagues](https://github.com/tensorly/tensorly) |
| TensorLy-Torch | Represent and test factorized tensors in PyTorch | [TensorLy team](https://github.com/tensorly/torch) |
| ChannelExplorer | Compute four channel metrics in an isolated environment | [Rahat Zaman](https://github.com/rahatzamancse/ChannelExplorer) |
| Graphology | Store activation-similarity graphs for the browser reader | [Guillaume Plique](https://github.com/graphology/graphology) |
| Sigma.js | Display and navigate activation-similarity graphs | [A. Jacomy, G. Plique and B. Simard](https://github.com/jacomyal/sigma.js) |
| Pulsar | Explore point clouds and construct Ball Mapper graphs | [Krv Labs](https://github.com/Krv-Labs/pulsar) |
| Jupyter Server MCP | Expose `summarize_sample`, a local function that summarizes numeric samples | [Jupyter AI Contrib](https://github.com/jupyter-ai-contrib/jupyter-server-mcp) |
| Context7 | Retrieve library documentation on demand | [Upstash](https://github.com/upstash/context7) |

## Methods and guides

| Component | Use in Neural Atlas | Primary source |
| --- | --- | --- |
| Neural Persistence | Weight connectivity measured in the local weight-topology adapter | [Bastian Rieck and colleagues](https://github.com/BorgwardtLab/Neural-Persistence) |
| Deep Graph Persistence | Bottleneck paths measured in the local weight-topology adapter | [Lukas Girrbach and colleagues](https://github.com/ExplainableML/Deep-Graph-Persistence) |
| RTD reference implementation | Reference for the directional graph construction and the legacy convention | [Ilya Trofimov and colleagues](https://github.com/IlyaTrofimov/RTD) |
| RTD-AE reference implementation | Reference for the comparison graph and the gradient policies | [Ilya Trofimov and colleagues](https://github.com/danchern97/RTD_AE) |
| Ripser++ | Reference for apparent pairs in persistence reduction | [Simon Zhang, Mengbai Xiao and Hao Wang](https://github.com/simonzhang00/ripser-plusplus) |
| MLX | Optional framework for separate model-port experiments | [Apple Machine Learning Research](https://github.com/ml-explore/mlx) |
| NNsight skill | Guide for writing interventions and handling traces | [NDIF team](https://github.com/ndif-team/skills) |
| PyTorch Metal kernel skill | Guide for writing and measuring custom Metal kernels | [PyTorch contributors](https://github.com/pytorch/pytorch/tree/02966beb7f87bee7dac795c5f02c1d8bc98972dd/.agents/skills/metal-kernel) |
| Awesome TDA | Reading list for topological data analysis | [Fatemeh Tarashi and contributors](https://github.com/FatemehTarashi/awesome-tda) |
| Awesome Topology-Driven Deep Image Analysis | Reading list for topology in image analysis | [Xiaoling Hu and contributors](https://github.com/HuXiaoling/awesome-topology-driven-deep-image-analysis) |

Centered kernel alignment (CKA), nearest-neighbour comparisons and singular value decomposition (SVD) are techniques used within the protocol. A change in CKA, RTD or neighbour order describes the representations at the sampled positions. An intervention measures what the change does to the model's task output. [Paired geometry adapter](../lab/adapters/representations/compare_representations.py) · [Weight-topology adapter](../lab/analysis/weight_topology.py) · [Experimental protocol](experiments.md).
