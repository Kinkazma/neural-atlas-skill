# Neural Atlas — A skill for neural network analysis and optimization

[![Download Neural Atlas](https://img.shields.io/badge/Download%20Neural%20Atlas-0969da?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Kinkazma/neural-atlas-skill/releases/download/v0.1.0/neural-atlas-skill-v0.1.0.zip)

[Tools](docs/tools.md) · [Experiments and evidence](docs/experiments.md) · [Changelog](CHANGELOG.md)

Neural Atlas gives AI agents a research protocol and a local lab for working on neural networks. An agent can record activations at specific layers, measure how representations differ, and test what happens to the output when it removes a channel or substitutes an activation. The lab includes Python tools, a Codex integration and an HTML reader for the results.

A layer can preserve most of its nearest neighbours while its response to a small image edit weakens. In the TruFor study, the agent used paired activations to decide what to test, then measured the effect of the intervention on the localization map. The same protocol can be used to examine a different PyTorch model or assess a candidate for structured pruning or low-rank factorization. [TruFor case study](docs/experiments.md#trufor).

## What the lab does

- **Record and intervene.** Inspect activations, run channel ablations, or substitute activations between matched inputs. Use the same input coordinates and keep a control for each intervention.
- **Compare representations.** Compute persistent homology, compare matched observations with Representation Topology Divergence (RTD), or fit an RTD-regularized autoencoder (RTD-AE). Record the sampling, normalization and computation backends with the results.
- **Evaluate structural changes.** Test changes to a copy of the network. Compare the candidate with the baseline and with annotations where available. Measure latency and memory in the deployment runtime.
- **Read the evidence.** Browse activation maps, intervention results and graphs in the local HTML atlas. The experiment templates record decisions, failed trials and the file digests needed to resume a study.

The protocol runs through eight stages. The dashed arrow returns from verification to the hypothesis when a development check calls for another intervention. [Protocol for agents](.agents/skills/neural-atlas/SKILL.md) · [Full tool catalogue](docs/tools.md).

<div align="center">

![The eight stages of the Neural Atlas protocol, the instruments used to measure representations and the evidence recorded for each experiment](docs/figures/neural-atlas-en.svg)

</div>

## Install and try the examples

Use a POSIX shell, Python 3.11 or later, uv, Git and Node.js 22 or later with npm. The installer uses Python 3.11 for the lab and 3.12 for two isolated tool environments. Installation retrieves the dependencies and builds the examples in the checkout. [uv installation](https://docs.astral.sh/uv/).

```sh
python3 -B verify.py
python3 -B install.py
./lab/atlas-lab status --require-ready
```

Open the atlas from the installed checkout. The residual network has four channels and known intervention effects. The DigitNet example trains a classifier on handwritten digits and exports activations and ablations for held-out images. Both readers open locally. [Atlas entry point](lab/atlas/index.html).

The following commands compute the barcode of a unit square and compare two layers of DigitNet.

```sh
./lab/atlas-lab ph --input evidence/gpu-rtd-ae/square-points.json --backend cpu
./lab/atlas-lab rtd --input evidence/fixtures/digits-001/paired-representations.json --backend cpu
```

The square has one H₁ interval, from side length 1 to diagonal length √2. Paths passed to `atlas-lab` are relative to `lab/`. CPU is sufficient for these examples. Metal computation requires PyTorch with MPS and `torch.mps.compile_shader`. [Topology commands](lab/docs/TOPOLOGIE_LOCALE.md) · [Numerical conventions](lab/docs/MATHEMATICAL_SPEC.md).

## Use the skill in Codex

Run this command from the Neural Atlas checkout to add the skill and the MCP tools to a project.

```sh
python3 -B install.py --mode project --project ../model-study
```

Use the relative path of your project in place of `../model-study`. Open a new Codex chat in the configured project and invoke `$neural-atlas`.

> Use $neural-atlas to examine the four-channel residual example. Verify the baseline, predict which ablation will change the output, and check the prediction against the recorded intervention. Link the evidence for the result.

The catalogue lists 29 components and references. The project setup provides MCP access to four of them through Neural Topology, Pulsar, Jupyter and Context7. The evidence reader opens in a browser. The lab installs 14 other libraries, including Captum, NNsight and TorchLens, and documents ten methods, guides and reference implementations. [Full tool catalogue](docs/tools.md) · [MCP operations](docs/installation.md#mcp-operations).

## Bring a model

The DigitNet export shows how to name the modules to observe, pass inputs and labels, record the checkpoint digest and export an atlas for a PyTorch classifier. For localization on paired images, the intervention adapter replaces a region of the receiver's activations with the corresponding donor values. [DigitNet export](lab/fixtures/export_digits_atlas.py) · [Intervention adapter](lab/analysis/paired.py) · [Paired study reader](lab/readers/paired/README.md).

Record the baseline outputs and reserve inputs for evaluation before selecting a transformation. Keep the model-specific adapter, observations and evidence together. [Run an experiment](docs/experiments.md).

## References

The paired reader was exercised on TruFor, the image-manipulation localization network by Fabrizio Guillaro and colleagues, in the study of its WebGPU variants in SHERLOQ Web. Activation measurements and interventions with Neural Atlas informed the V3 optimization. On 300 images under WebGPU, V3 achieved a **9.69× speedup** over full TruFor based on cumulative file-to-result times. On identical RGB inputs, its binary masks achieved **99.9990% IoU** with full TruFor at 0.50. V3 preserved **all 6,246 image-level decisions** of original TruFor at the same threshold. Over the 3,778 images with both classes in their annotated masks, both models achieved a mean spatial AUROC of **93.586%** to three decimal places. [TruFor paper and code](https://github.com/grip-unina/TruFor) · [SHERLOQ Web](https://github.com/Kinkazma/sherloq-web) · [Guido Bartoli’s SHERLOQ](https://github.com/GuidoBartoli/sherloq).

The topology engine follows the work of Serguei Barannikov and colleagues on RTD and Ilya Trofimov and colleagues on RTD-AE. The DigitNet example uses the handwritten digit dataset by Ethem Alpaydin and Cenk Kaynak, distributed through scikit-learn. [RTD paper](https://proceedings.mlr.press/v162/barannikov22a.html) · [RTD-AE paper](https://arxiv.org/abs/2302.00136) · [Digits dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · [Third-party notices](NOTICE.md).
