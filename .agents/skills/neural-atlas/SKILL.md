---
name: neural-atlas
description: Inspect neural network weights, activations and representations. Use for PyTorch instrumentation, paired activation patching, channel ablation, persistent homology, RTD, RTD-AE and validation of structured pruning or low-rank factorization.
---

# Neural Atlas

Use the smallest experiment that can answer the current question. Fix the model, checkpoint, inputs, output of interest and compute budget before instrumenting a network.

## Locate the lab

From a source checkout, use the directory containing `install.py`. In an installed project, the `ATLAS_INSTALLATION.txt` file next to this skill identifies that checkout. Its `README.md` describes setup, and `lab/atlas-lab --help` lists the commands. Run `./lab/atlas-lab status --require-ready` before relying on an installed tool.

Read the target project's instructions and the evidence for its current experiment. Check the digest and identifiers for the baseline, inputs and any artifacts to be reused. For the residual and DigitNet examples, start with the local atlas in `lab/atlas/index.html`.

## Run an experiment

1. **Establish the baseline.** Fix input decoding, preprocessing, precision, backend and task output. Reproduce the baseline on a small set and check instrumented inference against it.
2. **Map the network.** Record modules, call instances, tensor layouts, receptive locations and channel IDs. Use matching observation IDs and coordinates for paired comparisons.
3. **Measure representations.** Record activity, weight geometry, attribution or topology as relevant to the hypothesis. Include a simpler measure where it can distinguish the proposed effect. Tie each measurement to the layers, populations and settings that produced it.
4. **Form a hypothesis.** Specify the channel or group, its proposed function and the expected effect on the output. Record observations that would contradict the prediction.
5. **Intervene.** Use individual and group ablations, activation substitution, or reconstruction. Include a control such as a self-copy, an equal-area region outside a target, or the unmodified baseline. Measure the effect on the task output.
6. **Select a transformation.** Test pruning, factorization, approximation or distillation on a separate candidate checkpoint. Select it against the stated quality thresholds and a measured computation budget.
7. **Verify the candidate.** Use the reserved evaluation inputs in the deployment runtime. Measure overlap or agreement with the baseline and compare against annotations where available. Record latencies and memory under explicit execution conditions. A development check may prompt a revised hypothesis and another intervention. Keep the final evaluation out of candidate selection.
8. **Record and hand over.** Link commands, parameters, observations, rejected candidates and conclusions to their configurations and file digests. Record limits and the next reproducible command.

## Interpret measurements at the right level

- Keep weight, activation, channel, attention head and structured pruning group IDs distinct.
- For a graph, state what its edges measure, including sign, threshold, direction, population and aggregation. A centrality score describes that graph.
- A normalized representation can preserve its geometry while the magnitude of the task signal changes. Check the effect of an intervention on the output before cutting a component.
- Interpret a patch only for the network, inputs and intervention tested. Check the response on the modified region and on controls when possible.
- Keep fidelity to the reference, performance against annotations and execution cost in view when selecting a candidate.

## Run tools and retain evidence

Use evaluation mode for comparisons. Keep gradients enabled for Captum, Taylor criteria and dependency graph construction. Restore the model after an intervention, remove hooks for timing and check the returned backend. Match IDs before RTD and record the scale convention. RTD's distance computation and topological reduction can use different backends. Only name a GPU reduction if the result records it.

Measure a small case before allocating resources to a larger sample. Record the input coverage, failed runs, evidence provenance and artifact digests. Select tools from their verified capabilities. Treat a library import as an installation check. Keep inputs local unless the user has asked to send specific material to a service. Context7 serves documentation retrieval. Check which Jupyter and Pulsar operations the project exposes before using them.

The scripts are under `scripts/`. `preflight.py` checks installed tools. `smoke_core.py` exercises small numerical cases. `validate_handoff.py` checks the state and evidence files, and `artifact_manifest.py` records file digests. Use `assets/templates/` for experiment records and `assets/` for their schemas. Check the help for arguments and expected paths.

| Task | Reference |
| --- | --- |
| Experiment state and resumption | [Workflow](references/workflow.md) |
| Tool selection | [Tools](references/tools.md) · [Local registry](references/tools-registry.json) |
| Activations, attribution and interventions | [Measurements](references/measurements.md) · [Experiment designs](references/experiments.md) |
| Comparisons, grouping and statistical evaluation | [Methodology](references/methodology.md) |
| RTD implementations and gradient policies | [RTD and Metal](references/rtd-metal.md) |
| Atlas exports and evidence | [Atlas contract](references/atlas-contract.md) |
| Paired image studies | [TruFor adapter](references/trufor.md) |
| Installation and runtime | [Lab integration](references/integration.md) |
