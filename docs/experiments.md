# Experiments and evidence

## Establish a baseline

Identify the weights, input transformations, output of interest and execution backend. Reproduce the baseline on a small set. For interventions, use the same observations and coordinates in both passes. If a probe changes the output, check that effect before using its measurements.

## Record an experiment

1. Select the modules and call instances to observe. Sample the activations in the same order across the two representations.
2. Record the hypothesis and the predicted effect on the output. For an ablation, start with a single channel or a group with an explicit dependency.
3. Intervene and measure the output. Include a self-copy or an unmodified run. For a spatial intervention, a region of the same size outside the target can serve as a control.
4. Evaluate a candidate on reserved inputs using the original baseline. Keep the task measures, the fidelity to the baseline and the runtime measurements as distinct observations.
5. Save the eligibility criteria, parameters, commands, results and negative findings. Link the observations to the checkpoints, inputs and file digests that produced them.

The skill includes templates for the experiment index, tool status, decision log and handoff. The exported atlas relates each observation to a model, its inputs, a site and a set of evidence files. [Templates](../.agents/skills/neural-atlas/assets/templates) · [Evidence contract](../.agents/skills/neural-atlas/references/atlas-contract.md) · [Handoff validator](../.agents/skills/neural-atlas/scripts/validate_handoff.py).

## Read an example

In the residual example, a low-amplitude channel has a large readout weight. Another channel has a zero readout weight. Ablating each channel reveals its effect on the score. The DigitNet example uses held-out handwritten digits to compare activations and interventions in a trained network. The output directories contain each atlas page and its JSON export. Run these commands from the repository root after installation.

```sh
./lab/atlas-lab atlas validate runs/toy-residual-001/ATLAS_EXPORT.json
./lab/atlas-lab atlas validate runs/digits-heldout-001/ATLAS_EXPORT.json
./lab/atlas-lab digits-rtd --pairs evidence/fixtures/digits-001/paired-representations.json --cpu-only
```

To reproduce the autoencoder training and evaluate checkpoints, see the RTD-AE commands. The documented dataset interface accepts finite feature rows, their IDs, and disjoint training and held-out IDs. [RTD-AE commands](../lab/rtdae/README.md).

## TruFor

TruFor combines RGB and a learned noise residual to localize image manipulation and estimate confidence. A comparison of the two branches can reveal which activations differ around an edit. Substituting selected activations from the authentic photograph into the edited pass tests the effect on the localization score. A geometrically similar representation can still lose a weak, localized response. That is why the study also checked the maps and the runtime of each candidate. [TruFor by Fabrizio Guillaro and colleagues](https://github.com/grip-unina/TruFor).

The paired reader accepts the study's cohort and evidence export. Supply the measurements and any images for an authorized study separately. The general classifier reader takes the atlas export contract. [Paired import format](../lab/readers/paired/README.md) · [Classifier example](../lab/fixtures/export_digits_atlas.py).

## Build the protocol figures

The first draft was developed with GPT-6.2 from the skill. The study figures were redrawn in Python, with the same geometry for both languages. From the repository root, render the English and French SVGs with the figure generator. It uses Pillow for text bounds. Supply the regular and bold font files of Arial, Liberation Sans or DejaVu Sans through `FIGURE_FONT_PATH` if they cannot be located. The optional `--preview` flag also requires `rsvg-convert`.

```sh
python3 -B docs/figures/build_diagrams.py
```

[English diagram](figures/neural-atlas-en.svg) · [French diagram](figures/neural-atlas-fr.svg).
