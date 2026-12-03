"""Synthetic residual-network experiment with paired observations and local evidence."""

import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from torch import nn

from atlas import render_export, sha256_file, write_json
from representation import linear_cka, persistence

MODEL_ID = "toy-residual-v1"
SEED = 42
POPULATION = "toy-development"
FEATURE_LAYERS = ("stem", "branch", "add")
THRESHOLD = 0.70
SOURCE_PATH = Path(__file__).resolve()


class Add(nn.Module):
    def forward(self, skip, branch):
        return skip + branch


class ToyResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 1, bias=False)
        self.branch = nn.Conv2d(4, 4, 1, bias=False)
        self.add = Add()
        self.readout = nn.Conv2d(4, 1, 1, bias=False)
        with torch.no_grad():
            self.stem.weight.copy_(torch.tensor([
                [0.01, 0.0, 0.0], [0.35, 0.03, 0.0], [0.0, 0.0, 2.0], [0.0, 0.4, 0.0],
            ]).reshape_as(self.stem.weight))
            self.branch.weight.copy_(torch.diag(torch.tensor([0.5, 0.2, 0.8, 0.3]))
                                     .reshape_as(self.branch.weight))
            self.readout.weight.copy_(torch.tensor([30.0, 0.1, 0.0, 0.5])
                                      .reshape_as(self.readout.weight))

    def forward(self, values):
        stem = self.stem(values)
        combined = self.add(stem, self.branch(stem))
        return self.readout(combined).mean(dim=(1, 2, 3))


def checkpoint_id(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().numpy().astype("<f4", copy=False)
        header = json.dumps([name, list(array.shape), "<f4"], separators=(",", ":"))
        digest.update(header.encode() + b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def capture(model, inputs):
    values = {name: [] for name in FEATURE_LAYERS}
    handles = []
    try:
        for name in values:
            def record(_module, _inputs, output, layer=name):
                values[layer].append(output.detach().cpu().clone())

            handles.append(model.get_submodule(name).register_forward_hook(record))
        with torch.no_grad():
            predictions = model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    if any(len(calls) != 1 for calls in values.values()):
        raise RuntimeError("Le réseau synthétique doit appeler chaque module instrumenté une fois.")
    return predictions, {name: calls[0] for name, calls in values.items()}


def intervene(model, inputs, index, replace):
    def zero_channel(_module, _inputs, output):
        if not replace:
            return output
        replacement = output.clone()
        replacement[:, index] = 0
        return replacement

    handle = model.add.register_forward_hook(zero_channel)
    try:
        with torch.no_grad():
            return model(inputs)
    finally:
        handle.remove()


def artifact(root, path, key):
    return {
        "id": key, "path": str(path.relative_to(root.resolve())), "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size, "provenance": "synthetic", "kind": "json", "phase": "integration",
    }


def run_toy(run_dir, root, schema):
    torch.set_num_threads(1)
    model = ToyResidual().eval()
    checkpoint = checkpoint_id(model)
    run_id = run_dir.name
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    inputs = torch.randint(-16, 17, (24, 3, 4, 4), generator=generator).to(torch.float32) / 16
    sample_ids = [f"toy-{i:02d}" for i in range(len(inputs))]
    with torch.no_grad():
        baseline = model(inputs)
    instrumented, captures = capture(model, inputs)
    sham = intervene(model, inputs, 0, replace=False)
    ablations = [intervene(model, inputs, i, replace=True) for i in range(4)]
    with torch.no_grad():
        restored = model(inputs)
    checks = {
        "instrumentation_preserves_baseline": torch.equal(baseline, instrumented),
        "identity_intervention_preserves_baseline": torch.equal(baseline, sham),
        "restored_output_exact": torch.equal(baseline, restored),
        "weights_unchanged": checkpoint_id(model) == checkpoint,
        "zero_readout_channel_preserves_baseline": torch.equal(baseline, ablations[2]),
        "readout_effect_matches_analytical": all(torch.allclose(
            baseline - result, captures["add"][:, i].mean(dim=(1, 2)) * model.readout.weight[0, i, 0, 0],
            atol=1e-7, rtol=1e-5,
        ) for i, result in enumerate(ablations)),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Échec d'un contrôle du run synthétique : {checks}")

    def node_id(layer, number=None):
        channel = f":axis1:unit{number}" if number is not None else ""
        return f"{MODEL_ID}:{checkpoint}:{layer}:call0:output{channel}"

    def node(layer, index=None):
        return {
            "id": node_id(layer, index), "model_id": MODEL_ID, "checkpoint_sha256": checkpoint,
            "module_path": layer, "call_index": 0, "kind": "channel" if index is not None else "module",
            "tensor_name": "output", "axis": 1 if index is not None else None, "unit_index": index,
            "group_id": "features" if index is not None else None,
        }

    module_names = ("input", *FEATURE_LAYERS, "readout", "score")
    nodes = [node(name) for name in module_names]
    nodes.extend(node(layer, i) for layer in FEATURE_LAYERS for i in range(4))
    metrics = []

    def metric(category, layer, index, name, definition, value, unit, normalization, evidence, **fields):
        identifier = node_id(layer, index)
        metrics.append({
            "metric_id": f"{identifier}:{category}", "object_id": identifier,
            "run_id": run_id, "category": category, "name": name, "definition": definition,
            "population_id": POPULATION, "value": value, "unit": unit, "direction": None,
            "normalization": normalization, "uncertainty": {
                "interval": None, "reason": "Mesure descriptive de la population synthétique fixée.",
            }, "provenance": "synthetic", "evidence_ids": evidence, **fields,
        })

    def edge(source, target, weight=None):
        return {"source": source, "target": target, "weight": weight}

    architecture = [edge(node_id(source), node_id(target)) for source, target in (
        ("input", "stem"), ("stem", "branch"), ("stem", "add"),
        ("branch", "add"), ("add", "readout"), ("readout", "score"),
    )]
    means = {}
    similarity = []
    cards = []
    for layer, tensor in captures.items():
        data = tensor.numpy().astype(np.float64)
        means[layer] = data.mean(axis=(2, 3))
        cor = np.corrcoef(means[layer], rowvar=False)
        for i in range(4):
            weights = []
            for j in range(4):
                if i == j or not math.isfinite(cor[i, j]) or abs(cor[i, j]) < THRESHOLD:
                    continue
                weights.append(abs(cor[i, j]))
                if j > i:
                    similarity.append(edge(node_id(layer, i), node_id(layer, j), float(cor[i, j])))
            metric("activity", layer, i, "RMS brute", "Racine de la moyenne des carrés sur tous les exemples et positions du canal.",
                   float(np.sqrt(np.mean(np.square(data[:, i])))), "activation", None, ["capture"])
            metric("centrality", layer, i, "Degré pondéré", "Somme des modules des corrélations retenues, divisée par le nombre d’autres canaux.",
                   float(sum(weights) / 3), "sans unité", "|Pearson| ≥ 0,70", ["similarity", "capture"])
            cards.append({
                "object_id": node_id(layer, i), "population_id": POPULATION,
                "sample_id": sample_ids[0], "unit": "activation",
                "values": data[0, i].tolist(), "evidence_ids": ["capture"],
            })

    sensitivity = []
    interventions = []
    intervention_results = []
    # Gradients are evaluated on an independent execution, without capture hooks.
    with torch.enable_grad():
        stem = model.stem(inputs)
        activation = model.add(stem, model.branch(stem))
        predictions = model.readout(activation).mean(dim=(1, 2, 3))
        gradient = torch.autograd.grad(predictions.sum(), activation)[0]
    for i, after in enumerate(ablations):
        response = float(gradient[:, i].sum(dim=(1, 2)).mean())
        effect = float((after.double() - baseline.double()).abs().mean())
        sensitivity.append(edge(node_id("add", i), node_id("score"), response))
        interventions.append(edge(node_id("add", i), node_id("score"), effect))
        metric("sensitivity", "add", i, "Dérivée locale", "Variation du score pour un décalage uniforme d’une unité de toutes les positions du canal.",
               response, "score / activation", None, ["sensitivity"])
        metric("intervention", "add", i, "Écart absolu moyen", "Moyenne appariée de |score après mise à zéro − score de référence|.",
               effect, "score", None, ["interventions", "experiment"],
               comparison={"before": float(baseline.double().mean()), "after": float(after.double().mean()),
                           "before_label": "Score moyen de référence", "after_label": "Score moyen après mise à zéro"})
        intervention_results.append({"object_id": node_id("add", i), "after_scores": after.tolist(),
                                     "mean_absolute_score_change": effect})
    cka = linear_cka(sample_ids, means["stem"], sample_ids, means["add"])
    metric("geometry", "add", None, "CKA linéaire", "Alignement centré des représentations appariées de stem et add après moyenne spatiale.",
           cka, "sans unité", None, ["geometry", "capture"])

    def graph(kind, edges, description, weight, directed, granularity, evidence, signed=False, threshold=None):
        return {
            "graph_id": f"{run_id}:{kind}", "kind": kind, "directed": directed, "signed": signed,
            "node_granularity": granularity, "construction": {"description": description},
            "population_id": POPULATION, "threshold_policy": threshold, "weight_meaning": weight,
            "edge_artifact": evidence, "node_artifact": None, "evidence_ids": [evidence],
            "node_ids": list(dict.fromkeys(
                [item["id"] for item in nodes if item["kind"] == "channel"] if kind == "similarity"
                else [key for edge in edges for key in (edge["source"], edge["target"])]
            )),
        }

    graphs = [
        graph("architecture", architecture, "Dépendances entre les étapes explicites de la passe avant.",
              "Dépendance structurelle", True, "module", "architecture"),
        graph("similarity", similarity, "Corrélation de Pearson des moyennes spatiales entre canaux d’un même module.",
              "Corrélation de Pearson signée", False, "channel", "similarity", True,
              {"absolute_minimum": THRESHOLD}),
        graph("sensitivity", sensitivity, "Gradient du score pour une perturbation uniforme au point d’addition.",
              "Dérivée signée du score", True, "channel-to-output", "sensitivity", True),
        graph("intervention", interventions, "Ablation indépendante au point d’addition, une activation de canal remplacée par zéro.",
              "Écart absolu moyen du score apparié", True, "channel-to-output", "interventions"),
    ]
    evidence_data = {
        "experiment": {"model_id": MODEL_ID, "checkpoint_sha256": checkpoint,
                       "checkpoint_encoding": "sorted state dict name/shape/little-endian float32 + C-order raw bytes",
                       "source_sha256": sha256_file(SOURCE_PATH),
                       "provenance": "synthetic", "seed": SEED, "samples": sample_ids, "dtype": "float32",
                       "backend": "cpu", "platform": platform.platform(), "mode": "eval",
                       "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                       "checks": checks, "baseline_scores": baseline.tolist(),
                       "input_policy": "24 exemples CPU, 3×4×4, entiers uniformes de -16 à 16 divisés par 16",
                       "capture_policy": "sortie de chaque appel instrumenté, un exemple exporté en cartes signées",
                       "command": f"{sys.executable} atlas/atlas.py toy --run-dir {run_dir.relative_to(root.resolve())}"},
        "capture": {"provenance": "synthetic", "sample_ids": sample_ids, "symbols": list(FEATURE_LAYERS),
                    "spatial_means": {key: value.tolist() for key, value in means.items()},
                    "first_sample_maps": cards},
        "architecture": {"provenance": "synthetic", "edges": architecture},
        "similarity": {"provenance": "synthetic", "edges": similarity, "absolute_minimum": THRESHOLD},
        "sensitivity": {"provenance": "synthetic", "edges": sensitivity},
        "interventions": {"provenance": "synthetic", "edges": interventions, "results": intervention_results,
                          "sample_ids": sample_ids, "baseline_scores": baseline.tolist(),
                          "replacement": 0, "scope": "les 16 positions de chaque canal testé, au module add"},
        "geometry": {"provenance": "synthetic", "sample_ids": sample_ids, "source": "stem", "target": "add",
                     "linear_cka": cka, "reference": "https://proceedings.mlr.press/v97/kornblith19a.html"},
        "persistence": persistence(sample_ids, {"stem": means["stem"], "add": means["add"]}, "synthetic"),
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    artifacts = []
    for key, value in evidence_data.items():
        path = run_dir / f"{key}.json"
        write_json(path, value)
        artifacts.append(artifact(root, path, key))
    topology = evidence_data["persistence"]
    export = run_dir / "ATLAS_EXPORT.json"
    write_json(export, {
        "schema_version": "1.0", "provenance": "synthetic", "run_ids": [run_id],
        "nodes": nodes, "graphs": graphs, "metrics": metrics, "artifacts": artifacts, "cards": cards,
        "populations": [{"id": POPULATION, "label": "24 observations synthétiques", "dataset": "Générateur jouet",
                         "stratum": "Développement", "sample_ids": sample_ids}],
        "summary": "Réseau résiduel jouet à quatre canaux. Les poids sont fixés pour comparer activité, association et effet mesuré.",
        "capture_limit": "Une carte spatiale par canal. Les mesures utilisent 24 exemples. Chaque ablation est indépendante.",
        "topology": topology | {"evidence_ids": ["persistence"]},
    })
    render_export(export, run_dir / "index.html", root, schema)
