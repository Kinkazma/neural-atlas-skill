"""Measure a small PyTorch image classifier and export a model-agnostic atlas."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from atlas import DEFAULT_SCHEMA, LAB_ROOT, render_export, sha256_file, write_json
from representation import linear_cka, persistence


def single_call(model, inputs, paths):
    captures = {path: [] for path in paths}
    handles = []
    try:
        for path in paths:
            def capture(_module, _args, output, layer=path):
                if not isinstance(output, torch.Tensor) or output.ndim != 4:
                    raise ValueError(f"La sortie de {layer} doit être un tenseur NCHW.")
                if not torch.isfinite(output).all():
                    raise ValueError(f"Une activation de {layer} est non finie.")
                captures[layer].append(output.detach().clone())

            handles.append(model.get_submodule(path).register_forward_hook(capture))
        logits = model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    if any(len(calls) != 1 for calls in captures.values()):
        raise ValueError("Chaque couche sélectionnée doit être appelée exactement une fois.")
    return logits, {layer: calls[0] for layer, calls in captures.items()}


def zero_unit(model, inputs, path, unit):
    def replace(_module, _args, output):
        modified = output.clone()
        modified[:, unit] = 0
        return modified

    handle = model.get_submodule(path).register_forward_hook(replace)
    try:
        return model(inputs)
    finally:
        handle.remove()


def local_derivatives(model, inputs, labels, module):
    captured = []

    def capture(_module, _args, output):
        activation = output.detach().requires_grad_(True)
        captured.append(activation)
        return activation.clone()

    handle = module.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            logits = model(inputs)
            objective = scores(logits, labels).sum()
            gradient = (torch.autograd.grad(objective, captured[0], allow_unused=True)[0]
                        if objective.requires_grad else None)
    finally:
        handle.remove()
    if gradient is None:
        return None
    return gradient.detach().double().sum(dim=(2, 3)).mean(dim=0).tolist()


def scores(logits, labels):
    return logits.gather(1, labels[:, None]).squeeze(1)


def accuracy(logits, labels):
    return float((logits.argmax(dim=1) == labels).double().mean())


def state_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode() + b"\0")
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def export_observed(run_dir, *, model, inputs, labels, sample_ids, feature_modules, intervention_module,
                    model_id, checkpoint_sha256, dataset, evaluation, architecture_edges=(),
                    root=LAB_ROOT, schema=DEFAULT_SCHEMA):
    """Export descriptive channel measurements for ordered held-out classification observations."""
    root = Path(root).resolve()
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_relative_to(root) or run_dir.exists():
        raise ValueError("Choisir un dossier de run neuf dans le laboratoire.")
    if not isinstance(inputs, torch.Tensor) or inputs.device.type != "cpu" or inputs.ndim != 4:
        raise ValueError("L'entrée doit être un tenseur NCHW CPU.")
    if len(inputs) < 3 or len(inputs) != len(sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Les observations doivent avoir des identifiants uniques et appariés.")
    if not isinstance(labels, torch.Tensor) or labels.dtype != torch.int64 or labels.device.type != "cpu" or labels.shape != (len(inputs),):
        raise ValueError("Les labels doivent être un vecteur int64 CPU apparié.")
    sample_ids = list(sample_ids)
    if not feature_modules or len(feature_modules) != len(set(feature_modules)) or intervention_module not in feature_modules:
        raise ValueError("Indiquer des couches distinctes et une cible d'ablation incluse.")
    if len(checkpoint_sha256) != 64 or any(char not in "0123456789abcdef" for char in checkpoint_sha256):
        raise ValueError("Une empreinte SHA-256 du checkpoint est requise.")
    if any(tensor.device.type != "cpu" for tensor in model.state_dict().values()):
        raise ValueError("L'adaptateur observé travaille avec un modèle CPU.")
    memory_before = state_fingerprint(model)
    before_mode = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            baseline = model(inputs)
            if not isinstance(baseline, torch.Tensor) or baseline.ndim != 2 or baseline.shape[0] != len(inputs):
                raise ValueError("Le modèle doit renvoyer un tenseur [exemples, classes] de logits.")
            if int(labels.min()) < 0 or int(labels.max()) >= baseline.shape[1] or not torch.isfinite(baseline).all():
                raise ValueError("Classes hors domaine ou logits non finis.")
            instrumented, captures = single_call(model, inputs, feature_modules)
            changes = [zero_unit(model, inputs, intervention_module, unit)
                       for unit in range(captures[intervention_module].shape[1])]
            restored = model(inputs)
        derivatives = local_derivatives(model, inputs, labels, model.get_submodule(intervention_module))
    finally:
        for module, training in before_mode.items():
            module.training = training
    if not all(value.shape[0] == len(inputs) for value in captures.values()):
        raise ValueError("Une couche a modifié la dimension des observations.")
    checks = {
        "instrumentation_preserves_baseline": torch.equal(baseline, instrumented),
        "restored_output_exact": torch.equal(baseline, restored),
        "weights_unchanged": state_fingerprint(model) == memory_before,
        "interventions_finite": all(bool(torch.isfinite(change).all()) for change in changes),
        "model_mode_restored": all(module.training == value for module, value in before_mode.items()),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Échec des contrôles du modèle observé : {checks}")

    population_id = f"{run_dir.name}:held-out"
    stratum = evaluation.get("stratum", "Test")
    base_scores = scores(baseline, labels).double()
    base_accuracy = accuracy(baseline, labels)
    threshold = 0.70
    layers = list(dict.fromkeys([
        *feature_modules, *(endpoint for edge in architecture_edges for endpoint in edge),
        "classifier-logits",
    ]))

    def node_id(layer, unit=None):
        axis = f":axis1:unit{unit}" if unit is not None else ""
        return f"{model_id}:{checkpoint_sha256}:{layer}:call0:output{axis}"

    def node(layer, unit=None):
        return {
            "id": node_id(layer, unit), "model_id": model_id, "checkpoint_sha256": checkpoint_sha256,
            "module_path": layer, "call_index": 0, "kind": "module" if unit is None else "channel",
            "tensor_name": "output", "axis": None if unit is None else 1, "unit_index": unit,
        }

    nodes = [node(layer) for layer in layers]
    metrics = []

    def metric(category, layer, unit_index, name, definition, value, unit, evidence_ids, **extra):
        identifier = node_id(layer, unit_index)
        metrics.append({
            "metric_id": f"{identifier}:{category}:{name}", "object_id": identifier,
            "run_id": run_dir.name, "name": name, "category": category, "definition": definition,
            "population_id": population_id, "value": value, "unit": unit, "direction": None,
            "uncertainty": {"interval": None, "reason": "Statistique descriptive sur les observations retenues."},
            "evidence_ids": evidence_ids, "provenance": "observed", **extra,
        })

    metric("evaluation", "classifier-logits", None, "Exactitude du modèle",
           "Fraction des classes correctement prédites sur la population de cet export.",
           base_accuracy, "fraction", ["experiment"])

    similarity = []
    cards = []
    means = {}
    candidate_card = next((index for index, row in enumerate(baseline) if row.argmax() == labels[index]), 0)
    for layer, captured in captures.items():
        values = captured.double().numpy()
        channels = values.shape[1]
        means[layer] = values.mean(axis=(2, 3))
        centered = means[layer] - means[layer].mean(axis=0)
        norms = np.linalg.norm(centered, axis=0)
        correlations = np.divide(centered.T @ centered, norms[:, None] * norms[None, :],
                                 out=np.zeros((channels, channels)), where=(norms[:, None] * norms[None, :]) > 0)
        for unit in range(channels):
            nodes.append(node(layer, unit))
            weights = []
            for other in range(channels):
                correlation = float(correlations[unit, other])
                if other == unit or abs(correlation) < threshold:
                    continue
                weights.append(abs(correlation))
                if other > unit:
                    similarity.append({"source": node_id(layer, unit), "target": node_id(layer, other), "weight": correlation})
            metric("activity", layer, unit, "RMS brute", "Racine de la moyenne des carrés sur les exemples et positions.",
                   float(np.sqrt(np.mean(np.square(values[:, unit])))), "activation", ["capture"])
            metric("centrality", layer, unit, "Degré pondéré",
                   "Somme des modules des corrélations retenues, divisée par le nombre d'autres canaux.",
                   float(sum(weights) / (channels - 1)) if channels > 1 else None,
                   "sans unité", ["capture", "similarity"], normalization="|Pearson| ≥ 0,70")
            cards.append({
                "object_id": node_id(layer, unit), "sample_id": sample_ids[candidate_card],
                "population_id": population_id, "unit": "activation",
                "values": values[candidate_card, unit].tolist(), "evidence_ids": ["capture"],
            })

    interventions, responses, sensitivity = [], [], []
    for unit, changed in enumerate(changes):
        after = scores(changed, labels).double()
        mean_abs = float((after - base_scores).abs().mean())
        after_accuracy = accuracy(changed, labels)
        edge_keys = {"source": node_id(intervention_module, unit), "target": node_id("classifier-logits")}
        interventions.append(edge_keys | {"weight": mean_abs})
        responses.append({
            "object_id": node_id(intervention_module, unit), "after_true_class_logits": after.tolist(),
            "after_predicted": changed.argmax(dim=1).tolist(), "after_accuracy": after_accuracy,
            "mean_absolute_true_logit_change": mean_abs,
        })
        metric("intervention", intervention_module, unit, "Effet sur le logit de la vraie classe",
               "Moyenne appariée de |logit après ablation − logit de référence| pour la vraie classe.",
               mean_abs, "logit", ["interventions", "experiment"],
               comparison={"before": float(base_scores.mean()), "after": float(after.mean()),
                           "before_label": "Logit moyen avant", "after_label": "Logit moyen après"})
        metric("evaluation", intervention_module, unit, "Exactitude après ablation",
               "Fraction des exemples correctement classés après mise à zéro du canal.",
               after_accuracy, "fraction", ["interventions", "experiment"],
               comparison={"before": base_accuracy, "after": after_accuracy,
                           "before_label": "Exactitude avant", "after_label": "Exactitude après"})
        if derivatives is not None:
            sensitivity.append(edge_keys | {"weight": derivatives[unit]})
            metric("sensitivity", intervention_module, unit, "Dérivée locale",
                   "Dérivée moyenne du logit de la vraie classe pour un décalage uniforme de toutes les positions du canal.",
                   derivatives[unit], "logit / activation", ["sensitivity"])

    first, last = feature_modules[0], feature_modules[-1]
    cka = linear_cka(sample_ids, means[first], sample_ids, means[last])
    metric("geometry", last, None, "CKA linéaire", f"Alignement linéaire centré des moyennes spatiales appariées de {first} et {last}.",
           cka, "sans unité", ["geometry", "capture"])
    architecture = [{"source": node_id(source), "target": node_id(target), "weight": None} for source, target in architecture_edges]

    def graph(kind, edges, description, weight, directed, granularity, evidence, signed=False, isolated=()):
        vertices = list(dict.fromkeys([*isolated, *(vertex for edge in edges for vertex in (edge["source"], edge["target"]))]))
        return {
            "graph_id": f"{run_dir.name}:{kind}", "kind": kind, "directed": directed, "signed": signed,
            "construction": {"description": description}, "population_id": population_id,
            "node_granularity": granularity, "weight_meaning": weight,
            "node_ids": vertices, "edge_artifact": evidence, "evidence_ids": [evidence],
        }

    graphs = []
    if architecture:
        graphs.append(graph("architecture", architecture, "Dépendances de calcul indiquées par l'adaptateur du modèle.",
                            "Dépendance structurelle", True, "module", "architecture"))
    graphs.append(graph("similarity", similarity, "Pearson sur moyennes spatiales dans chaque couche. Les paires à variance nulle sont omises.",
                        "Corrélation de Pearson signée", False, "channel", "similarity", signed=True,
                        isolated=[item["id"] for item in nodes if item["kind"] == "channel"])
                  | {"threshold_policy": {"absolute_minimum": threshold}})
    if derivatives is not None:
        graphs.append(graph("sensitivity", sensitivity, "Gradient du logit de la vraie classe au point d'intervention.",
                            "Dérivée du logit", True, "channel-to-output", "sensitivity", signed=True))
    graphs.append(graph("intervention", interventions, "Mise à zéro d'un canal à la fois dans la couche instrumentée.",
                        "Écart absolu moyen du logit vrai", True, "channel-to-output", "interventions"))

    topology = persistence(sample_ids, {first: means[first], last: means[last]}, "observed")
    records = {
        "experiment": {"provenance": "observed", "model_id": model_id, "checkpoint_sha256": checkpoint_sha256,
                       "sample_ids": sample_ids, "dataset": dataset, "evaluation": evaluation, "checks": checks,
                       "tool_versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
                       "backend": "cpu", "dtype": str(inputs.dtype), "input_shape": list(inputs.shape),
                       "model_mode": "eval", "accuracy": base_accuracy, "labels": labels.tolist(),
                       "predicted": baseline.argmax(dim=1).tolist(), "baseline_true_class_logits": base_scores.tolist(),
                       "capture_policy": "moyennes N×C pour tous les exemples, cartes de sortie d’un exemple par couche"},
        "capture": {"provenance": "observed", "sample_ids": sample_ids, "maps": cards,
                    "means": {key: array.tolist() for key, array in means.items()}},
        "similarity": {"provenance": "observed", "edges": similarity, "absolute_minimum": threshold},
        "interventions": {"provenance": "observed", "edges": interventions, "responses": responses,
                          "replacement": 0, "sample_ids": sample_ids, "module_path": intervention_module,
                          "labels": labels.tolist(), "baseline_true_class_logits": base_scores.tolist()},
        "geometry": {"provenance": "observed", "sample_ids": sample_ids, "linear_cka": cka,
                     "source": first, "target": last, "reference": "https://proceedings.mlr.press/v97/kornblith19a.html"},
        "persistence": topology,
    }
    if architecture:
        records["architecture"] = {"provenance": "observed", "edges": architecture}
    if derivatives is not None:
        records["sensitivity"] = {"provenance": "observed", "edges": sensitivity}

    run_dir.mkdir(parents=True)
    artifacts = []
    for key, record in records.items():
        path = run_dir / f"{key}.json"
        write_json(path, record)
        artifacts.append({
            "id": key, "path": path.relative_to(root).as_posix(), "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size, "provenance": "observed", "kind": "json", "phase": "integration",
        })
    source = run_dir / "ATLAS_EXPORT.json"
    write_json(source, {
        "schema_version": "1.0", "provenance": "observed", "run_ids": [run_dir.name],
        "nodes": nodes, "graphs": graphs, "metrics": metrics, "artifacts": artifacts,
        "cards": cards, "topology": topology | {"evidence_ids": ["persistence"]},
        "populations": [{"id": population_id, "label": f"{len(sample_ids)} observations appariées",
                         "dataset": dataset, "stratum": stratum, "sample_ids": sample_ids}],
        "summary": f"{model_id} · {dataset} · modèle de classification de référence · exactitude sur les observations affichées : {base_accuracy:.1%}.",
        "capture_limit": f"Mesures sur {len(sample_ids)} exemples. Cartes pour une observation. Ablations limitées à {intervention_module}.",
    })
    render_export(source, run_dir / "index.html", root, schema)
    return source
