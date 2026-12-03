#!/usr/bin/env python3
"""Validate atlas exports and build a private, offline HTML reader."""

import argparse
import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

from jsonschema import Draft202012Validator

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parent
DEFAULT_SCHEMA = LAB_ROOT.parent / ".agents/skills/neural-atlas/assets" / "atlas-export.schema.json"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Clé JSON dupliquée : {key}")
        result[key] = value
    return result


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Valeur JSON non finie : {value}")
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys,
                      parse_float=finite, parse_constant=finite)


def write_text(path, content):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def write_json(path, data):
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inside(root, location):
    path = Path(location)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Chemin de preuve non relatif : {location}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Chemin de preuve hors du laboratoire : {location}")
    return resolved


def index(records, key, title):
    result = {}
    for row in records:
        identifier = row[key]
        if not isinstance(identifier, str) or not identifier or identifier in result:
            raise ValueError(f"Identifiant absent ou dupliqué ({title}) : {identifier}")
        result[identifier] = row
    return result


def validate_export(data, root=LAB_ROOT, schema=DEFAULT_SCHEMA):
    validator = Draft202012Validator(read_json(schema))
    for error in validator.iter_errors(data):
        path = ".".join(map(str, error.absolute_path))
        raise ValueError(f"Format Atlas v1 ({path}) : {error.message}")

    nodes = index(data["nodes"], "id", "nœud")
    artifacts = index(data.get("artifacts", []), "id", "preuve")
    metrics = index(data["metrics"], "metric_id", "mesure")
    graphs = index(data["graphs"], "graph_id", "graphe")
    run_ids = data.get("run_ids")
    populations = index(data.get("populations", []), "id", "population")
    if run_ids is not None:
        if any(metric["run_id"] not in run_ids for metric in metrics.values()):
            raise ValueError("Une mesure référence une expérience absente.")

    for identifier, item in populations.items():
        samples = item.get("sample_ids", [])
        if not isinstance(samples, list) or any(not isinstance(sample, str) for sample in samples):
            raise ValueError(f"Échantillons invalides : {identifier}")
        if len(set(samples)) != len(samples):
            raise ValueError(f"Observations dupliquées : {identifier}")

    for key, item in artifacts.items():
        path = inside(root, item["path"])
        if not path.is_file():
            raise ValueError(f"Preuve absente ({key}) : {item['path']}")
        if ("size_bytes" in item and path.stat().st_size != item["size_bytes"]) or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Preuve modifiée ({key}) : {item['path']}")

    for item in [*graphs.values(), *metrics.values(), *data.get("cards", [])]:
        if populations and item["population_id"] not in populations:
            raise ValueError(f"Population absente : {item['population_id']}")
        references = item.get("evidence_ids", [])
        if any(reference not in artifacts for reference in references):
            raise ValueError(f"Référence à une preuve absente : {references}")

    for item in (*metrics.values(), *data.get("cards", [])):
        if item["object_id"] not in nodes:
            raise ValueError(f"Objet mesuré absent : {item['object_id']}")
    for item in data.get("cards", []):
        population = populations.get(item["population_id"], {})
        if population.get("sample_ids") and item["sample_id"] not in population["sample_ids"]:
            raise ValueError(f"Échantillon absent de la population : {item['sample_id']}")
        values = item["values"]
        if not values or not values[0] or any(len(row) != len(values[0]) for row in values):
            raise ValueError("Carte spatiale vide ou irrégulière.")
        if any(isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)
               for row in values for value in row):
            raise ValueError("Valeur de carte spatiale invalide.")

    graph_details = {}
    for identifier, graph in graphs.items():
        values = {}
        for kind, field, from_file in (("edges", "edge_artifact", "edges"), ("node_ids", "node_artifact", "nodes")):
            referenced = graph.get(field)
            inline = graph.get(kind)
            if referenced is None:
                values[kind] = inline or []
                continue
            if referenced not in artifacts:
                raise ValueError(f"Preuve de graphe absente : {referenced}")
            path = inside(root, artifacts[referenced]["path"])
            artifact = read_json(path)
            values[kind] = artifact.get(from_file) if isinstance(artifact, dict) else artifact
            if inline is not None and inline != values[kind]:
                raise ValueError(f"Deux définitions différentes pour {identifier}.{kind}")
        if any(node_id not in nodes for node_id in values["node_ids"]):
            raise ValueError(f"Nœud de graphe absent : {identifier}")
        for edge in values["edges"]:
            if edge["source"] not in nodes or edge["target"] not in nodes:
                raise ValueError(f"Extrémité de graphe absente : {identifier}")
            weight = edge.get("weight")
            if weight is not None and (isinstance(weight, bool) or not isinstance(weight, (float, int)) or not math.isfinite(weight)):
                raise ValueError(f"Poids de graphe invalide : {identifier}")
        graph_details[identifier] = values
    return graph_details


def inline_json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def content_hash(content):
    return base64.b64encode(hashlib.sha256(content.encode()).digest()).decode()


def render_export(source, output, root=LAB_ROOT, schema=DEFAULT_SCHEMA):
    data = read_json(source)
    graph_details = validate_export(data, root, schema)
    view = copy.deepcopy(data)
    for graph in view["graphs"]:
        graph.update(graph_details[graph["graph_id"]])
    for artifact in view.get("artifacts", []):
        relative = os.path.relpath(inside(root, artifact["path"]), output.parent.resolve())
        artifact["href"] = quote(relative, safe="/")
    view["export_href"] = quote(os.path.relpath(source.resolve(), output.parent.resolve()), safe="/")
    style = (HERE / "style.css").read_text(encoding="utf-8")
    script = (HERE / "view.js").read_text(encoding="utf-8")
    template = (HERE / "template.html").read_text(encoding="utf-8")
    policy = "default-src 'none'; base-uri 'none'; form-action 'none'; " + (
        f"style-src 'sha256-{content_hash(style)}'; script-src 'sha256-{content_hash(script)}'"
    )
    html = template.replace("<!--POLICY-->", policy).replace("<!--STYLE-->", style)
    html = html.replace("<!--SCRIPT-->", script).replace("<!--DATA-->", inline_json(view))
    write_text(output, html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LAB_ROOT)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("export", type=Path)
    render = commands.add_parser("render")
    render.add_argument("export", type=Path)
    render.add_argument("--output", type=Path, required=True)
    toy = commands.add_parser("toy")
    toy.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "toy":
            from toy import run_toy

            directory = args.run_dir.resolve()
            if not directory.is_relative_to(args.root.resolve()):
                raise ValueError("Le dossier du run doit se trouver dans le laboratoire.")
            run_toy(directory, args.root, args.schema)
            print(directory / "index.html")
        if args.command == "validate":
            data = read_json(args.export)
            validate_export(data, args.root, args.schema)
            print(f"Atlas v1 valide : {len(data['nodes'])} nœuds, {len(data['metrics'])} mesures, "
                  f"{len(data.get('artifacts', []))} preuves.")
        if args.command == "render":
            render_export(args.export, args.output, args.root, args.schema)
            print(args.output.resolve())
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
