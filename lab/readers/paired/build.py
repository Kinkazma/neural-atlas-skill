#!/usr/bin/env python3
"""Render the portable TruFor reader from measured, linked evidence."""

import argparse
from base64 import b64encode
from collections import Counter
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
from statistics import median
import tempfile

from compose_case import compose, sha
from entry import STUDY_OUTPUT, select_reader

HERE = Path(__file__).resolve().parent
def source_files(study):
    evidence = study / "evidence"
    observations = evidence / "observations" / "main"
    return {
        "cohort.json": study / "cohort.json",
        "observations.json": observations / "report.json",
        "topology.json": evidence / "topology" / "representation-comparison.json",
        "causal.json": evidence / "causal" / "patching.json",
        "premix.json": evidence / "causal" / "premix.json",
        "readout.json": evidence / "readout" / "linear-contributions.json",
        "jupyter-summary.json": evidence / "viewer" / "jupyter-summary.json",
        "netrep.json": evidence / "tools" / "geometry-extension" / "netrep.json",
        "holonomy.json": evidence / "tools" / "geometry-extension" / "holonomy.json",
        "gram.json": evidence / "tools" / "geometry-extension" / "gram-channel-influence.json",
        "rtd-ae.json": evidence / "tools" / "geometry-extension" / "rtd-ae.json",
        "structure.json": evidence / "tools" / "structure" / "first" / "report.json",
        "pulsar.json": evidence / "tools" / "geometry-extension" / "pulsar.json",
        "captum.json": evidence / "attribution" / "captum-cpu" / "report.json",
        "nnsight.json": evidence / "attribution" / "nnsight-cpu" / "report.json",
        "attention-heads.json": evidence / "tools" / "attention-heads" / "first" / "report.json",
        "decoder-width.json": evidence / "compression" / "decoder-width.json",
        "channel-surgery.json": evidence / "compression" / "channel-surgery.json",
        "deep-surgery.json": evidence / "compression" / "deep-surgery.json",
        "noise-schedule-measured.json": evidence / "compression" / "noise-schedule-measured.json",
        "fidelity-95-98.json": evidence / "compression" / "fidelity-95-98.json",
        "fidelity-confirmation.json": evidence / "compression" / "fidelity-confirmation.json",
        "cohort-confirmation.json": study / "cohort-confirmation.json",
        "noise-schedule-native.json": evidence / "compression" / "noise-schedule-native.json",
        "under-cut-geometry.json": evidence / "topology" / "under-cut-geometry.json",
    }


REQUIRED_FILES = {"cohort.json", "observations.json", "topology.json", "causal.json"}
VIEWS = (
    ("cohorte", "Cohorte"), ("architecture", "Architecture"), ("activations", "Activations"),
    ("topologie", "Topologie"), ("interventions", "Interventions"), ("chirurgie", "Chirurgie"),
    ("execution", "Exécution"),
)
COLLECTIONS = {"coverage": "COVERAGE", "comofod-available": "CoMoFoD disponible", "cocoglide": "CocoGlide"}
SPLITS = {"development": "Développement", "check": "Vérification"}
ALL = {"all": "Toutes les paires"}
CONDITIONS = {
    "restore_roi": "Original → retouche, dans le masque",
    "restore_outside": "Original → retouche, hors masque",
    "inject_roi": "Retouche → original, dans le masque",
    "identity": "Identité",
    "roi_minus_outside": "Restauration dans masque − contrôle hors masque",
    "unavailable": "Support apparié indisponible",
}
REGIONS = {"roi": "Dans le masque", "outside": "Hors masque"}


def read_evidence(paths):
    documents, fingerprints = {}, {}
    for key, path in paths.items():
        if path.is_file():
            content = path.read_bytes()
            documents[key] = json.loads(content)
            fingerprints[key] = sha256(content).hexdigest()
    return documents, fingerprints


def atomic(path, content):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, str):
        return escape(value)
    if isinstance(value, bool):
        return "Oui" if value else "Non"
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("Une mesure du dossier de preuve est non finie.")
        if isinstance(value, int):
            return f"{value:,}".replace(",", " ")
        return f"{value:.5g}".replace(".", ",")
    if isinstance(value, (list, tuple)):
        return " × ".join(fmt(item) for item in value)
    return escape(str(value))


def attr(value):
    return escape(str(value), quote=True)


def percentage(value):
    return "—" if value is None else f"{100 * value:.2f}".replace(".", ",") + " %"


def link(url, title):
    return f'<a href="{attr(url)}">{escape(title)}</a>'


def links(*pairs):
    if not pairs:
        return ""
    return '<div class="proof">' + "".join(link(*item) for item in pairs) + '</div>'


def card(title, body):
    return f'<article class="card"><h3>{escape(title)}</h3>{body}</article>'


def section(identifier, title, lead, body):
    return f'<section id="{identifier}" data-view><h2>{escape(title)}</h2><p>{escape(lead)}</p>{body}</section>'


def grid(headers, rows, *, numeric=(), filters=(), defaults=None):
    if not rows:
        return '<p class="empty">Aucune mesure disponible pour cette vue.</p>'
    attr_numeric = ' class="num"'
    columns = "".join(f'<th scope="col"{attr_numeric if idx in numeric else ""}>{escape(name)}</th>'
                      for idx, name in enumerate(headers))
    lines = []
    for cells, data in rows:
        if len(cells) != len(headers):
            raise ValueError("Une ligne contient un autre nombre de cellules que son en-tête.")
        data_attrs = "".join(f' data-{key}="{attr(value)}"' for key, value in data.items())
        values = "".join(f'<td{attr_numeric if idx in numeric else ""}>{value}</td>'
                         for idx, value in enumerate(cells))
        lines.append(f'<tr data-filter-row{data_attrs}>{values}</tr>')
    filters_html = []
    defaults = defaults or {}
    for key, title, options in filters:
        opts = '<option value="">Tout</option>'
        for value, label in options.items():
            if any(row_data.get(key) == value for _, row_data in rows):
                selected = " selected" if defaults.get(key) == value else ""
                opts += f'<option value="{attr(value)}"{selected}>{escape(label)}</option>'
        filters_html.append(f'<label>{escape(title)}<select data-match="{attr(key)}">{opts}</select></label>')
    control = ""
    if filters_html:
        control = '<div class="filter-bar">' + "".join(filters_html) + (
            '<span class="scope" aria-live="polite" data-filter-count></span></div>'
        )
    return '<div data-filterable>' + control + (
        '<div class="table-wrap"><table class="metrics"><thead><tr>' + columns +
        '</tr></thead><tbody>' + "".join(lines) + '</tbody></table></div></div>'
    )


def paired_filter():
    return (("dataset", "Collection", COLLECTIONS), ("split", "Partition", SPLITS))


def ordered_sites(observations):
    return observations.get("capture_sites", [])


def site_name(row):
    return row.get("name", row.get("site"))


def stage_labels(sites):
    return {site_name(row): site_name(row) for row in sites if site_name(row)}


def observation_pairs(observations, cohort):
    expected = {row["id"]: row for row in cohort}
    by_id = {}
    for row in observations.get("pairs", []):
        ident = row["id"]
        if ident not in expected or ident in by_id:
            raise ValueError(f"Observation sans identifiant unique dans la cohorte : {ident}")
        if any(row[key] != expected[ident][key] for key in ("dataset", "split")):
            raise ValueError(f"Métadonnées de partition incohérentes : {ident}")
        for side in ("original", "edited"):
            source, measured = expected[ident][side], row[side]
            if measured["id"] != source["id"] or measured["image_sha256"] != source["sha256"]:
                raise ValueError(f"Une observation ne correspond pas à son fichier source : {ident} {side}")
        by_id[ident] = row
    return by_id


def score(side):
    return side.get("scores", {}).get("official_global_score")


def cohort_view(cohort, by_id, case, figure):
    counts = Counter(row["dataset"] for row in cohort)
    markers = ''.join(f'<span>{escape(COLLECTIONS.get(name, name))} · {n} paires</span>'
                      for name, n in sorted(counts.items()))
    body = f'<div class="marker-row">{markers}</div>'
    case_rows = []
    for row in cohort:
        measured = by_id.get(row["id"], {})
        original = score(measured.get("original", {}))
        edited = score(measured.get("edited", {}))
        case_rows.append((
            [
                f'<code>{fmt(row["id"])}</code>', fmt(COLLECTIONS.get(row["dataset"], row["dataset"])),
                fmt(SPLITS.get(row["split"], row["split"])), fmt(row["shape"]), percentage(row["mask"]["fraction"]),
                fmt(row["pixel_deltas"].get("roi_mean_absolute_rgb_codes")),
                fmt(row["pixel_deltas"].get("outside_mean_absolute_rgb_codes")),
                fmt(original), fmt(edited), fmt(edited - original if edited is not None and original is not None else None),
            ], {"dataset": row["dataset"], "split": row["split"]},
        ))
    if figure:
        ident = case["id"]
        measured = by_id[ident]
        clean_roi = measured["original"]["regions"]["roi"]["localization_mean"]
        edited_roi = measured["edited"]["regions"]["roi"]["localization_mean"]
        caption = (f' Score image {fmt(score(measured["original"]))} → {fmt(score(measured["edited"]))}. '
                   f'Localisation moyenne dans le masque {fmt(clean_roi)} → {fmt(edited_roi)}. ')
        body += (
            f'<figure class="card case"><img src="case.png" width="{figure["preview_shape"][1]}" '
            f'height="{figure["preview_shape"][0]}" alt="Pour {attr(ident)}, image originale et retouche '
            f'alignées, masque annoté, cartes de localisation et carte de confiance."><figcaption>'
            f'<strong>{fmt(ident)}</strong> · Premier cas de développement inscrit au manifeste. '
            f'Fraction masquée {percentage(case["mask"]["fraction"])}. '
            + caption +
            'L’affichage conserve les proportions. Localisation par softmax de la classe retouchée et confiance par sigmoïde. '
            'Échelle commune [0, 1]. '
            + link("case.png", "Ouvrir la figure à sa taille native") + '</figcaption></figure>'
        )
    table = grid(
        ("Paire", "Collection", "Partition", "H × L", "Masque", "|Δ RGB| masque", "|Δ RGB| hors masque",
         "Score original", "Score retouche", "Δ score"),
        case_rows, numeric=range(3, 10), filters=paired_filter(),
    )
    body += card("Paires et contrôles de pixels", table + (
        '<p class="scope">Les écarts RGB sont des valeurs absolues moyennes de codes 8 bits. '
        'Les scores image sont les sorties officielles sigmoïdes et Δ score vaut retouche moins original.</p>'
        + links(("cohort.json", "Manifeste et annotations"), *((("observations.json", "Détail des sorties"),) if by_id else ()))
    ))
    return section("cohorte", "Cohorte et sorties",
                   "Photographies originales et retouchées appariées dans le repère pixel de l’annotation.", body)


def architecture_view(observations, structure):
    identity = observations.get("identity", {})
    chain = (
        ("Image et empreinte", "RGB natif / 256. La branche DnCNN produit l’empreinte Noiseprint++ utilisée par le second flux."),
        ("Deux flux CMX", "Les blocs FRM rectifient les flux RGB et Noiseprint à quatre échelles. Les FFM fusionnent les sorties rectifiées."),
        ("Deux décodeurs", "Les caractéristiques fusionnées alimentent les têtes de localisation et de confiance. Les logits sont remontés à la grille d’entrée."),
        ("Score image", "Le score officiel agrège les logits de confiance et la différence des deux logits de localisation, puis applique une sigmoïde."),
    )
    body = '<div class="lineage">' + "".join(
        f'<div><strong>{escape(title)}</strong><p>{escape(text)}</p></div>' for title, text in chain
    ) + '</div>'
    if identity:
        body += card("Identité du modèle observé", (
            f'<p>Paramètres : {fmt(identity.get("parameters"))} · {fmt(identity.get("device"))} · '
            f'{fmt(identity.get("dtype"))}</p><p class="break">Checkpoint <code>{fmt(identity.get("checkpoint_sha256"))}</code></p>'
            f'<p class="break">État tensoriel <code>{fmt(identity.get("tensor_state_sha256"))}</code></p>'
        ))
    rows = [([f'<code>{fmt(site_name(item))}</code>', f'<code>{fmt(item.get("module_path", item.get("path")))}</code>',
              fmt(item.get("output_index"))], {}) for item in ordered_sites(observations)]
    body += card("Points de capture", grid(("Site", "Chemin PyTorch", "Sortie du tuple"), rows) + (
        links(("observations.json", "Points de capture et empreintes des sources")) if rows else ""
    ))
    if structure:
        tools = structure["measurements"]
        trace = tools.get("torchlens", {}).get("result", {})
        traced = trace.get("logged_layer_count")
        parity = trace.get("output_parity_vs_native_image_crop", {}).get("max_absolute_delta")
        body += card("Trace et dépendances structurelles", (
            f'<p>TorchLens a observé {fmt(traced)} opérations sur le sous-graphe du décodeur de localisation '
            f'du cas {fmt(structure["pair_id"])}. Écart maximal avec le recadrage de la sortie native {fmt(parity)}.</p>'
            '<p>Le relevé détaille les dépendances Torch-Pruning, la factorisation de poids et la persistance des graphes de poids.</p>'
            + links(("structure.json", "Trace, dépendances et relevés de structure"))
        ))
    return section("architecture", "Chemins du réseau",
                   "Chemin de calcul de la référence gelée et emplacements des tenseurs relevés.", body)


def readout_card(readout):
    if not readout:
        return ""
    rows = []
    populations = {**SPLITS, **COLLECTIONS}
    heads = {"localization": "Localisation", "confidence": "Confiance"}
    for name, cohorts in readout["heads"].items():
        for cohort, result in cohorts.items():
            channel = result["channel333"]
            rows.append((
                [fmt(heads.get(name, name)), fmt(populations.get(cohort, cohort)), fmt(result["n"]),
                 fmt(channel["readout_weight"]), fmt(channel["one_based_rank_by_mean_abs_contribution"]),
                 fmt(channel["median_signed_contribution"]), percentage(channel["median_share_of_absolute_sum"])],
                {"head": name, "population": cohort},
            ))
    return card("Contribution linéaire du canal 333", grid(
        ("Tête", "Cohorte", "Paires", "Poids", "Rang", "Contribution médiane", "Part absolue médiane"),
        rows, numeric=range(2, 7), filters=(("head", "Tête", heads), ("population", "Cohorte", populations)),
    ) + '<p class="scope">Canal d’index 333 après ReLU. Contribution signée du poids de lecture multiplié par '
        'la double différence de l’activation moyenne, sur la grille du décodeur. Rang par contribution absolue moyenne.</p>'
        + links(("readout.json", "Décomposition, rangs et canaux dominants")))


def attribution_card(documents):
    captum = documents.get("captum.json", {})
    nnsight = documents.get("nnsight.json", {})
    if not captum and not nnsight:
        return ""
    notes, references = [], []
    if captum:
        notes.append(f'Captum a mesuré Gradient × Activation sur {fmt(len(captum["pairs"]))} paires '
                     'pour les logits de localisation, de confiance et de décision globale.')
        references.append(("captum.json", "Attribution Captum et cibles de gradient"))
    if nnsight:
        traced = nnsight["activation"]
        notes.append(f'NNsight a relu le canal {fmt(traced["channel"])} sur {fmt(nnsight["pair_id"])} '
                     f'avec un écart maximal de {fmt(traced["max_abs_vs_native_hook"])} par rapport au hook PyTorch natif.')
        references.append(("nnsight.json", "Trace locale NNsight"))
    return card("Attribution et trace du canal", "".join(f"<p>{note}</p>" for note in notes) + links(*references))


def activations_view(observations, readout, documents):
    rows = []
    populations = {**ALL, **SPLITS, **COLLECTIONS}
    sites = stage_labels(ordered_sites(observations))
    for name, cohorts in observations.get("site_summary", {}).items():
        for cohort, data in cohorts.items():
            rows.append((
                [fmt(name), fmt(populations.get(cohort, cohort)), fmt(data["pairs"]),
                 fmt(data["median_roi_minus_outside_rms_delta"]), fmt(data["q25"]), fmt(data["q75"])],
                {"site": name, "population": cohort},
            ))
    observed = bool(observations)
    body = card("Écart d’activité par couche", grid(
        ("Site", "Cohorte", "Paires", "Médiane de Δ RMS", "Q25", "Q75"), rows, numeric=range(2, 6),
        filters=(("site", "Couche", sites), ("population", "Cohorte", populations)), defaults={"population": "all"},
    ) + '<p class="scope">Pour chaque paire, Δ RMS = (masque − hors masque) sur la retouche moins '
        '(masque − hors masque) sur l’original. Médiane et quartiles résument les valeurs par paire.</p>')
    body += readout_card(readout) + attribution_card(documents)
    if observed:
        channel_rows = []
        for name, selected in observations.get("channel_summaries", {}).items():
            for row in selected:
                historical = row["role"] == "historical_channel_333"
                role = "Canal historique 333" if historical else "Sélection développement"
                channel_rows.append((
                    [fmt(name), fmt(row["channel"]), fmt(role), fmt(row["development_median"]),
                     fmt(row["check_median"]), f'{fmt(row["check_sign_agreement"])} / {fmt(row["check_pairs"])}'],
                    {"site": name, "provenance": "historical" if historical else "development"},
                ))
        body += card("Canaux suivis", grid(
            ("Site", "Canal", "Sélection", "Médiane développement", "Médiane vérification", "Signe concordant"),
            channel_rows, numeric=(1, 3, 4, 5), filters=(("site", "Couche", sites), ("provenance", "Sélection", {
                "historical": "Canal historique 333", "development": "Sélection développement",
            })),
        ) + (
            '<p>Chaque région est alignée dans la grille tensorielle du site. Les moyennes sont appariées par image. '
            'La sélection des canaux est figée sur le développement puis relue sur les paires de vérification.</p>'
            + links(("observations.json", "Observations, définitions et couverture des masques"))
        ))
    return section("activations", "Réponse des couches",
                   "Mesures d’activité dans et hors de la région annotée, avant toute intervention.", body)


def barcode_card(layers):
    available = {}
    for stage in layers:
        regions = {}
        for region, record in stage["regions"].items():
            values = record["cohorts"].get("all")
            if values:
                result = values["rtd"]
                directions = result.get("directions", [])
                regions[region] = {"n": values["n_pairs"], "directions": [
                    {"score": row["score"], "bars": row["barcodes"]["1"]} for row in directions
                ], "backend": result.get("persistence_backend")}
        if regions:
            available[stage["name"]] = regions
    if not available:
        return ""
    names = "".join(f'<option value="{attr(name)}">{fmt(name)}</option>' for name in available)
    encoded = attr(json.dumps(available, allow_nan=False, separators=(",", ":")))
    return card("Barcodes H1 de la RTD", (
        f'<div data-barcode="{encoded}"><div class="filter-bar">'
        f'<label>Couche<select data-barcode-site>{names}</select></label>'
        '<label>Région<select data-barcode-region><option value="roi">Dans le masque</option>'
        '<option value="outside">Hors masque</option></select></label>'
        '<label>Direction<select data-barcode-direction><option value="0">Original → retouche</option>'
        '<option value="1">Retouche → original</option></select></label></div>'
        '<p class="scope" aria-live="polite" data-barcode-status></p>'
        '<canvas class="chart" data-barcode-canvas role="img" aria-label="Intervalles de persistance H1"></canvas>'
        '</div>'
        '<p class="scope">Une ligne par intervalle H1. Un segment pointillé signale une classe essentielle. '
        'L’axe représente les distances euclidiennes divisées par le quantile 0,9 du tirage.</p>'
    ))


def geometry_tool_cards(documents):
    body = ""
    netrep = documents.get("netrep.json", {})
    if netrep:
        rows = []
        for stage in netrep["stages"]:
            for region, row in stage["regions"].items():
                rows.append((
                    [fmt(stage["stage"]), fmt(REGIONS.get(region, region)), fmt(row["dims"]),
                     fmt(row["fitted_heldout_angle_rad"]), fmt(row["heldout_angle_without_alignment_rad"]),
                     fmt(row["heldout_angle_shuffled_development_fit_median_rad"])],
                    {"region": region, "site": stage["stage"]},
                ))
        options = {stage["stage"]: stage["stage"] for stage in netrep["stages"]}
        body += card("Alignement NetRep", grid(
            ("Site", "Région", "Axes PCA", "Angle ajusté", "Angle brut", "Contrôle permuté"),
            rows, numeric=range(2, 6), filters=(("site", "Site", options), ("region", "Région", REGIONS)),
        ) + '<p class="scope">Angles en radians sur les paires de vérification, après ajustement sur le développement.</p>'
            + links(("netrep.json", "NetRep, contrôles et projections appariées")))
    ae = documents.get("rtd-ae.json", {})
    if ae:
        rows = []
        variants = {"reconstruction_only": "Reconstruction", "rtd_ae": "Reconstruction + RTD"}
        for row in ae["results"]:
            rows.append(([
                fmt(variants.get(row["variant"], row["variant"])), fmt(row["seed"]),
                fmt(row["heldout_activation_mse"]), fmt(row["heldout_anchor_rtd_objective"]),
                fmt(row["heldout_anchor_knn_retention"]),
            ], {}))
        body += card("Bottleneck RTD-AE", grid(
            ("Perte d’entraînement", "Graine", "MSE vérification", "RTD vérification", "Voisins conservés"),
            rows, numeric=range(1, 5),
        ) + f'<p class="scope">Site {fmt(ae["activation_stage"])}. Essai d’encodage de caractéristiques '
            'capturées. Mesures sur les ancrages de vérification.</p>'
            + links(("rtd-ae.json", "Protocole, représentations et géométrie des variantes")))
    holonomy = documents.get("holonomy.json", {})
    gram = documents.get("gram.json", {})
    if holonomy or gram:
        notes, references = [], []
        if holonomy:
            notes.append(f'Holonomy a calculé la persistance et la courbure de Forman–Ricci sur {fmt(len(holonomy["stages"]))} sites.')
            references.append(("holonomy.json", "Holonomy et voisinages"))
        if gram:
            notes.append(f'Le retrait algébrique d’une coordonnée dans le Gram centré a été évalué sur {fmt(len(gram["stages"]))} sites.')
            references.append(("gram.json", "Influence géométrique par canal"))
        body += card("Voisinages et Gram", "<p>" + " ".join(notes) + "</p>" + links(*references))
    pulsar = documents.get("pulsar.json", {})
    if pulsar:
        graph = pulsar["component_morphology"]
        body += card("Voisinages Pulsar", (
            f'<p>Site {fmt(pulsar["stage"])}. Cartographie locale de {fmt(pulsar["input_rows"])} déplacements '
            f'd’activation projetés sur {fmt(pulsar["projected_features"])} axes. '
            f'Le graphe donne {fmt(graph["component_count"])} composantes dont {fmt(graph["singleton_count"])} singletons '
            'avec le seuil de ce relevé. La projection a été ajustée sur le développement.</p>'
            + links(("pulsar.json", "Projection, composantes et appartenances"))
        ))
    return body


def topology_view(topology, documents):
    rows = []
    cohorts = {}
    for layer in topology.get("stages", []):
        for region, record in layer.get("regions", {}).items():
            for cohort, values in record.get("cohorts", {}).items():
                if not isinstance(values, dict):
                    continue
                rtd = values.get("rtd", {})
                cka = values.get("cka", values.get("linear_cka"))
                if isinstance(cka, dict):
                    cka = cka.get("matched", cka.get("score", cka.get("value")))
                if not isinstance(rtd, dict):
                    rtd = {"score": rtd}
                backend = rtd.get("persistence_backend")
                region_label = REGIONS.get(region, region)
                if cohort.startswith("collection:"):
                    collection, _, split = cohort.removeprefix("collection:").partition("/")
                    cohort_label = COLLECTIONS.get(collection, collection)
                    if split:
                        cohort_label += " · " + SPLITS.get(split, split)
                else:
                    cohort_label = {**ALL, **SPLITS}.get(cohort, cohort)
                cohorts[cohort] = cohort_label
                spectral = values.get("spectral", {})
                rows.append((
                    [fmt(layer["name"]), fmt(region_label), fmt(cohort_label), fmt(values.get("n_pairs")),
                     fmt(layer.get("channels")), fmt(cka), fmt(values.get("distance_spearman")),
                     fmt(spectral.get("authentic", {}).get("effective_rank")),
                     fmt(spectral.get("edited", {}).get("effective_rank")),
                     fmt(rtd.get("score")), fmt(backend), fmt(values.get("metal_parity", {}).get("status"))],
                    {"region": region, "cohort": cohort, "site": layer["name"]},
                ))
    table = grid(("Site", "Région", "Cohorte", "Paires", "Canaux", "CKA", "Spearman", "Rang eff. original",
                  "Rang eff. retouche", "RTD H1", "Persistance", "Parité Metal"),
                 rows, numeric=range(3, 10), filters=(("region", "Région", REGIONS), ("cohort", "Cohorte", cohorts),
                                                    ("site", "Couche", stage_labels(topology.get("stages", [])))),
                 defaults={"cohort": "all"})
    body = barcode_card(topology.get("stages", [])) + card("Représentations appariées", table + (
        links(("topology.json", "Géométrie, spectres, barcodes et contrôles de topologie")) if topology else ""
    )) + geometry_tool_cards(documents)
    return section("topologie", "Géométrie et topologie",
                   "Comparaisons sur les mêmes paires d’images, par site et région. La divergence topologique et l’alignement géométrique évaluent des propriétés différentes.",
                   body)


def intervention_view(causal, premix, jupyter):
    rows = []
    sites = {}
    for pair in [*causal.get("pairs", []), *premix.get("pairs", [])]:
        for test in pair["tests"]:
            site = test["site"]
            sites[site] = site
            condition = test["condition"]
            effect = test.get("effect", {})
            rows.append((
                [
                    fmt(pair["id"]), fmt(COLLECTIONS.get(pair["dataset"], pair["dataset"])),
                    fmt(SPLITS.get(pair["split"], pair["split"])), fmt(site), fmt(CONDITIONS.get(condition, condition)),
                    fmt(test.get("support_cells", test.get("matched_cells", test.get("cells")))),
                    fmt(effect.get("official_score")), fmt(effect.get("roi_mean")),
                    fmt(effect.get("outside_mean")),
                ], {"dataset": pair["dataset"], "split": pair["split"], "site": site, "condition": condition},
            ))
    filters = (*paired_filter(), ("site", "Site", sites), ("condition", "Contrôle", CONDITIONS))
    summary_rows = []
    for population in [*causal.get("summaries", []), *premix.get("summaries", [])]:
        cohort = population["dataset"]
        split = population["split"]
        treatment = population["condition"]
        site = population["site"]
        measures = population["effects"]
        measure = lambda label: (measures.get(label) or {}).get("mean")
        summary_rows.append((
            [fmt(site), fmt(CONDITIONS.get(treatment, treatment)), fmt({**ALL, **COLLECTIONS}.get(cohort, cohort)),
             fmt({**ALL, **SPLITS}.get(split, split)), fmt(population["n"]), fmt(measure("official_score")),
             fmt(measure("roi_mean")), fmt(measure("outside_mean"))],
            {"dataset": cohort, "split": split, "site": site, "condition": treatment},
        ))
    summary_filters = (("dataset", "Collection", {**ALL, **COLLECTIONS}), ("split", "Partition", {**ALL, **SPLITS}),
                       ("site", "Site", sites), ("condition", "Intervention", CONDITIONS))
    body = card("Effets moyens appariés", grid(
        ("Site", "Intervention", "Collection", "Partition", "Paires", "Δ score", "Δ masque", "Δ hors masque"),
        summary_rows, numeric=range(4, 8), filters=summary_filters, defaults={"dataset": "all", "split": "all"},
    )) + card("Observations par paire", grid(
        ("Paire", "Collection", "Partition", "Site", "Intervention", "Cellules", "Δ score", "Δ localisation masque",
         "Δ localisation hors masque"), rows, numeric=range(5, 9), filters=filters,
    ) + (
        '<p class="scope">Les deltas comparent la sortie interventionnelle à la sortie de l’image receveuse. '
        'Le patchage intervient dans le modèle, par remplacement local d’activations.</p>'
        + links(("causal.json", "Contrôles, métriques de sortie et synthèses"),
                *((("premix.json", "Interventions avant rectification"),) if premix else ()))
        if causal else ""
    ))
    if jupyter:
        result = jupyter["mcp_result"]
        body += card("Vérification indépendante avec Jupyter MCP", (
            f'<p>Au décodeur de localisation, le contraste restauration dans le masque moins contrôle hors masque '
            f'a une moyenne de {fmt(result["mean"])} sur {fmt(result["count"])} paires '
            f'(écart type d’échantillon {fmt(result["sample_stdev"])}). Le calcul local Python concorde.</p>'
            + links(("jupyter-summary.json", "Calcul Jupyter, valeurs par paire et contrôle Python"))
        ))
    return section("interventions", "Tests d’intervention",
                   "Restauration, injection, condition hors masque et contrôle identité sur des activations.", body)
GATE_LABELS = {
    "max_score_error": "score image", "max_edited_ap_loss": "perte d’AP", "max_edited_recall_loss": "perte de rappel",
    "max_authentic_fp_growth": "hausse des faux positifs", "max_map_mae": "erreur de localisation",
    "max_confidence_mae": "erreur de confiance", "max_threshold_flips": "basculements au seuil",
}


def candidate_card(title, evidence, source):
    if not evidence:
        return ""
    rows = []
    parameters = evidence.get("parameter_count", evidence.get("parameters", {}))
    limits = evidence["gates"]
    for phase, label in SPLITS.items():
        for name, entry in evidence.get(phase, {}).get("summary", {}).items():
            gate = entry["gate"]
            failed = []
            for metric, value in gate["values"].items():
                limit = limits.get(metric)
                if limit is not None and value is not None and value > limit:
                    failed.append(f"{GATE_LABELS.get(metric, metric)} {fmt(value)} &gt; {fmt(limit)}")
            failed_items = "<br>".join(failed)
            ratio = entry.get("median_paired_latency_ratio")
            confidence = entry.get("latency_ratio_pair_bootstrap_95")
            bounds = " à ".join(fmt(1 / value) for value in reversed(confidence)) if confidence else "—"
            parameter_count = parameters.get(name)
            rows.append(([
                f'<code>{fmt(name)}</code>', fmt(label), fmt(entry.get("n_pairs")), fmt(parameter_count),
                fmt(1 / ratio if ratio else None), bounds, "Seuils respectés" if gate["pass"] else "Échec qualité",
                failed_items or "—",
            ], {"phase": phase, "gate": "passes" if gate["pass"] else "fails"}))
    default = "check" if evidence.get("check") else "development"
    return card(title, grid(
        ("Variante", "Partition", "Paires", "Paramètres", "Accél. / original", "IC 95 %", "Seuils qualité", "Seuils franchis"),
        rows, numeric=(2, 3, 4, 5), filters=(("phase", "Partition", SPLITS), ("gate", "Qualité", {
            "passes": "Seuils respectés", "fails": "Seuils franchis",
        })), defaults={"phase": default},
    ) + '<p class="scope">Accélération = inverse du ratio de temps apparié. Les seuils qualité portent sur les sorties '
        'mesurées et s’appliquent à la partition affichée. L’intervalle rééchantillonne les paires.</p>'
        + links((source, "Relevé par variante et par paire")))


def historical_card(targeted):
    replay = targeted.get("historical_readout", {})
    if not replay:
        return ""
    channel_ids = ", ".join(str(index) for index in replay["channels"]["eight"])
    rows = []
    for phase, label in SPLITS.items():
        selected = [row for row in replay["rows"] if row["split"] == phase and row["role"] == "edited"]
        for name, variant in (("c333", "Canal 333"), ("eight", "Huit canaux")):
            if not selected:
                continue
            mae = [row["replayed"][name]["map_mae"] for row in selected]
            error = [row["ablated"][name]["official_delta"] for row in selected]
            rows.append(([fmt(variant), fmt(label), fmt(len(selected)), fmt(sum(mae) / len(mae)),
                          fmt(sum(error) / len(error))], {}))
    archive = targeted.get("prior", {}).get("warm_ratios_full_over_release", [])
    timings = ""
    if archive:
        speedups = [row["speedup"] for row in archive]
        timings = (f'<p class="scope">L’archive donne {fmt(min(speedups))} à {fmt(max(speedups))}× sur '
                   f'{fmt(len(speedups))} JPEG natifs. Son graphe compact calcule la carte à huit canaux '
                   'et celle du canal 333. Le graphe complet d’origine produit localisation, confiance, score image et Noiseprint.</p>')
    return card("Lecture historique à huit canaux", (
        f'<p>Indices historiques à partir de zéro <code>{attr(channel_ids)}</code>.</p>'
        + grid(("Lecture", "Partition", "Retouches", "MAE de la relecture", "Δ score après mise à zéro"),
               rows, numeric=(2, 3, 4))
        + '<p class="scope">La relecture applique les coefficients historiques aux activations natives post-ReLU. '
        'La mise à zéro est mesurée avec les trois têtes originales.</p>' + timings
        + links(("channel-surgery.json", "Coefficients, mesures et référence de chronométrage"))
    ))


def archive_probes_card(deep):
    probes = deep.get("archived_native_latency_probes", [])
    if not probes:
        return ""
    rows = []
    for probe in probes:
        for name, speedup in probe["full_speedups"].items():
            error = probe["errors"][name]
            rows.append(([
                fmt(probe["id"]), fmt(probe["shape"]), f'<code>{fmt(name)}</code>', fmt(speedup),
                fmt(error.get("official_rate_error")), fmt(error.get("localization_mae")),
                fmt(error.get("confidence_mae")),
            ], {}))
    return card("JPEG natifs de la référence archivée", grid(
        ("Cas", "H × L", "Variante", "Accél. / original", "Erreur score", "MAE localisation", "MAE confiance"),
        rows, numeric=range(3, 7),
    ) + '<p class="scope">Ratios des passes résidentes sur les mêmes fichiers. Les coupes rapides se lisent '
        'avec leurs erreurs et les seuils des essais sur paires.</p>'
        + links(("deep-surgery.json", "Chronométrages natifs et erreurs par image")))


def under_cut_card(evidence):
    if not evidence:
        return ""
    rows = []
    variants, sites = {}, {}
    sides = {"original": "Originale", "edited": "Retouchée"}
    for record in evidence["results"]:
        variant, site, condition = (record[key] for key in ("variant", "site", "condition"))
        variants[variant] = variant
        sites[site] = site
        for name, populations in record["regions"].items():
            result = populations.get("all")
            if not result:
                continue
            persistence = result.get("independent_persistence", {})
            rows.append(([
                f'<code>{fmt(variant)}</code>', fmt(site), fmt(sides.get(condition, condition)), fmt(REGIONS.get(name, name)),
                fmt(result["n_pairs"]), f'{fmt(result["baseline_width"])} → {fmt(result["cut_width"])}',
                fmt(result["rtd"].get("score")), fmt(result["cka"]), fmt(result["distance_spearman"]),
                fmt(persistence.get("cut_to_baseline_quantile_ratio")), fmt(result.get("metal_exact_same_weight_parity")),
            ], {"variant": variant, "site": site, "condition": condition, "region": name}))
    return card("Géométrie après coupe", grid(
        ("Variante", "Site", "Image", "Région", "Paires", "Canaux", "RTD H1", "CKA", "Spearman", "Ratio quantile", "Parité Metal"),
        rows, numeric=range(4, 10), filters=(("variant", "Variante", variants), ("site", "Site", sites),
                                           ("condition", "Image", sides), ("region", "Région", REGIONS)),
    ) + '<p class="scope">Comparaisons entre la référence et un réseau coupé sur les mêmes observations. '
        'Le ratio de quantile compare les échelles de distance. La preuve lie les mesures aux résultats de tâche.</p>'
        + links(("under-cut-geometry.json", "Représentations, persistance commune et associations à la tâche")))


def surgery_view(compression, targeted, deep, under_cut, attention, noise_schedule):
    body = ""
    if compression:
        candidates = {"original": "Original", "decoders_50": "Deux têtes 512 → 256",
                      "stage3_mlps_75": "MLP d’étape 3, 1 280 → 960", "decoders_50_stage3_mlps_75": "Coupes combinées"}
        rows = []
        for row in compression["summaries"]:
            candidate = row["candidate"]
            dataset = row["dataset"]
            rows.append(([
                fmt(candidates.get(candidate, candidate)), fmt({**ALL, **COLLECTIONS}.get(dataset, dataset)),
                fmt(row["n_pairs"]), fmt(compression["parameter_counts"][candidate]),
                fmt(row["median_paired_latency_ratio"]),
                " à ".join(fmt(item) for item in row["latency_ratio_pair_bootstrap_95"]),
                fmt(row["official_threshold_05_flips"]), fmt(row["edited_delta_roi_recall_05"]["mean"]),
                fmt(row["edited_delta_average_precision_4096"]["mean"]),
            ], {"dataset": dataset}))
        body += card("Coupes physiques pilotes", grid(
            ("Variante", "Collection", "Paires", "Paramètres", "Temps / original", "IC 95 %", "Basculements à 0,5",
             "Δ rappel masque", "Δ AP"), rows, numeric=range(2, 9),
            filters=(("dataset", "Collection", {**ALL, **COLLECTIONS}),), defaults={"dataset": "all"},
        ) + '<p class="scope">Canaux retirés physiquement. Les choix sont établis sur le développement et '
            'évalués sur les paires de vérification. Temps de passe résidente synchronisée. Rappel au seuil pixel '
            '0,5 et AP des images retouchées sur histogramme à 4 096 bins. L’intervalle rééchantillonne les paires.</p>'
            + links(("decoder-width.json", "Indices gardés, formes et métriques complètes")))
    body += candidate_card("Coupes ciblées", targeted, "channel-surgery.json")
    body += historical_card(targeted)
    body += candidate_card("Retrait d’étages de l’encodeur", deep, "deep-surgery.json")
    if deep:
        body += '<p class="scope">La variante all-native-grid conserve les étages et sert de contrôle d’exécution à grille native.</p>'
    body += archive_probes_card(deep)
    body += candidate_card("Largeurs Noiseprint par couche", noise_schedule, "noise-schedule-measured.json")
    body += under_cut_card(under_cut)
    if attention:
        body += card("Suppression de têtes d’attention", (
            '<p>La qualification mécanique compare des têtes réellement retirées au masquage des mêmes têtes, '
            'dans les flux RGB et Noiseprint. Les formes et contrôles des sorties figurent dans le relevé.</p>'
            + links(("attention-heads.json", "Formes Q/KV, têtes et équivalences calculées"))
        ))
    if not body:
        body = '<p class="empty">La preuve de chirurgie de canaux est indisponible.</p>'
    return section("chirurgie", "Suppression de canaux",
                   "Réduction réelle des dimensions des couches, mesurée sur l’original résident et ses variantes.", body)


def execution_view(observations, fidelity, confirmation, native):
    phase_names = {
        "file_sha256_seconds": "Calcul SHA-256 du fichier", "decode_seconds": "Décodage RGB",
        "normalize_seconds": "Normalisation RGB", "transfer_seconds": "Transfert du tenseur",
        "plain_forward_seconds": "Passe résidente sans hooks", "instrumented_forward_seconds": "Passe instrumentée",
        "map_postprocess_seconds": "Post-traitement des sorties",
    }
    all_times = {key: [] for key in phase_names}
    for row in observations.get("pairs", []):
        for side in ("original", "edited"):
            timing = row.get(side, {}).get("timing", {})
            for key in phase_names:
                values = timing.get(key, [])
                all_times[key].extend(values if isinstance(values, list) else [values])
    rows = []
    for key, values in all_times.items():
        if values:
            q90 = sorted(values)[math.ceil(0.9 * len(values)) - 1]
            rows.append(([fmt(phase_names[key]), fmt(len(values)), fmt(1_000 * median(values)), fmt(1_000 * q90)], {}))
    body = card("Temps du relevé", grid(("Étape", "Passes", "Médiane, ms", "P90, ms"), rows, numeric=(1, 2, 3))
                + (f'<p class="scope">Exécution {fmt(observations["identity"]["device"])} FP32. '
                   'Les passes résidentes sont synchronisées et répétées après échauffement pour chaque image.</p>'
                   + links(("observations.json", "Mesures et protocole du relevé")) if observations else ""))
    if fidelity:
        profiles = {
            "noise56": "Noiseprint à 56 canaux",
            "noise-conservative": "Noiseprint conservateur",
            "noise-aggressive": "Noiseprint agressif",
            "prefix1-noise8": "Étage 1 et Noiseprint de largeur 8",
            "historical-eight": "Sonde historique à huit canaux",
        }
        rows = []
        for key, label in profiles.items():
            score = fidelity["summary"][key]
            extra = confirmation.get("summary", {}).get(key)
            checked = [score, extra] if extra else [score]
            count = sum(row["n_edited_active_reference"] for row in checked)
            floor = sum(row["active_at_least_95"] for row in checked)
            ideal = sum(row["active_at_least_98"] for row in checked)
            weakest = min(row["active_dice_min"] for row in checked)
            rows.append(([fmt(label), percentage(weakest), f"{floor}/{count}", f"{ideal}/{count}"], {}))
        body += card("Fidélité au masque prédit par l’original", (
            '<p>Le Dice est mesuré au seuil 0,5 sur les retouches dont le modèle original signale '
            'plus de 0,1 % de la surface.</p>'
            + grid(("Profil", "Dice le plus faible", "Cartes à 95 % ou plus", "Cartes à 98 % ou plus"), rows,
                   numeric=(1, 2, 3))
            + links(("fidelity-95-98.json", "Dice par image et rappel"),
                    ("fidelity-confirmation.json", "Confirmation sur les paires supplémentaires"))
        ))
    if native:
        rows = []
        for probe in native["archived_native_latency_probes"]:
            dimensions = " × ".join(str(value) for value in probe["shape"])
            for key, label in (("conservative", "Coupe conservatrice"),
                               ("conservative-native-grid", "Coupe et décodeurs sur grilles natives")):
                speedup = probe["full_speedups"][key]
                dice = probe["errors"][key]["localization_dice_at_05"]
                rows.append(([fmt(dimensions), fmt(label), fmt(speedup) + "×", percentage(dice)], {}))
        body += card("Trois JPEG à pleine résolution",
                     grid(("Résolution", "Variante", "Gain", "Dice"), rows, numeric=(2, 3))
                     + links(("noise-schedule-native.json", "Chronos et écarts par image")))
    return section("execution", "Exécution et latence",
                   "Décomposition des coûts observés par étape, avec le dispositif et la population de mesure dans chaque preuve.",
                   body)


def content_hash(text):
    return b64encode(sha256(text.encode()).digest()).decode()


def render(documents, fingerprints, *, ready, study, assets_root, output, sources):
    observations_dir = study / 'evidence' / 'observations' / 'main'
    cohort_document = documents["cohort.json"]
    cohort = cohort_document["pairs"]
    if len({row["id"] for row in cohort}) != len(cohort):
        raise ValueError("La cohorte contient plusieurs enregistrements pour le même couple.")
    observations = documents.get("observations.json", {})
    causal = documents.get("causal.json", {})
    premix = documents.get("premix.json", {})
    topology = documents.get("topology.json", {})
    readout = documents.get("readout.json", {})
    jupyter = documents.get("jupyter-summary.json", {})
    compression = documents.get("decoder-width.json", {})
    targeted = documents.get("channel-surgery.json", {})
    deep = documents.get("deep-surgery.json", {})
    under_cut = documents.get("under-cut-geometry.json", {})
    by_id = observation_pairs(observations, cohort)
    cohort_hash = fingerprints["cohort.json"]
    for name, record in documents.items():
        claimed = record.get("cohort_sha256")
        expected = fingerprints.get("cohort-confirmation.json") if name == "fidelity-confirmation.json" else cohort_hash
        if claimed is not None and claimed != expected:
            raise ValueError(f"{name} : empreinte de cohorte incohérente.")
    if topology and topology.get("manifest_sha256") != sha(observations_dir / "topology_manifest.json"):
        raise ValueError("Le manifeste de capture de la topologie ne correspond pas à la preuve.")
    if causal or premix:
        paired = {record["id"]: record for record in cohort}
        for row in [*causal.get("pairs", []), *premix.get("pairs", [])]:
            source = paired[row["id"]]
            if any(row[key] != source[key] for key in ("dataset", "split")):
                raise ValueError("Les interventions ne correspondent pas à la partition de la cohorte.")
    case = next((row for row in cohort if row["split"] == "development"), cohort[0] if cohort else None)
    map_path = observations_dir / "viewer_maps.npz"
    fig = None
    if case and map_path.is_file() and observations:
        selected = observations.get("viewer_sample", {})
        observed_pair = selected.get("id", selected.get("pair_id", selected.get("pair")))
        if observed_pair != case["id"] or selected.get("sha256") != sha(map_path):
            raise ValueError("Les cartes ne correspondent pas au premier cas de développement.")
        with tempfile.NamedTemporaryFile(dir=output, suffix=".png", delete=False) as scratch:
            figure_path = Path(scratch.name)
        try:
            fig = compose(case, map_path, figure_path, project=assets_root, study=study)
            figure_path.replace(output / "case.png")
        finally:
            figure_path.unlink(missing_ok=True)
        fig["path"] = "case.png"
    if ready and (len(by_id) != len(cohort) or fig is None):
        raise ValueError("L’aperçu complet exige les observations de toutes les paires et la figure illustrative.")
    lead = f"{len(cohort)} paires observées · {len(set(row['dataset'] for row in cohort))} collections · référence gelée"
    body = "".join((
        cohort_view(cohort, by_id, case, fig), architecture_view(observations, documents.get("structure.json", {})),
        activations_view(observations, readout, documents), topology_view(topology, documents),
        intervention_view(causal, premix, jupyter),
        surgery_view(compression, targeted, deep, under_cut, documents.get("attention-heads.json", {}),
                     documents.get("noise-schedule-measured.json", {})),
        execution_view(observations, documents.get("fidelity-95-98.json", {}),
                       documents.get("fidelity-confirmation.json", {}), documents.get("noise-schedule-native.json", {})),
    ))
    nav = "".join(link("#" + name, title) for name, title in VIEWS)
    css = (HERE / "style.css").read_text(encoding="utf-8")
    js = (HERE / "view.js").read_text(encoding="utf-8")
    policy = "default-src 'none'; img-src 'self' data:; base-uri 'none'; form-action 'none'; " + (
        f"style-src 'sha256-{content_hash(css)}'; script-src 'sha256-{content_hash(js)}'"
    )
    template = (HERE / "template.html").read_text(encoding="utf-8")
    for key, value in (("POLICY", policy), ("STYLE", css), ("SCRIPT", js), ("LEAD", escape(lead)), ("NAV", nav), ("VIEWS", body)):
        template = template.replace(f"<!--{key}-->", value)
    atomic(output / "index.html", template)
    proof = {
        "schema_version": "1.0", "provenance": "observed", "cohort_sha256": cohort_hash,
        "pairs": len(cohort), "pairs_with_output": len(by_id), "example_pair": case["id"] if case else None,
        "figure": fig, "views": [key for key, _ in VIEWS],
        "sources": {key: {"path": str(sources[key].relative_to(study)), "sha256": fingerprints[key]}
                    for key in documents},
        "html_sha256": sha(output / "index.html"),
    }
    atomic(output / "build.json", json.dumps(proof, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return proof


def main():
    from shutil import copyfile
    from tempfile import TemporaryDirectory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Root of the separately provided study export")
    parser.add_argument("--output", type=Path, help="New directory for an independent export. By default attach the imported study to the atlas homepage.")
    parser.add_argument("--assets-root", type=Path, help="Authorized root for source images, defaults to the study")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    study = args.study.resolve(strict=True)
    output = (args.output or STUDY_OUTPUT).resolve()
    if output.exists():
        parser.error("choose a new output directory")
    sources = source_files(study)
    documents, fingerprints = read_evidence(sources)
    if "cohort.json" not in documents:
        parser.error("the study must contain cohort.json")
    if args.require_complete and REQUIRED_FILES - documents.keys():
        parser.error("missing required observations, topology or interventions")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / "export"
        pending.mkdir()
        proof = render(documents, fingerprints, ready=args.require_complete, study=study,
                       assets_root=(args.assets_root or study).resolve(strict=True), output=pending, sources=sources)
        for key in documents:
            copyfile(sources[key], pending / key)
        home = "#cohorte" if args.output else "../../atlas/index.html"
        (pending / "index.html").write_text((pending / "index.html").read_text().replace('href="../atlas/index.html"', f'href="{home}"'))
        proof["html_sha256"] = sha(pending / "index.html")
        atomic(pending / "build.json", json.dumps(proof, ensure_ascii=False, indent=2) + "\n")
        pending.rename(output)
    if args.output is None:
        select_reader(output / "index.html")
    print(output / "index.html")


if __name__ == "__main__":
    main()
