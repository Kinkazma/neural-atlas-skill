"""Run complementary geometry tools on source-separated TruFor activations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import importlib.metadata as metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from compare_representations import (
    cohort_masks, distances_spearman, pair_means, pairing_permutations,
    read_manifest, read_stage, sha256, summarize_rtd,
)

EMBEDDING_SITES = ("noiseprint", "s1.rgb", "s1.noise", "decoder.localization", "decoder.confidence")
SEEDS = (4242, 3636)


def joint_dev_basis(first, second, dev, maximum=8):
    fitted = np.concatenate((first[dev], second[dev]), axis=0)
    center = fitted.mean(axis=0)
    _, singular, directions = np.linalg.svd(fitted - center, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * max(fitted.shape) * np.finfo(np.float64).eps))
    width = min(maximum, rank, np.count_nonzero(dev) - 1)
    return center, directions[:width], rank


def run_netrep(manifest, observations, stages):
    from netrep.metrics import LinearMetric
    from netrep.utils import angular_distance

    def new_metric():
        return LinearMetric(alpha=1.0, center_columns=True, zero_pad=False, score_method="angular")

    output = []
    compact = {}
    pulsar = None
    available = [stage.name for stage in stages]
    chosen = [name for name in EMBEDDING_SITES if name in available] or available
    pulsar_site = "s1.noise" if "s1.noise" in available else chosen[0]
    for stage in stages:
        start = perf_counter()
        data = pair_means(*read_stage(stage, observations), observations)
        regions = {}
        for region, (x, y, pairs, _) in data.items():
            masks = cohort_masks(pairs)
            dev, check = masks["development"], masks["check"]
            center, basis, rank = joint_dev_basis(x, y, dev)
            x, y = (x - center) @ basis.T, (y - center) @ basis.T
            if x.shape[1] == 0:
                raise ValueError(f"zero development rank at {stage.name}/{region}")
            xdev, ydev, xcheck, ycheck = x[dev], y[dev], x[check], y[check]
            aligned = new_metric().fit(xdev, ydev)
            d_check = float(aligned.score(xcheck, ycheck))
            control = new_metric().fit(xdev, xdev).score(xcheck, xcheck)
            if abs(control) > 5e-8:
                raise RuntimeError("NetRep identity control failed")
            check_before = float(angular_distance(xcheck - xdev.mean(axis=0),
                                                  ycheck - ydev.mean(axis=0)))
            dev_pairs = [pair for pair in pairs if pair.split == "development"]
            alternatives = pairing_permutations(dev_pairs, 12086, 32)
            reference_scores = [float(new_metric().fit(xdev, ydev[permutation]).score(xcheck, ycheck))
                                for permutation in alternatives]
            regions[region] = {
                "dims": x.shape[1], "development_joint_rank": rank,
                "development_pairs": [pair.id for pair in dev_pairs],
                "check_pairs": [pair.id for pair in pairs if pair.split == "check"],
                "fitted_development_angle_rad": float(aligned.score(xdev, ydev)),
                "fitted_heldout_angle_rad": d_check,
                "heldout_angle_without_alignment_rad": check_before,
                "heldout_angle_shuffled_development_fit_median_rad":
                    float(np.median(reference_scores)) if reference_scores else None,
                "shuffled_development_fit_draws": len(reference_scores),
                "heldout_exact_copy_fit_angle_rad": float(control),
            }

            if stage.name in chosen:
                compact.setdefault(stage.name, {})[region] = {
                    "ids": regions[region]["check_pairs"],
                    "authentic": xcheck.tolist(), "edited": ycheck.tolist(),
                    "development_pairs": regions[region]["development_pairs"],
                }

        if stage.name == pulsar_site:
            rows = [(a, b, pair, region) for region, (x, y, pairs, _) in data.items()
                    for a, b, pair in zip(x, y, pairs)]
            a, b = (np.stack([row[i] for row in rows]) for i in (0, 1))
            dev_both = np.array([row[2].split == "development" for row in rows])
            _, basis, _ = joint_dev_basis(a, b, dev_both)
            changes = (b - a) @ basis.T
            pulsar = {
                "stage": stage.name,
                "format": "signed edited minus authentic projection in basis fitted on both regions in development only",
                "coordinates": changes.tolist(),
                "metadata": [{"id": f"{pair.id}/{region}", "pair_id": pair.id, "region": region,
                              "collection": pair.collection, "split": pair.split}
                             for _, _, pair, region in rows],
            }
        output.append({"stage": stage.name, "regions": regions, "seconds": perf_counter() - start})
    return {
        "source_sha256": sha256(manifest), "implementation": f"netrep {metadata.version('netrep')}",
        "api": "netrep.metrics.LinearMetric(alpha=1., center_columns=True, zero_pad=False, score_method='angular')",
        "preprocessing": "common joint development PCA, no more than eight axes, same bases at fit and held-out score",
        "unit": "one paired mean activation per image pair and region",
        "scores": "radians; lower means better alignment",
        "stages": output, "compact_heldout_embeddings": compact, "pulsar_input": pulsar,
    }


def run_ae(manifest, observations, stages, site, epochs):
    import torch
    from rtdae.model import Dataset, _fingerprint
    from rtdae.topology import AELossConfig
    from rtdae.training import FitConfig, fit, load_model

    stage, = [item for item in stages if item.name == site]
    x, y = read_stage(stage, observations)
    roi = np.array([item.region == "roi" for item in observations])
    observations = [item for item in observations if item.region == "roi"]
    # Two separate states of each registered coordinate. Both stay on the
    # same side of the split, as do all positions of a source pair.
    features = np.concatenate((x[roi], y[roi]), axis=0).astype(np.float64)
    train_mask = np.tile([item.pair.split == "development" for item in observations], 2)
    train, check = np.flatnonzero(train_mask), np.flatnonzero(~train_mask)
    ids = tuple(f"{condition}/{item.id}" for condition in ("authentic", "edited") for item in observations)
    center = features[train].mean(axis=0)
    rms = float(np.sqrt(np.mean(np.square(features[train] - center))))
    if not rms:
        raise ValueError("development activations collapsed")
    tensors = torch.from_numpy(((features - center) / rms).astype(np.float32))
    data = Dataset(
        tensors, ids, train, check, check, _fingerprint(tensors, ids, train, check),
        source=f"original-trufor:{site}:{sha256(stage.path)}", provenance="observed",
        preprocessing="development-only column means plus a common positive RMS scale",
    )
    train_pairs = {item.pair.id for item in observations if item.pair.split == "development"}
    check_pairs = {item.pair.id for item in observations if item.pair.split == "check"}
    if train_pairs & check_pairs:
        raise ValueError("source image pair leakage")

    config = FitConfig(
        dataset="json", device="cpu", eval_examples=len(check), latent_dim=8, width=32,
        depth=2, batch_size=16, learning_rate=.004, warmup_epochs=3, topology_weight=.02,
        loss=AELossConfig(construction="paper-triangular", gradient="ordinary",
                         quantile=.9, card=None, generators="cpu"),
    )
    x_check = [item for item in observations if item.pair.split == "check"]
    pair_ids = sorted(check_pairs)
    lookup = {key: [i for i, item in enumerate(x_check) if item.pair.id == key] for key in pair_ids}

    def average_check(values):
        return np.stack([values[lookup[key]].mean(axis=0, dtype=np.float64) for key in pair_ids])

    results = []
    evidence = f"trufor-ae-stage:{sha256(stage.path)}"
    for seed in SEEDS:
        for name, strength in (("reconstruction_only", 0.), ("rtd_ae", config.topology_weight)):
            started = perf_counter()
            actual = replace(config, seed=seed, topology_weight=strength)
            fitted = fit(actual, data, epochs)
            model = load_model(fitted, actual)
            with torch.no_grad():
                _, encoded = model(tensors[check])
            n = len(x_check)
            refs = [average_check(part) for part in np.split(tensors[check].numpy(), [n])]
            projections = [average_check(part) for part in np.split(encoded.numpy(), [n])]
            measures = fitted["evaluation"]
            per_image = {}
            for condition, reference, latent in zip(("authentic", "edited"), refs, projections):
                per_image[condition] = {
                    "normalized_rtd": summarize_rtd(reference, latent, pair_ids, evidence)["score"],
                    "distance_ranks": distances_spearman(reference, latent),
                }
            results.append({
                "variant": name, "seed": seed, "topology_weight": strength,
                "config": asdict(actual), "model_sha256": fitted["model_sha256"],
                "epochs_completed": fitted["epochs_completed"],
                "last_development_epoch": fitted["history"][-1],
                "heldout_activation_mse": measures["mse"],
                "heldout_anchor_rtd_objective": measures["topology_objective"],
                "heldout_anchor_distance_spearman": measures["distance_spearman"],
                "heldout_anchor_knn_retention": measures["neighbor_retention"],
                "heldout_per_image_geometry": per_image,
                "heldout_edit_pair_rtd_before": summarize_rtd(*refs, pair_ids, evidence)["score"],
                "heldout_edit_pair_rtd_after": summarize_rtd(*projections, pair_ids, evidence)["score"],
                "seconds": perf_counter() - started,
            })
            print(f"{site} {name} seed={seed} heldout_mse={measures['mse']:.6f}", flush=True)
    return {
        "source_sha256": sha256(manifest), "activation_stage": site, "activation_sha256": sha256(stage.path),
        "development_pairs": sorted(train_pairs), "check_pairs": pair_ids, "region": "roi",
        "n_development_anchors_both_conditions": len(train), "n_check_anchors_both_conditions": len(check),
        "channel_width": features.shape[1], "preprocessing": data.preprocessing, "development_rms": rms,
        "implementation": "rtdae.training.fit with same optimizer, dimensions and seeded batch schedule",
        "limitation": "bottleneck trial on sampled activations; neither trained network was substituted into TruFor",
        "results": results,
    }


def channel_gram(x):
    xc = x - x.mean(axis=0)
    denominator = np.linalg.norm(xc @ xc.T)
    if denominator == 0:
        return np.zeros(x.shape[1])
    return np.square(xc).sum(axis=0) / denominator


def run_gram(manifest, observations, stages):
    from scipy.stats import spearmanr

    output = []
    for stage in stages:
        data = pair_means(*read_stage(stage, observations), observations)
        regions = {}
        for region, (x, y, pairs, _) in data.items():
            masks = cohort_masks(pairs)
            values = {
                role: {scope: channel_gram(activations[masks[scope]]) for scope in ("development", "check")}
                for role, activations in (("authentic", x), ("edited", y))
            }
            # Worst of the two conditions, retained separately by mask region.
            dev_rank = np.maximum(values["authentic"]["development"], values["edited"]["development"])
            check_rank = np.maximum(values["authentic"]["check"], values["edited"]["check"])
            statistic = None
            if stage.name != "noiseprint" and np.ptp(dev_rank) and np.ptp(check_rank):
                statistic = float(spearmanr(dev_rank, check_rank).statistic)
            regions[region] = {
                "channels": {condition: {split: scores.tolist() for split, scores in s.items()}
                             for condition, s in values.items()},
                "worst_condition_development_to_check_spearman": statistic,
            }
        output.append({"stage": stage.name, "module_path": stage.module_path, "regions": regions})
    return {
        "source_sha256": sha256(manifest),
        "metric": "exact relative Frobenius change of the centered, unnormalised sample Gram after deleting one activation coordinate",
        "formula": "||z_j||² / ||ZZ^T||_F",
        "scope": "one image mean per pair and region; independent development and check reports",
        "limitation": "per-coordinate geometry excludes downstream weights, cross-channel compensation and task sensitivity",
        "stages": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=("netrep", "rtd-ae", "gram"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ae-site", help="Activation site to train on. Defaults to s1.noise if present, otherwise the first measured site.")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    manifest = args.manifest.resolve(strict=True)
    observations, stages, _ = read_manifest(manifest)
    if args.tool == "rtd-ae":
        site = args.ae_site or next((s.name for s in stages if s.name == "s1.noise"), stages[0].name)
        data = run_ae(manifest, observations, stages, site, args.epochs)
    else:
        operation = run_netrep if args.tool == "netrep" else run_gram
        data = operation(manifest, observations, stages)
    content = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content)


if __name__ == "__main__":
    main()
