"""Geometry and topology of independently matched TruFor image pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
from itertools import permutations, product
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
from rtd import RTDConfig, compare_representations, cpu_distances, flag_diagrams

REGIONS = ("roi", "outside")
BASE_SEED = 365121
PCA_WIDTHS = (2, 4, 8)


@dataclass(frozen=True)
class Pair:
    id: str
    collection: str
    split: str


@dataclass(frozen=True)
class Observation:
    id: str
    pair: Pair
    region: str


@dataclass(frozen=True)
class Stage:
    name: str
    path: Path
    module_path: str | None
    output_index: int | None


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_manifest(
    path: Path, *, allow_unversioned: bool = False,
) -> tuple[list[Observation], list[Stage], dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    default_schema = "1.0" if allow_unversioned else None
    if doc.get("schema_version", default_schema) != "1.0":
        raise ValueError("unsupported topology manifest version")
    observations = []
    pairs = {}
    sample_ids = set()
    for row in doc["observations"]:
        pair = Pair(row["pair_id"], row["collection"], row["split"])
        observation = Observation(row["id"], pair, row["region"])
        if any(not isinstance(s, str) or not s for s in (observation.id, pair.id, pair.collection)):
            raise ValueError("observation, image-pair and collection IDs must be nonempty strings")
        if pair.split not in ("development", "check") or observation.region not in REGIONS:
            raise ValueError(f"invalid split or mask region for {observation.id}")
        if pair != pairs.setdefault(pair.id, pair):
            raise ValueError(f"split or collection changed within pair {pair.id}")
        if observation.id in sample_ids:
            raise ValueError(f"duplicate activation slot {observation.id}")
        sample_ids.add(observation.id)
        observations.append(observation)
    if not observations:
        raise ValueError("topology manifest requires matched observations")

    stages = []
    names = set()
    for row in doc["stages"]:
        name = row["name"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("topology manifest requires unique nonempty stage names")
        names.add(name)
        site = (path.parent / row["path"]).resolve(strict=True)
        if not site.is_relative_to(path.parent) or site.suffix != ".npz":
            raise ValueError(f"activation artifact must be an NPZ within manifest directory: {site}")
        stages.append(Stage(name, site, row.get("module_path"), row.get("output_index")))
    if not stages:
        raise ValueError("topology manifest has no measured stages")
    return observations, stages, doc


def read_stage(
    stage: Stage, observations: list[Observation], *, allow_mixed_widths: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    expected_ids = [observation.id for observation in observations]
    with np.load(stage.path, allow_pickle=False) as data:
        for key in ("x_ids", "y_ids"):
            ids = data[key]
            if ids.ndim != 1 or ids.dtype.kind != "U" or ids.tolist() != expected_ids:
                raise ValueError(f"{stage.name} {key} differ from the ordered shared observation IDs")
        x, y = data["x"], data["y"]
    if (any(array.ndim != 2 or len(array) != len(observations) or not array.shape[1]
            for array in (x, y)) or (not allow_mixed_widths and x.shape[1] != y.shape[1])):
        raise ValueError(f"{stage.name} has invalid row alignment or channel dimensions")
    if any(array.dtype.kind != "f" or not np.isfinite(array).all() for array in (x, y)):
        raise ValueError(f"{stage.name} contains nonfinite or nonfloating activations")
    return x, y


def pair_means(x, y, observations: list[Observation]) -> dict[str, tuple]:
    groups = {region: defaultdict(list) for region in REGIONS}
    for index, observation in enumerate(observations):
        groups[observation.region][observation.pair].append(index)
    out = {}
    for region, members in groups.items():
        pairs = sorted(members, key=lambda pair: pair.id)
        indices = [members[pair] for pair in pairs]
        if pairs:
            out[region] = (
                np.stack([x[slots].mean(axis=0, dtype=np.float64) for slots in indices]),
                np.stack([y[slots].mean(axis=0, dtype=np.float64) for slots in indices]),
                pairs,
                np.array([len(slots) for slots in indices]),
            )
    return out


def centered_gram(x: np.ndarray) -> np.ndarray | None:
    z = x - x.mean(axis=0)
    gram = z @ z.T
    norm = np.linalg.norm(gram)
    return gram / norm if norm else None


def linear_cka(x: np.ndarray, y: np.ndarray) -> float | None:
    # With two images the centered Gram matrices are rank one and linearly
    # aligned for any nonconstant X and Y. Do not report the trivial unity.
    if len(x) < 3:
        return None
    g_x, g_y = centered_gram(x), centered_gram(y)
    return gram_cka(g_x, g_y) if g_x is not None and g_y is not None else None


def gram_cka(g_x: np.ndarray, g_y: np.ndarray) -> float:
    return float(np.clip(np.sum(g_x * g_y), 0.0, 1.0))


def spectral_summary(x: np.ndarray) -> dict:
    centered = x - x.mean(axis=0)
    values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    power = np.square(values)
    total = power.sum()
    if total == 0:
        return {"rank": 0, "max_rank": min(len(x) - 1, x.shape[1]),
                "effective_rank": 0.0, "participation_ratio": 0.0, "first_pc_share": None}
    p = power[power > 0] / total
    tolerance = values[0] * max(x.shape) * np.finfo(np.float64).eps
    return {
        "rank": int(np.sum(values > tolerance)),
        "max_rank": min(len(x) - 1, x.shape[1]),
        "effective_rank": float(np.exp(-np.sum(p * np.log(p)))),
        "participation_ratio": float(1 / np.sum(p * p)),
        "first_pc_share": float(p[0]),
    }


def distances_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    ranks_x, ranks_y = rankdata(pdist(x)), rankdata(pdist(y))
    ranks_x -= ranks_x.mean()
    ranks_y -= ranks_y.mean()
    denom = np.linalg.norm(ranks_x) * np.linalg.norm(ranks_y)
    return float(np.clip(ranks_x @ ranks_y / denom, -1.0, 1.0)) if denom else None


def pairing_permutations(pairs: list[Pair], seed: int, max_draws: int) -> list[np.ndarray]:
    groups = defaultdict(list)
    for i, pair in enumerate(pairs):
        groups[pair.collection, pair.split].append(i)
    strata = list(groups.values())
    count = math.prod(math.factorial(len(group)) for group in strata)
    if count == 1:
        return []
    identity = tuple(range(len(pairs)))
    out = set()
    if count - 1 <= max_draws:
        for combination in product(*(permutations(group) for group in strata)):
            arrangement = list(identity)
            for indices, shuffled in zip(strata, combination):
                for i, j in zip(indices, shuffled):
                    arrangement[i] = j
            out.add(tuple(arrangement))
    else:
        rng = np.random.default_rng(seed)
        # Sample unique alternatives while holding fixed the crossed strata.
        for _ in range(max_draws * 20):
            arrangement = np.arange(len(pairs))
            for group in strata:
                arrangement[group] = rng.permutation(group)
            if tuple(arrangement) != identity:
                out.add(tuple(arrangement))
            if len(out) == max_draws:
                break
    out.discard(identity)
    return [np.array(indices, dtype=int) for indices in sorted(out)]


def cka_reference(x, y, pairs: list[Pair], seed: int, draws: int) -> dict:
    if len(x) < 3:
        return {"matched": None, "permutation": None}
    g_x, g_y = centered_gram(x), centered_gram(y)
    if g_x is None or g_y is None:
        return {"matched": None, "permutation": None}
    observed = gram_cka(g_x, g_y)
    reorderings = pairing_permutations(pairs, seed, draws)
    if not reorderings:
        return {"matched": observed, "permutation": None}
    values = [gram_cka(g_x, g_y[np.ix_(indices, indices)]) for indices in reorderings]
    low, median, high = np.quantile(values, [0.1, 0.5, 0.9])
    return {
        "matched": observed,
        "permutation": {
            "shuffled": "edited IDs within collection × split",
            "n_alternatives": len(values),
            "q10": float(low),
            "median": float(median),
            "q90": float(high),
            "matched_minus_median": float(observed - median),
            "fraction_at_least_matched": float(np.mean(np.array(values) >= observed - 1e-12)),
        },
    }


def summarize_rtd(x, y, ids: list[str], evidence_id: str, *, metal: bool = False) -> dict:
    if len(ids) < 2:
        return {"status": "insufficient_n", "score": None, "directions": []}
    result = compare_representations(
        x, y, ids, ids, RTDConfig(backend="cpu", persistence_backend="metal" if metal else "cpu"),
        evidence_ids=[evidence_id],
    )
    draw = result["draws"][0]
    directions = [
        {key: direction[key] for key in ("from", "to", "score", "barcodes")}
        for direction in draw.get("directions", [])
    ]
    return {
        "status": result["status"], "score": result["score"], "directions": directions,
        "normalization_scales": draw["scales"], "persistence_backend": result["backends"]["persistence"],
        "reason": result["reason"],
    }


def absolute_homology(x: np.ndarray) -> dict:
    distances = cpu_distances(x) if len(x) >= 2 else np.zeros((1, 1))
    scale = float(np.quantile(distances, 0.9))
    if scale == 0:
        return {"status": "degenerate_scale", "quantile": scale}
    diagrams = flag_diagrams(distances / scale)
    return {"status": "passed", "quantile": scale, "barcodes": diagrams}


def cohort_masks(pairs: list[Pair]) -> dict[str, np.ndarray]:
    masks = {"all": np.ones(len(pairs), dtype=bool)}
    for split in ("development", "check"):
        masks[split] = np.array([pair.split == split for pair in pairs])
    for collection in sorted({pair.collection for pair in pairs}):
        masks[f"collection:{collection}"] = np.array([pair.collection == collection for pair in pairs])
        for split in ("development", "check"):
            masks[f"collection:{collection}/{split}"] = masks[f"collection:{collection}"] & masks[split]
    return masks


def cohort_metrics(x, y, pairs, slots, evidence_id, seed, permutations_count, *, full=False, verify=False):
    ids = [pair.id for pair in pairs]
    rtd = summarize_rtd(x, y, ids, evidence_id)
    shift = np.linalg.norm(y - x, axis=1) / math.sqrt(x.shape[1])
    centered_clean = x - x.mean(axis=0)
    amplitude_scale = float(np.sqrt(np.mean(centered_clean * centered_clean)))
    result = {
        "n_pairs": len(pairs), "pair_ids": ids,
        "slots_per_pair": {pair.id: int(count) for pair, count in zip(pairs, slots)},
        "rtd": rtd,
        "cka": cka_reference(x, y, pairs, seed, permutations_count),
        "distance_spearman": distances_spearman(x, y),
        "spectral": {"authentic": spectral_summary(x), "edited": spectral_summary(y)},
        "amplitude": {
            "authentic_rms": float(np.sqrt(np.mean(x * x))),
            "edited_rms": float(np.sqrt(np.mean(y * y))),
            "authentic_centered_rms": amplitude_scale,
            "median_paired_displacement_rms": float(np.median(shift)),
            "median_displacement_over_authentic_centered_rms":
                float(np.median(shift) / amplitude_scale) if amplitude_scale else None,
        },
    }
    if full:
        result["independent_rips"] = {"authentic": absolute_homology(x), "edited": absolute_homology(y)}
        result["leave_one_pair_out"] = leave_one_out(x, y, ids, evidence_id, rtd["score"])
    if verify:
        metal = summarize_rtd(x, y, ids, evidence_id, metal=True)
        if (rtd["status"], rtd["score"], rtd["directions"]) != (
            metal["status"], metal["score"], metal["directions"]
        ):
            raise RuntimeError("Metal and CPU RTD disagree on ordered matched representations")
        result["metal_parity"] = {
            "reference": "ripser.py_cpu_f2", "metal": metal["persistence_backend"],
            "status": "exact" if rtd["status"] == "passed" else "no_score",
        }
    return result


def leave_one_out(x, y, ids: list[str], evidence_id: str, observed: float | None) -> dict | None:
    if observed is None or len(ids) < 4:
        return None
    scores = {}
    ckas = []
    for i, pair in enumerate(ids):
        take = np.arange(len(ids)) != i
        rank = summarize_rtd(x[take], y[take], [p for p in ids if p != pair], evidence_id)["score"]
        if rank is not None:
            scores[pair] = rank
        cka = linear_cka(x[take], y[take])
        if cka is not None:
            ckas.append(cka)
    farthest = max(scores, key=lambda key: abs(scores[key] - observed)) if scores else None
    return {
        "rtd_valid_draws": len(scores),
        "rtd_by_omitted_pair": scores,
        "rtd_minmax": [min(scores.values()), max(scores.values())] if scores else None,
        "cka_minmax": [min(ckas), max(ckas)] if ckas else None,
        "largest_rtd_change_pair": farthest,
        "largest_absolute_rtd_change": abs(scores[farthest] - observed) if farthest is not None else None,
    }


def heldout_pca(x, y, pairs, masks, evidence_id) -> dict | None:
    development, check = masks["development"], masks["check"]
    if min(np.count_nonzero(development), np.count_nonzero(check)) < 4:
        return None
    train = np.concatenate((x[development], y[development]), axis=0)
    center = train.mean(axis=0)
    _, singular, basis = np.linalg.svd(train - center, full_matrices=False)
    width = int(np.sum(singular > singular[0] * max(train.shape) * np.finfo(np.float64).eps))
    ids = [pair.id for pair, selected in zip(pairs, check) if selected]
    orig, edit = x[check] - center, y[check] - center
    results = []
    for size in PCA_WIDTHS:
        if size > width:
            continue
        dx, dy = orig @ basis[:size].T, edit @ basis[:size].T
        rows = {
            "components": size,
            "authentic_retained_energy": float(np.sum(dx * dx) / np.sum(orig * orig))
                if np.any(orig) else None,
            "edited_retained_energy": float(np.sum(dy * dy) / np.sum(edit * edit))
                if np.any(edit) else None,
            "authentic_vs_projected_cka": linear_cka(orig, dx),
            "edited_vs_projected_cka": linear_cka(edit, dy),
            "projected_pair_cka": linear_cka(dx, dy),
            "projected_pair_rtd": summarize_rtd(dx, dy, ids, evidence_id)["score"],
        }
        results.append(rows)
    return {
        "fit": "joint authentic+edited development PCA, without check data",
        "development_pairs": [pair.id for pair, selected in zip(pairs, development) if selected],
        "check_pairs": ids,
        "measured_development_rank": width,
        "retained_energy_center": "development mean",
        "dimensions": results,
    }


def analyze(manifest: Path, *, verify_metal: bool, seed: int, n_alternatives: int) -> dict:
    started = perf_counter()
    manifest = manifest.resolve(strict=True)
    observations, stages, doc = read_manifest(manifest)
    output = []
    for stage in stages:
        x, y = read_stage(stage, observations)
        digest = sha256(stage.path)
        evidence_id = f"activation-stage-sha256:{digest}"
        regions = {}
        for region, (mx, my, pairs, slots) in pair_means(x, y, observations).items():
            masks = cohort_masks(pairs)
            cohorts = {}
            for name, mask in masks.items():
                selected = [pair for i, pair in enumerate(pairs) if mask[i]]
                if selected:
                    cohorts[name] = cohort_metrics(
                        mx[mask], my[mask], selected, slots[mask], evidence_id, seed, n_alternatives,
                        full=name == "all", verify=verify_metal and name == "all",
                    )
            regions[region] = {
                "cohorts": cohorts,
                "heldout_pca": heldout_pca(mx, my, pairs, masks, evidence_id),
            }

        contrast = {}
        leave_one_out_contrast = None
        if all(region in regions for region in REGIONS):
            roi, outside = (regions[name]["cohorts"] for name in REGIONS)
            for name in roi:
                a, b = roi[name], outside.get(name)
                if b is not None and a["pair_ids"] == b["pair_ids"]:
                    scores = [obj["rtd"]["score"] for obj in (a, b)]
                    contrast[name] = (
                        scores[0] - scores[1] if all(score is not None for score in scores) else None
                    )
            if "all" in contrast:
                matched_leave_one_out = [region["all"]["leave_one_pair_out"] for region in (roi, outside)]
                if all(item is not None for item in matched_leave_one_out):
                    a, b = (item["rtd_by_omitted_pair"] for item in matched_leave_one_out)
                    changes = [a[pair] - b[pair] for pair in a if pair in b]
                    if changes:
                        leave_one_out_contrast = {
                            "matched_omissions": len(changes),
                            "roi_minus_outside_minmax": [min(changes), max(changes)],
                            "positive": sum(value > 0 for value in changes),
                        }
        output.append({
            "name": stage.name, "module_path": stage.module_path, "output_index": stage.output_index,
            "channels": x.shape[1], "activation_path": str(stage.path.relative_to(manifest.parent)),
            "activation_sha256": digest, "regions": regions,
            "rtd_roi_minus_outside_same_pairs": contrast,
            "rtd_leave_one_pair_out_roi_minus_outside": leave_one_out_contrast,
        })

    return {
        "schema_version": "1.0",
        "scope": doc.get("scope", "original TruFor observed local activation slots"),
        "manifest_sha256": sha256(manifest),
        "manifest_file": manifest.name,
        "sampling_unit": "one image pair per region; average of aligned activation slots within the pair",
        "permutation_seed": seed,
        "maximum_permutation_alternatives": n_alternatives,
        "methods": {
            "rtd": "published cone, directed finite H1 lifetime sums and half-sum, separate q=.9 distance normalization",
            "cka": "linear CKA on centered paired Gram matrices",
            "permutation_reference": "distinct nonidentity edited permutations within collection × split",
            "distances": "Spearman rank correlation of paired Euclidean distances",
            "spectrum": "centered singular spectrum, entropy effective rank and participation ratio",
            "amplitude": "RMS activations and paired RMS displacement",
            "rips": "independent CPU Ripser H0/H1 on group Euclidean distances normalized by q=.9",
            "influence": "leave-one-image-pair-out extrema and influence, contextual sensitivity only",
            "pca": "development-fitted activation projection evaluated on held-out image pairs",
        },
        "limitations": [
            "Stage and mask comparisons are descriptive and conditioned on this selected image-pair cohort.",
            "Several slots can map to one native site on a coarse feature map. The unit stays the image pair.",
            "Outside denotes sites outside the registered mask. Inference context can mix inside and outside.",
            "Separate distance normalizers remove global scale changes from RTD. Amplitude metrics keep them visible.",
            "Centered ranks are sample-limited. Held-out PCA estimates geometric retention under projection.",
            "The topology and geometry metrics do not measure localization accuracy or deployed compression.",
        ],
        "stages": output,
        "seconds": perf_counter() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-metal", action="store_true")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--permutations", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.permutations <= 1024:
        parser.error("--permutations must be between 1 and 1024")
    result = analyze(args.manifest, verify_metal=args.verify_metal,
                     seed=args.seed, n_alternatives=args.permutations)
    rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
