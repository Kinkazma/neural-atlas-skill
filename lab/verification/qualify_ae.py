"""Check RTD-AE values and ordinary gradients with an independent float64 oracle."""

from dataclasses import replace
import json
import math

import numpy as np
import torch

from .oracles import GPU_SOURCES, barcode, cross_matrix, distances, paired_control, source_fingerprints


def oracle_loss(left, right, definition, quantile, card=None, power=1, filtration="minimum"):
    values = []
    d, e = distances(left, quantile), distances(right, quantile)
    for first, second in ((d, e), (e, d)):
        matrices = []
        if filtration != "maximum":
            matrices.append(cross_matrix(first, second, definition))
        if filtration != "minimum":
            cross = np.maximum(first, second)
            n = len(d)
            if definition == "triangular":
                cross[np.tril_indices(n, -1)] = np.inf
            bottom = first if definition == "triangular" else second
            matrices.append(np.block([[np.zeros((n, n)), cross.T], [cross, bottom]]))
        for matrix in matrices:
            lifetimes = sorted((death - birth for birth, death in barcode(matrix)["1"]), reverse=True)
            kept = lifetimes if card is None else lifetimes[:card]
            values.append(math.fsum(length ** power for length in kept))
    return math.fsum(values) / 2


def central_differences(function, points, step):
    slopes = np.zeros_like(points)
    for index in np.ndindex(points.shape):
        left, right = points.copy(), points.copy()
        left[index] -= step
        right[index] += step
        slopes[index] = (function(right) - function(left)) / (2 * step)
    return slopes


def evaluate(x, y, ids, config, device, dtype):
    from rtdae.topology import rtd_ae_loss

    reference = torch.tensor(x, device=device, dtype=dtype, requires_grad=True)
    latent = torch.tensor(y, device=device, dtype=dtype, requires_grad=True)
    loss, metadata = rtd_ae_loss(reference, latent, ids, ids, config)
    loss.backward()
    if loss.device.type != device or latent.grad is None or latent.grad.device.type != device:
        raise AssertionError("Loss and gradient must remain on the requested tensor device")
    if reference.grad is not None:
        raise AssertionError("A frozen teacher unexpectedly received a gradient")
    if not torch.isfinite(latent.grad).all() or not torch.isfinite(loss):
        raise AssertionError("Nonfinite loss or latent gradient")
    return float(loss.detach().cpu()), latent.grad.detach().cpu().numpy(), metadata


def ordinary_checks():
    from rtdae.topology import AELossConfig, rtd_ae_loss

    x, y, ids = paired_control()
    results = []
    for definition, quantile, card, power, filtration in (
        ("dense", None, None, 1, "minimum"), ("dense", .9, None, 1, "minimum"),
        ("dense", None, 1, 1, "minimum"), ("triangular", None, None, 1, "minimum"),
        ("triangular", .9, None, 1, "minimum"), ("dense", None, None, 2, "minimum"),
        ("dense", None, None, 1, "maximum"), ("triangular", None, None, 1, "minmax"),
    ):
        construction = "repository-dense" if definition == "dense" else "paper-triangular"
        config = AELossConfig(
            gradient="ordinary", filtration=filtration, construction=construction, quantile=quantile,
            card=card, p=power, generators="cpu",
        )
        def expected(values):
            return oracle_loss(x, values, definition, quantile, card, power, filtration)
        exact = expected(y)
        numerical = central_differences(expected, y, 1e-5)
        confirmation = central_differences(expected, y, 4e-6)
        stable = float(np.max(np.abs(numerical - confirmation)))
        if stable > 2e-7:
            raise AssertionError(f"Invalid gradient fixture: oracle unstable across step sizes ({stable})")
        cpu, gradient, metadata = evaluate(x, y, ids, config, "cpu", torch.float64)
        np.testing.assert_allclose(gradient, confirmation, rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(cpu, exact, rtol=1e-7, atol=1e-8)
        gpu, gradient_gpu, gpu_metadata = evaluate(x, y, ids, config, "mps", torch.float32)
        np.testing.assert_allclose(gradient_gpu, confirmation, rtol=3e-5, atol=5e-6)
        np.testing.assert_allclose(gpu, exact, rtol=5e-6, atol=3e-7)
        metal, gradient_metal, metal_metadata = evaluate(
            x, y, ids, replace(config, generators="metal"), "mps", torch.float32
        )
        for row in metal_metadata["directions"]:
            for term in row["terms"]:
                assert term["generator_engine"] == "metal"
        np.testing.assert_allclose(gradient_metal, confirmation, rtol=3e-5, atol=5e-6)
        np.testing.assert_allclose(metal, exact, rtol=5e-6, atol=3e-7)
        results.append({
            "filtration": filtration, "construction": construction, "quantile": quantile,
            "card": card, "p": power,
            "oracle_loss": exact, "cpu_loss": cpu, "mps_loss": gpu, "mps_metal_loss": metal,
            "finite_difference_step_confirmation_max": stable,
            "cpu_gradient_max_abs_error": float(np.max(np.abs(gradient - confirmation))),
            "mps_gradient_max_abs_error": float(np.max(np.abs(gradient_gpu - confirmation))),
            "mps_metal_gradient_max_abs_error": float(np.max(np.abs(gradient_metal - confirmation))),
            "cpu_generator": metadata["directions"][0]["terms"][0]["generator_engine"],
            "mps_autograd_generator": gpu_metadata["directions"][0]["terms"][0]["generator_engine"],
        })

    frozen = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    latent = torch.tensor(y, dtype=torch.float64, requires_grad=True)
    try:
        rtd_ae_loss(frozen, latent, ids, ids[::-1], config)
    except ValueError:
        ids_rejected = True
    else:
        raise AssertionError("Loss accepted mismatched paired identifiers")

    duplicates = y.copy()
    duplicates[1] = duplicates[0]
    degenerate = AELossConfig(card=None)
    tied_loss, tied_gradient, _ = evaluate(duplicates, duplicates, ids, degenerate, "cpu", torch.float64)
    if tied_loss != 0 or np.any(tied_gradient != 0):
        raise AssertionError("Identical representations with ties should yield an empty positive barcode and zero gradient")
    return {"cases": results, "mismatched_ids_rejected": ids_rejected,
            "identity_with_duplicate_points": {"loss": tied_loss, "gradient_max": float(np.max(np.abs(tied_gradient)))}}


def repository_scalar(reference, latent, metadata):
    d, e = distances(reference), distances(latent)
    chosen = []
    for direction in metadata["directions"]:
        first, second = (d, e) if direction["direction"] == "reference_to_latent" else (e, d)
        top = np.zeros_like(first)
        routed = np.block([[top, first.T], [first, e]])
        graph = cross_matrix(first, second, "dense")
        for i, j, k, l in direction["terms"][0]["critical_edges"]:
            chosen.append(abs(routed[k, l] - graph[i, j]))
    return math.fsum(chosen) / 2


def bypass_gradient(reference, latent, metadata):
    n = len(latent)
    reference_distances, latent_distances = distances(reference), distances(latent)
    expected = np.zeros_like(latent)
    for direction in metadata["directions"]:
        terms = direction["terms"][0]
        coefficients = {}
        for birth, death, in terms["objective_endpoints"]:
            if not birth < death:
                raise AssertionError("Objective endpoints do not preserve the positive ordinary barcode")
        for i, j, k, l in terms["critical_edges"]:
            for a, b, sign in ((i, j, -0.5), (k, l, 0.5)):
                key = tuple(sorted((a, b)))
                coefficients[key] = coefficients.get(key, 0) + sign
        for (a, b), derivative in coefficients.items():
            if b < n or (a < n and direction["direction"] == "reference_to_latent"):
                continue
            i, j = a % n, b % n
            length = latent_distances[i, j]
            if length == 0:
                continue
            if a >= n and derivative >= 0:
                frozen_distance = reference_distances[i, j]
                derivative *= 0.5 if length == frozen_distance else float(length < frozen_distance)
            gradient = derivative * (latent[i] - latent[j]) / length
            expected[i] += gradient
            expected[j] -= gradient
    return expected


def surrogate_checks():
    from rtdae.topology import AELossConfig

    x, y, ids = paired_control()
    standard = AELossConfig(card=None)
    ordinary, ordinary_gradient, _ = evaluate(x, y, ids, standard, "cpu", torch.float64)
    rng = np.random.default_rng(103)
    repo_x, repo_y = rng.uniform(-1, 1, (6, 2)), rng.uniform(-1, 1, (6, 3))
    ordinary_same_input, _, _ = evaluate(repo_x, repo_y, ids, standard, "cpu", torch.float64)
    repository, repo_gradient, metadata = evaluate(
        repo_x, repo_y, ids, replace(standard, gradient="repository"), "cpu", torch.float64
    )
    assert abs(repository - ordinary_same_input) > 1e-5
    repo_expected = repository_scalar(repo_x, repo_y, metadata)
    repo_fd = central_differences(lambda values: repository_scalar(repo_x, values, metadata), repo_y, 4e-6)
    np.testing.assert_allclose(repository, repo_expected, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(repo_gradient, repo_fd, atol=2e-7, rtol=2e-6)

    bypass, bypass_actual, bypass_metadata = evaluate(
        x, y, ids, replace(standard, gradient="paper-bypass"), "cpu", torch.float64
    )
    np.testing.assert_allclose(bypass, ordinary, atol=1e-8, rtol=1e-7)
    bpy_expected = bypass_gradient(x, y, bypass_metadata)
    np.testing.assert_allclose(bypass_actual, bpy_expected, atol=2e-7, rtol=2e-6)

    smoothing, smooth_gradient, _ = evaluate(
        x, y, ids, replace(standard, smooth_neighbors=2, smooth_beta=0.4), "cpu", torch.float64
    )
    distance_matrix = distances(y)
    np.fill_diagonal(distance_matrix, np.inf)
    neighbors = np.argsort(distance_matrix, axis=1, kind="stable")[:, :2]
    smooth_expected = 0.4 * ordinary_gradient + 0.6 * ordinary_gradient[neighbors].mean(axis=1)
    np.testing.assert_allclose(smoothing, ordinary, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(smooth_gradient, smooth_expected, atol=2e-7, rtol=2e-6)
    return {
        "ordinary_forward": ordinary, "repository_forward": repository,
        "ordinary_forward_on_repository_fixture": ordinary_same_input,
        "repository_fixed_bar_gradient_max_abs_error": float(np.max(np.abs(repo_gradient - repo_fd))),
        "paper_bypass_forward": bypass,
        "paper_bypass_adjoint_max_abs_error": float(np.max(np.abs(bypass_actual - bpy_expected))),
        "paper_bypass_gradient_delta_from_ordinary_max_abs": float(np.max(np.abs(bypass_actual - ordinary_gradient))),
        "smoothing_forward": smoothing,
        "smoothing_adjoint_max_abs_error": float(np.max(np.abs(smooth_gradient - smooth_expected))),
    }


def main():
    torch.set_num_threads(1)
    paths = (*GPU_SOURCES, "rtdae/topology.py", "rtd/gradient.py")
    hashes = source_fingerprints(*paths)
    report = {"ordinary_differentiable_rtd": ordinary_checks(), "surrogate_policies": surrogate_checks(),
              "source_sha256": hashes}
    assert hashes == source_fingerprints(*paths)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
