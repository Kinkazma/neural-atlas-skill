"""Small functional checks of optional neural-analysis tools."""
import argparse
import importlib.metadata as metadata
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_nnsight():
    import nnsight
    network = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.ReLU()).eval()
    batch = torch.ones(2, 3)
    original = network(batch)
    model = nnsight.NNsight(network)
    with model.trace(batch):
        read = model.output.save()
    with model.trace(batch):
        model[0].output[:] = 0
        edited = model.output.save()
    torch.testing.assert_close(read, original)
    torch.testing.assert_close(edited, torch.zeros_like(original))
    torch.testing.assert_close(network(batch), original)
    return {"observations": len(batch), "read_and_zero_verified": True}


def test_torchlens():
    import torchlens
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.ReLU()).eval()
    sample = torch.ones(2, 3)
    receipt = torchlens.trace(model, sample)
    torch.testing.assert_close(receipt[receipt.output_layers[0]].out, model(sample))
    return {"output_shape": list(model(sample).shape)}


def test_pruning():
    import torch_pruning as tp
    from torch import nn

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(1, 4, 1)
            self.branch = nn.Conv2d(4, 4, 1)
            self.output = nn.Conv2d(4, 2, 1)

        def forward(self, x):
            hidden = self.stem(x)
            return self.output(hidden + self.branch(hidden))

    model = Residual().eval()
    sample = torch.ones(1, 1, 3, 3)
    graph = tp.DependencyGraph().build_dependency(model, example_inputs=sample, verbose=False)
    group = graph.get_pruning_group(model.stem, tp.prune_conv_out_channels, idxs=[0])
    assert graph.check_pruning_group(group)
    group.prune()
    assert model.stem.out_channels == model.branch.in_channels == model.branch.out_channels == model.output.in_channels == 3
    assert model(sample).shape == (1, 2, 3, 3)
    return {"remaining_channels": 3, "residual_inference_shape": [1, 2, 3, 3]}


def test_tltorch():
    from tltorch import FactorizedTensor
    a, b, c = (torch.arange(1, n + 1).float() for n in (2, 3, 4))
    tensor = torch.einsum("i,j,k->ijk", a, b, c)
    recovered = FactorizedTensor.from_tensor(tensor, rank=1, factorization="CP").to_tensor()
    torch.testing.assert_close(recovered, tensor, rtol=1e-5, atol=1e-5)
    return {"shape": list(tensor.shape), "relative_error": (recovered - tensor).norm().div(tensor.norm()).item()}


def test_giotto():
    from gph import ripser_parallel
    from ripser import ripser
    circle = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    expected = ripser(circle, maxdim=1)["dgms"]
    out = ripser_parallel(circle, maxdim=1, n_threads=2, return_generators=True)
    for a, b in zip(out["dgms"], expected, strict=True):
        np.testing.assert_allclose(np.sort(a, axis=0), np.sort(b, axis=0))
    assert out["gens"][1][0].shape == (1, 4)
    return {"h1": out["dgms"][1].tolist(), "generator_indices_shape": [1, 4]}


def test_weights():
    from analysis.weight_topology import layer_persistence, path_bottlenecks, path_persistence

    w = np.array([[1, -.75], [.5, .25]])
    out = layer_persistence({"layer": w})["layer"]
    np.testing.assert_equal(out["finite_lifetimes"], [0, .25, .5])
    np.testing.assert_allclose(out["l2"], np.sqrt(5) / 4)
    v = np.array([[3, 1], [2, 0]])
    layers = [w, v]
    normalized = [np.abs(a - a.mean()) / a.std() for a in layers]
    scale = max(a.max() for a in normalized)
    oracle = np.array([[max(min(normalized[0][i, k], normalized[1][k, j])
                             for k in range(2)) / scale for j in range(2)] for i in range(2)])
    np.testing.assert_allclose(path_bottlenecks(layers), oracle)
    return {"expected_np": np.sqrt(5) / 4, "path_matrix_matches_explicit_enumeration": True,
            "dgp_finite_l2": path_persistence(layers)["l2"]}


def test_holonomy():
    from holonomy_lib.topology import persistence_diagrams
    rng = np.random.default_rng(451)
    t = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    cloud = np.column_stack((np.cos(t), np.sin(t))) + rng.normal(0, .01, (30, 2))
    inputs = torch.from_numpy(cloud[None]).float()
    diagrams, masks = persistence_diagrams(inputs, max_dim=1, max_radius=2.1)
    h1 = diagrams[1][0, masks[1][0]]
    lifetime = h1[:, 1] - h1[:, 0]
    assert torch.isfinite(lifetime).all()
    assert (lifetime > 0.2).sum() == 1
    return {"points": 30, "dominant_h1_lifetime": lifetime.max().item(), "reduction_backend": "python"}


TESTS = {
    "nnsight": (test_nnsight, ("nnsight",)),
    "torchlens": (test_torchlens, ("torchlens",)),
    "torch-pruning": (test_pruning, ("torch-pruning",)),
    "tensorly-torch": (test_tltorch, ("tensorly-torch", "tensorly")),
    "giotto-ph": (test_giotto, ("giotto-ph",)),
    "weight-topology": (test_weights, ()),
    "holonomy-lib": (test_holonomy, ("holonomy-lib",)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tools", nargs="+", choices=TESTS.keys())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = {"kind": "synthetic", "backend": "cpu", "results": []}
    torch.manual_seed(44)
    torch.set_num_threads(2)
    for name in args.tools:
        check, packages = TESTS[name]
        run = {"tool": name}
        try:
            run["versions"] = {p: metadata.version(p) for p in packages}
            run["metrics"] = check()
            run["status"] = "passed"
        except Exception as error:
            run["status"] = "failed"
            run["error"] = f"{type(error).__name__}: {error}"
            traceback.print_exc(limit=4)
        results["results"].append(run)
    with args.output.open("x", encoding="utf-8") as result:
        json.dump(results, result, indent=2, allow_nan=False)
        result.write("\n")
    print({r["tool"]: r["status"] for r in results["results"]})
    return 0 if all(r["status"] == "passed" for r in results["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
