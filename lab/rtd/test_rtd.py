"""Independently compare RTD against the pack's finite-graph F2 oracle."""

import importlib.util
from itertools import permutations
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import (
    DEFINITIONS,
    RTDConfig,
    auxiliary_matrix,
    compare_representations,
    cpu_distances,
    flag_diagrams,
)

SKILL = Path(__file__).resolve().parents[2] / ".agents/skills/neural-atlas"
spec = importlib.util.spec_from_file_location(
    "small_graph_oracle", SKILL / "scripts" / "small_graph_oracle.py"
)
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
schema = json.loads((SKILL / "assets" / "rtd-result.schema.json").read_text())

SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
LINE = np.array([[0], [1], [2], [3]], dtype=float)
IRREGULAR = np.array([[0.1, 0.0], [1.0, 0.2], [0.7, 1.4], [-0.2, 0.9]])
REORDERED = IRREGULAR[[0, 2, 3, 1]]
CLUSTERS = np.array([[0,0], [.03,-.02], [.04,.02], [1,1], [1.03,1.02], [1.04,.99]])
ANGLES = np.array([0, .7, 1.5, 2.4, 3.2, 4.1, 5.3])
RING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
NEAR_TIE = SQUARE.copy()
NEAR_TIE[2, 0] += 3e-7
TRANSLATED = 2**26 + SQUARE * 1e-3


def run_pair(x, y, *, ids=None, **config):
    ids = [str(i) for i in range(len(x))] if ids is None else ids
    result = compare_representations(x, y, ids, ids, RTDConfig(**config), evidence_ids=["fixture"])
    Draft202012Validator(schema).validate(result)
    return result


def barcode(matrix):
    return oracle.persistent_flag_homology(matrix.tolist())["diagrams"]


def endpoints(oracle_bars):
    return {
        dimension: [[bar["birth"], bar["death"]] for bar in bars]
        for dimension, bars in oracle_bars.items()
    }


class RtdTest(unittest.TestCase):
    def assert_barcodes(self, first, second, tolerance=0.0):
        for dim in ("0", "1"):
            essential1 = sorted(b for b, d in first[dim] if d is None)
            essential2 = sorted(b for b, d in second[dim] if d is None)
            self.assertEqual(len(essential1), len(essential2))
            np.testing.assert_allclose(essential1, essential2, atol=tolerance, rtol=0)
            finite1 = np.array([(b, d) for b, d in first[dim] if d is not None]).reshape(-1, 2)
            finite2 = np.array([(b, d) for b, d in second[dim] if d is not None]).reshape(-1, 2)
            self.assertEqual(len(finite1), len(finite2))
            costs = np.max(np.abs(finite1[:, None, :] - finite2[None, :, :]), axis=2)
            i, j = linear_sum_assignment(costs > tolerance)
            self.assertFalse(np.any(costs[i, j] > tolerance))

    def test_definition_matches_explicit_graph_and_f2(self):
        rng = np.random.default_rng(56)
        named = [
            (SQUARE, LINE), (SQUARE, NEAR_TIE), (IRREGULAR, REORDERED),
            (SQUARE, np.zeros((4, 1))), (SQUARE, SQUARE[[1, 1, 3, 2]]),
            (CLUSTERS, CLUSTERS * [4, .3]), (RING, RING * [.9, 2]),
        ]
        for n in (4, 6, 8):
            named.extend((rng.normal(size=(n, 4)), rng.normal(size=(n, 3))) for _ in range(6))
        for x, y in named:
            n = len(x)
            for first, second in ((x, y), (y, x)):
                d, e = cpu_distances(first), cpu_distances(second)
                for mode in DEFINITIONS:
                    with self.subTest(n=n, mode=mode):
                        graph = auxiliary_matrix(d, e, mode)
                        expected = self.independent_graph(d, e, mode)
                        np.testing.assert_array_equal(graph, expected)
                        # Give the two independent algorithms identical
                        # float32 weights to isolate persistence precision.
                        graph32 = graph.astype(np.float32)
                        conventional = endpoints(barcode(graph32))
                        self.assert_barcodes(flag_diagrams(graph), conventional)
                        self.assertEqual(conventional["0"], [[0.0, None]])

    @staticmethod
    def independent_graph(d, e, mode):
        n = d.shape[0]
        m = 2 * n + (mode == "paper")
        graph = np.full((m, m), np.inf)
        for i in range(m):
            graph[i, i] = 0
            for j in range(i + 1, m):
                if j == 2 * n:
                    weight = 0.0 if i < n else np.inf
                elif i < n <= j:
                    included = (
                        mode == "legacy_repository"
                        or (mode == "paper" and i <= j - n)
                        or (mode == "triangular" and i >= j - n)
                    )
                    weight = d[i, j - n] if included else np.inf
                elif j < n:
                    weight = d[i, j] if mode == "paper" else 0.0
                else:
                    weight = min(d[i-n, j-n], e[i-n, j-n])
                graph[i, j] = graph[j, i] = weight
        if mode == "legacy_repository":
            graph[graph < d.mean() * 1e-6] = 0
        return graph

    def test_zero_edges_and_absent_edges(self):
        square_missing_diagonals = np.array([
            [0, 0, np.inf, 0], [0, 0, 0, np.inf], [np.inf, 0, 0, 0], [0, np.inf, 0, 0]
        ])
        self.assertEqual(flag_diagrams(square_missing_diagonals), {"0": [[0, None]], "1": [[0, None]]})
        self.assert_barcodes(
            flag_diagrams(square_missing_diagonals), endpoints(barcode(square_missing_diagonals))
        )
        no_edges = np.full((4, 4), np.inf)
        np.fill_diagonal(no_edges, 0)
        self.assertEqual(flag_diagrams(no_edges), {"0": [[0, None]] * 4, "1": []})

    def test_identity_and_isometry(self):
        rotation = np.array([[.6, -.8], [.8, .6]])
        self.assertEqual(run_pair(IRREGULAR, IRREGULAR)["score"], 0.0)
        self.assertLess(run_pair(IRREGULAR, IRREGULAR @ rotation + 1e4)["score"], 1e-6)
        self.assertEqual(run_pair(IRREGULAR, IRREGULAR * 5)["score"], 0.0)

    def test_shared_permutation_and_broken_pairing(self):
        reference = run_pair(IRREGULAR, REORDERED)
        self.assertGreater(reference["score"], 0.0)
        ids = np.array(list("abcd"))
        for perm in permutations(range(4)):
            p = list(perm)
            permuted = run_pair(IRREGULAR[p], REORDERED[p], ids=ids[p])
            for a, b in zip(reference["draws"][0]["directions"], permuted["draws"][0]["directions"]):
                self.assert_barcodes(a["barcodes"], b["barcodes"])
        with self.assertRaisesRegex(ValueError, "same order"):
            compare_representations(IRREGULAR, REORDERED, ids, ids[::-1], evidence_ids=["fixture"])

    def test_collapse_and_scales(self):
        collapsed = np.zeros((4, 1))
        result = run_pair(SQUARE, collapsed)
        self.assertEqual(result["status"], "degenerate_scale")
        self.assertIsNone(result["score"])
        raw = run_pair(SQUARE, collapsed, normalization="none")
        self.assertEqual(raw["score"], 1.5)
        self.assertEqual(raw["draws"][0]["directions"][0]["barcodes"]["1"], [[0, 1]] * 3)
        self.assertEqual(run_pair(SQUARE * 10, collapsed, normalization="none")["score"], 15)

    def test_historical_clipping_removes_a_small_but_positive_interval(self):
        x = np.array([[0], [1e-8], [1], [2]])
        y = np.zeros((4, 1))
        expected_counts = {"paper": 3, "triangular": 3, "legacy_repository": 2}
        for definition, expected in expected_counts.items():
            result = run_pair(x, y, definition=definition, normalization="none")
            bars = result["draws"][0]["directions"][0]["barcodes"]["1"]
            self.assertEqual(len(bars), expected)
            if expected == 3:
                self.assertEqual(bars[0][1], float(np.float32(1e-8)))

    def test_subsamples_reproducible(self):
        opts = {"sample_size": 4, "repetitions": 3, "seed": 276}
        first = run_pair(RING, RING * [1, 2], **opts)
        second = run_pair(RING, RING * [1, 2], **opts)
        indices1 = [d["indices"] for d in first["draws"]]
        indices2 = [d["indices"] for d in second["draws"]]
        self.assertEqual(indices1, indices2)
        self.assertEqual(first["score"], second["score"])
        self.assertTrue(all(len(set(draw)) == 4 for draw in indices1))
        self.assertEqual(first["pairing"]["coverage"], "paired_subsamples")

    def test_input_validation(self):
        for bad in (
            np.array([[0, 0], [1, 0], [np.nan, 1], [1, 1]]),
            np.array([[0, 0], [1, 0], [np.inf, 1], [1, 1]]),
            np.zeros((0,)),
            np.ones((4, 0)),
            np.ones((4, 2, 1)),
            np.ones((4, 1), dtype=complex),
            np.ones((4, 1), dtype=bool),
        ):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                run_pair(SQUARE, bad)
        with self.assertRaises(ValueError):
            run_pair(SQUARE, LINE, ids=["a", "a", "b", "c"])
        with self.assertRaises(ValueError):
            run_pair(SQUARE[:0], LINE[:0])
        with self.assertRaises(ValueError):
            run_pair(SQUARE[:1], LINE[:1])
        with self.assertRaises(ValueError):
            run_pair(SQUARE, LINE, sample_size=5)
        with self.assertRaises(ValueError):
            run_pair(SQUARE, LINE, repetitions=2)

    def test_gpu_distances_and_diagrams(self):
        from .metal import device_distances, require_mps

        try:
            torch = require_mps()
        except (ImportError, RuntimeError) as error:
            self.skipTest(str(error))
        rng = np.random.default_rng(259)
        points = rng.normal(size=(64, 127))
        for x in (TRANSLATED, points, SQUARE):
            host64 = cpu_distances(x)
            centered = torch.from_numpy((x - x[0]).astype(np.float32))
            host32 = torch.cdist(
                centered, centered, compute_mode="donot_use_mm_for_euclid_dist"
            ).numpy()
            np.testing.assert_allclose(host32, host64, rtol=3e-6, atol=1e-10)
            for custom in (False, True):
                device32 = device_distances(x, custom=custom)
                np.testing.assert_array_equal(np.diag(device32), 0)
                np.testing.assert_array_equal(device32, device32.T)
                np.testing.assert_allclose(device32, host32, rtol=3e-6, atol=1e-10)
        for backend in ("mps", "metal"):
            result = run_pair(IRREGULAR, REORDERED, backend=backend)
            cpu = run_pair(IRREGULAR, REORDERED)
            for a, b in zip(result["draws"][0]["directions"], cpu["draws"][0]["directions"]):
                self.assert_barcodes(a["barcodes"], b["barcodes"], tolerance=3e-6)
            tx = torch.tensor(IRREGULAR, device="mps", dtype=torch.float32)
            ty = torch.tensor(REORDERED, device="mps", dtype=torch.float32)
            gpu_draws = run_pair(tx, ty, backend=backend, sample_size=3, repetitions=2)
            self.assertEqual(gpu_draws["status"], "passed")

    def test_metal_apparent_pairs(self):
        from .metal import apparent_pairs, require_mps

        try:
            require_mps()
        except (ImportError, RuntimeError) as error:
            self.skipTest(str(error))
        rng = np.random.default_rng(42)
        for x, y in (
            (SQUARE, LINE), (RING, RING * [.6, 2]),
            (rng.normal(size=(7, 4)), rng.normal(size=(7, 2))),
        ):
            d = cpu_distances(x)
            e = cpu_distances(y)
            for definition in DEFINITIONS:
                matrix = auxiliary_matrix(d, e, definition).astype(np.float32)
                detail = oracle.persistent_flag_homology(matrix.tolist(), include_zero_length=True)
                zero_pairs = {
                    (tuple(bar["birth_simplex"]), tuple(bar["death_simplex"]))
                    for bar in detail["diagrams"]["1"] if bar["death"] == bar["birth"]
                }
                gpu_pairs = apparent_pairs(matrix)
                self.assertTrue(gpu_pairs)
                self.assertFalse(set(gpu_pairs) - zero_pairs)
                self.assertEqual(set(gpu_pairs), self.independent_apparent_pairs(matrix))

    def test_metal_filtration(self):
        from .metal import filtration_weights, require_mps

        try:
            require_mps()
        except (ImportError, RuntimeError) as error:
            self.skipTest(str(error))
        for x, y in ((SQUARE, NEAR_TIE), (IRREGULAR, REORDERED), (RING, RING * [.6, 2])):
            d = cpu_distances(x)
            e = cpu_distances(y)
            for first, second in ((d, e), (e, d)):
                for definition in ("paper", "triangular"):
                    metal = filtration_weights(first, second, definition)
                    cpu = auxiliary_matrix(first, second, definition).astype(np.float32)
                    np.testing.assert_array_equal(metal, cpu)
                    self.assert_barcodes(flag_diagrams(metal), flag_diagrams(cpu))

    def test_critical_edges_reconstruct_cpu_barcode(self):
        try:
            from .gradient import critical_edges
            import gph
        except ImportError as error:
            self.skipTest(str(error))
        rng = np.random.default_rng(213)
        for x, y in ((RING, RING * [.4, 2]), (SQUARE, NEAR_TIE),
                     (rng.normal(size=(8, 7)), rng.normal(size=(8, 4)))):
            for first, second in ((x, y), (y, x)):
                d = cpu_distances(first)
                e = cpu_distances(second)
                for definition in DEFINITIONS:
                    graph = auxiliary_matrix(d, e, definition)
                    bars, _ = critical_edges(graph)
                    diagrams = flag_diagrams(graph)
                    self.assert_barcodes(diagrams, {"0": diagrams["0"], "1": bars.tolist()})

    def test_gradient_finite_differences(self):
        try:
            from .gradient import differentiable_rtd
            import gph
            import torch
        except ImportError as error:
            self.skipTest(str(error))
        rng = np.random.default_rng(369)
        x = torch.tensor(rng.normal(size=(6, 3)), dtype=torch.float64, requires_grad=True)
        y = torch.tensor(rng.normal(size=(6, 2)), dtype=torch.float64, requires_grad=True)
        ids = list("abcdef")
        epsilon = 1e-6
        for quantile in (None, .9):
            for definition in ("paper", "triangular"):
                options = {"quantile": quantile, "definition": definition}
                loss, info = differentiable_rtd(x, y, ids, ids, **options)
                ref = run_pair(
                    x, y, ids=ids, normalization="none" if quantile is None else "quantile",
                    definition=definition,
                )
                self.assertAlmostEqual(loss.item(), ref["score"], places=6)
                analytical = torch.autograd.grad(loss, (x, y))
                for position, source in enumerate((x, y)):
                    numeric = np.zeros(source.shape)
                    for i, j in np.ndindex(source.shape):
                        perturbed = [x.detach().clone(), y.detach().clone()]
                        with torch.no_grad():
                            perturbed[position][i, j] += epsilon
                            upper, _ = differentiable_rtd(*perturbed, ids, ids, **options)
                            perturbed[position][i, j] -= 2 * epsilon
                            lower, _ = differentiable_rtd(*perturbed, ids, ids, **options)
                        numeric[i, j] = (upper.item() - lower.item()) / (2 * epsilon)
                    np.testing.assert_allclose(numeric, analytical[position], atol=1e-8, rtol=1e-5)
                self.assertTrue(any(d["critical_edges"] for d in info["directions"]))

    def test_mps_gradient_frozen_teacher_and_ties(self):
        from .metal import require_mps

        try:
            torch = require_mps()
            from .gradient import differentiable_rtd
            import gph
        except (ImportError, RuntimeError) as error:
            self.skipTest(str(error))
        rng = np.random.default_rng(801)
        data = [rng.normal(size=(6, 2)), rng.normal(size=(6, 4))]
        ids = list("abcdef")
        values = {}
        for device in ("cpu", "mps"):
            x, y = [
                torch.tensor(v, dtype=torch.float32, device=device, requires_grad=True)
                for v in data
            ]
            loss, _ = differentiable_rtd(x, y, ids, ids, freeze_x=True)
            loss.backward()
            self.assertIsNone(x.grad)
            self.assertTrue(bool(torch.isfinite(y.grad).all()))
            values[device] = (loss.item(), y.grad.cpu().numpy())

            square = torch.tensor(SQUARE, dtype=torch.float32, device=device, requires_grad=True)
            tied, _ = differentiable_rtd(square, square, list("abcd"), list("abcd"))
            tied.backward()
            self.assertEqual(tied.item(), 0.0)
            np.testing.assert_array_equal(square.grad.cpu().numpy(), 0.0)
        self.assertAlmostEqual(values["cpu"][0], values["mps"][0], places=6)
        np.testing.assert_allclose(values["cpu"][1], values["mps"][1], atol=1e-6, rtol=1e-5)

    @staticmethod
    def independent_apparent_pairs(matrix):
        from itertools import combinations

        n = len(matrix)
        simplices = {2: {}, 3: {}}
        for dim in simplices:
            for vertices in combinations(range(n), dim):
                w = max(matrix[i, j] for i, j in combinations(vertices, 2))
                if np.isfinite(w):
                    simplices[dim][vertices] = float(w)
        out = set()
        for edge, weight in simplices[2].items():
            candidates = [
                (t_weight, triangle)
                for triangle, t_weight in simplices[3].items()
                if set(edge).issubset(triangle)
            ]
            if not candidates:
                continue
            oldest_weight, oldest = min(candidates)
            youngest_weight, youngest = max(
                (simplices[2][face], face) for face in combinations(oldest, 2)
            )
            if weight == oldest_weight == youngest_weight and youngest == edge:
                out.add((edge, oldest))
        return out


if __name__ == "__main__":
    unittest.main()
