"""Parity and edge-case tests for actual Metal H0/H1 reduction."""

import itertools
import sys
import unittest
from unittest.mock import patch

import numpy as np

from . import RTDConfig, auxiliary_matrix, compare_representations, cpu_distances, flag_diagrams
from .metal import require_mps
from .metal_persistence import (
    DEFAULT_MEMORY_LIMIT_BYTES,
    MAX_VERTICES,
    MetalPersistenceLimitError,
    flag_persistence,
)
from .test_rtd import IRREGULAR, LINE, NEAR_TIE, REORDERED, RING, SQUARE, barcode, endpoints


def graph(n, edges=()):
    matrix = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(matrix, 0)
    for i, j, weight in edges:
        matrix[i, j] = matrix[j, i] = weight
    return matrix


def completed_bipartite(b):
    matrix = np.ones((2 * b, 2 * b), dtype=np.float32)
    np.fill_diagonal(matrix, 0)
    for i, j in itertools.product(range(b), range(b, 2 * b)):
        matrix[i, j] = matrix[j, i] = 0
    return matrix


@unittest.skipUnless(sys.platform == "darwin", "Apple Metal required")
class MetalPersistenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            require_mps()
        except (ImportError, RuntimeError) as exc:
            raise unittest.SkipTest(str(exc))

    def verify(self, matrix, *, use_oracle=False):
        result = flag_persistence(matrix)
        self.assertEqual(result["barcodes"], flag_diagrams(matrix))
        if use_oracle:
            self.assertEqual(result["barcodes"], endpoints(barcode(matrix.astype(np.float32))))
        expected = [interval for interval in result["barcodes"]["1"] if interval[1] is not None]
        pairs = result["generators"]["1"]
        self.assertEqual(len(pairs), len(expected))
        for (i, j, k, l), (birth, death) in zip(pairs, expected):
            self.assertLess(i, j)
            self.assertLess(k, l)
            self.assertEqual([float(np.float32(matrix[i, j])), float(np.float32(matrix[k, l]))], [birth, death])
        stats = result["statistics"]
        self.assertEqual(stats["device"], "mps")
        self.assertEqual(stats["computed_filtration"], "complete")
        self.assertLessEqual(stats["workspace_bytes"], DEFAULT_MEMORY_LIMIT_BYTES)
        return result

    def test_edge_cases_and_essential_cycles(self):
        isolated = self.verify(graph(6), use_oracle=True)
        self.assertEqual(isolated["barcodes"], {"0": [[0, None]] * 6, "1": []})
        self.assertFalse(isolated["statistics"]["gpu_stages_executed"])
        ring = [(i, (i + 1) % 4, 0.) for i in range(4)]
        missing = self.verify(graph(5, ring), use_oracle=True)
        self.assertEqual(missing["barcodes"], {"0": [[0, None], [0, None]], "1": [[0, None]]})
        # Add a triangular collar to each cycle edge. Its essential class now
        # has a candidate pivot participating in triangles at later weights.
        collar = [(i, i + 4, 2.) for i in range(4)] + [((i + 1) % 4, i + 4, 2.) for i in range(4)]
        attached = self.verify(graph(8, ring + collar), use_oracle=True)
        self.assertEqual(attached["barcodes"]["1"], [[0, None]])
        self.assertEqual(attached["statistics"]["unfillable_cycle_edges"], 0)
        self.assertGreater(attached["statistics"]["residual_edge_candidates"], 0)

    def test_ties_and_near_ties_across_dimensions(self):
        small_gap = np.nextafter(np.float32(1), np.float32(2))
        square_edges = [(i, (i + 1) % 4, 1.) for i in range(4)]
        tied_square = self.verify(graph(4, square_edges + [(0, 2, small_gap)]), use_oracle=True)
        self.assertEqual(tied_square["barcodes"]["1"], [[1., float(small_gap)]])
        duplicate = completed_bipartite(5)
        first = self.verify(duplicate, use_oracle=True)
        second = self.verify(duplicate, use_oracle=True)
        self.assertEqual(first["barcodes"]["1"], [[0., 1.]] * 16)
        self.assertEqual(first["generators"], second["generators"])

    def test_multiword_dense_and_workspace_guard(self):
        matrix = completed_bipartite(30)
        result = self.verify(matrix)
        self.assertEqual(result["barcodes"]["1"], [[0., 1.]] * (29**2))
        stats = result["statistics"]
        self.assertGreater(stats["projected_words_per_row"], 25)
        self.assertGreater(stats["residual_pairs"], 32)
        with self.assertRaisesRegex(MetalPersistenceLimitError, "workspace"):
            flag_persistence(matrix, memory_limit_bytes=128)
        with self.assertRaisesRegex(MetalPersistenceLimitError, "workspace"):
            flag_persistence(matrix, memory_limit_bytes=stats["workspace_bytes"] - 1)
        rerun = flag_persistence(matrix, memory_limit_bytes=stats["workspace_bytes"])
        self.assertEqual(result["barcodes"], rerun["barcodes"])

    def test_residual_column_xors(self):
        first = cpu_distances(RING * [3, .2])
        second = cpu_distances(RING)
        result = self.verify(auxiliary_matrix(first, second, "paper"), use_oracle=True)
        self.assertGreater(result["statistics"]["column_xors"], 0)

    def test_sparse_1024_vertices_avoid_dense_cycle_storage(self):
        n = MAX_VERTICES
        # A 1024-vertex cycle plus 32 isolated triangular chords leaves most
        # edges outside triangle boundaries. Expansion stays sparse.
        edges = [(i, (i + 1) % n, float(i % 5)) for i in range(n)]
        edges += [(i, i + 2, 6.) for i in range(0, 96, 3)]
        result = self.verify(graph(n, edges))
        self.assertEqual(result["barcodes"]["1"], [[4., None]])
        self.assertLess(result["statistics"]["workspace_bytes"], 6 * 1024**2)
        self.assertLess(result["statistics"]["expansion_rows"], 64)

    def test_random_flag_graphs(self):
        rng = np.random.default_rng(725)
        for size in (3, 6, 10, 17, 27, 43):
            for density in (.18, .5, .92, 1.0):
                rows, cols = np.triu_indices(size, 1)
                lower = rng.choice([0., 0., 1., 1.5, 2., 3., 4.], len(rows))
                include = rng.random(len(rows)) < density
                matrix = graph(size)
                matrix[rows[include], cols[include]] = lower[include]
                matrix[cols[include], rows[include]] = lower[include]
                self.verify(matrix, use_oracle=size <= 20)

    def test_r_cross_matrices_and_no_cpu_reduction_fallback(self):
        rng = np.random.default_rng(140)
        sample = rng.normal(size=(30, 19))
        for first, second in (
            (SQUARE, LINE), (IRREGULAR, REORDERED), (SQUARE, NEAR_TIE),
            (sample, sample[:, ::2] * 2 + rng.normal(size=(30, 10))),
        ):
            ids = [f"sample-{i}" for i in range(len(first))]
            for mode in ("paper", "triangular", "legacy_repository"):
                matrix = auxiliary_matrix(cpu_distances(first), cpu_distances(second), mode)
                self.verify(matrix, use_oracle=len(matrix) <= 20)
                rtd_cpu = compare_representations(
                    first, second, ids, ids, RTDConfig(definition=mode), evidence_ids=["rtd-metal-tests"],
                )
                with patch("rtd.flag_diagrams", side_effect=AssertionError("CPU reducer reached")):
                    gpu = compare_representations(
                        first, second, ids, ids, RTDConfig(definition=mode, persistence_backend="metal"),
                        evidence_ids=["rtd-metal-tests"],
                    )
                self.assertEqual(gpu["status"], "passed")
                self.assertEqual(gpu["score"], rtd_cpu["score"])
                self.assertEqual(gpu["backends"]["persistence"], "sherloq_metal_gpu_f2")
                for actual, reference in zip(gpu["draws"][0]["directions"], rtd_cpu["draws"][0]["directions"]):
                    self.assertEqual(actual["barcodes"], reference["barcodes"])
                    self.assertEqual(actual["persistence_statistics"]["device"], "mps")
                    self.assertIn("1", actual["critical_edges"])

    def test_tile_normalization_preserves_filtration_pair_order(self):
        rng = np.random.default_rng(116)
        weights = np.triu(rng.integers(0, 7, size=(20, 20)), k=1)
        matrix = weights + weights.T
        whole = self.verify(matrix, use_oracle=True)
        with patch("rtd.metal_persistence.CANDIDATE_TILE", 6 * len(matrix)):
            tiled = self.verify(matrix, use_oracle=True)
        self.assertGreater(tiled["statistics"]["screened_tiles"], 1)
        self.assertEqual(tiled["barcodes"], whole["barcodes"])
        self.assertEqual(tiled["generators"], whole["generators"])

    def test_oversized_rtd_validates_before_distance_work(self):
        ids = tuple(map(str, range(512)))
        with patch("rtd._real_matrix", side_effect=AssertionError("input allocation reached")):
            with self.assertRaisesRegex(ValueError, "Set sample_size <= 511"):
                compare_representations(
                    None, None, ids, ids, RTDConfig(persistence_backend="metal"),
                    evidence_ids=["rtd-metal-tests"],
                )

    def test_input_errors(self):
        for malformed in (
            graph(MAX_VERTICES + 1), np.zeros((2, 3)), np.zeros((0, 0)),
            [[0, 1], [2, 0]], [[0, np.nan], [np.nan, 0]],
            [[0, -np.inf], [-np.inf, 0]], [[1, 2], [2, 0]], [[0, 1e300], [1e300, 0]],
        ):
            with self.assertRaises(ValueError):
                flag_persistence(malformed)
        with self.assertRaises(ValueError):
            flag_persistence(graph(3), memory_limit_bytes=0)


if __name__ == "__main__":
    unittest.main()
