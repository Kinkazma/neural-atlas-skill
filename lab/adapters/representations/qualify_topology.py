"""Small analytic fixtures for pairing, scaling and held-out topology."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from compare_representations import analyze, cka_reference, heldout_pca, cohort_masks, Pair, pairing_permutations

WORK = Path(__file__).resolve().parent.parent / "evidence" / "topology"


class ControlledGeometryTest(unittest.TestCase):
    def test_affine_similarity_and_amplitude_change(self):
        pairs = [Pair(str(i), "synthetic", "development") for i in range(5)]
        x = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 1]], dtype=np.float32)
        y = 3 * x + np.array([4, -1], dtype=np.float32)
        with TemporaryDirectory() as temp:
            path = Path(temp)
            observations, first, second = [], [], []
            for i, pair in enumerate(pairs):
                for region in ("outside", "roi"):
                    # Replicate different numbers of slots per source pair.
                    for slot in range(1 + i % 3):
                        observations.append({
                            "id": f"{pair.id}/{region}/{slot}", "pair_id": pair.id,
                            "region": region, "collection": pair.collection, "split": pair.split,
                        })
                        first.append(x[i])
                        second.append(y[i] if region == "roi" else x[i])
            document = {
                "schema_version": "1.0",
                "scope": "synthetic qualification",
                "observations": observations,
                "stages": [{"name": "fixture", "path": "activation.npz"}],
            }
            manifest = path / "topology_manifest.json"
            manifest.write_text(json.dumps(document), encoding="utf-8")
            ids = [observation["id"] for observation in observations]
            np.savez(path / "activation.npz", x=first, y=second, x_ids=ids, y_ids=ids)
            result = analyze(manifest, verify_metal=True, seed=5, n_alternatives=10)
            stage = result["stages"][0]
            roi = stage["regions"]["roi"]["cohorts"]["all"]
            outside = stage["regions"]["outside"]["cohorts"]["all"]
            self.assertEqual(roi["n_pairs"], 5)
            self.assertEqual(list(roi["slots_per_pair"].values()), [1, 2, 3, 1, 2])
            self.assertEqual(roi["rtd"]["score"], 0)
            self.assertAlmostEqual(roi["cka"]["matched"], 1)
            self.assertAlmostEqual(roi["distance_spearman"], 1)
            self.assertGreater(roi["amplitude"]["median_paired_displacement_rms"], 0)
            self.assertEqual(outside["amplitude"]["median_paired_displacement_rms"], 0)
            self.assertEqual(roi["metal_parity"]["status"], "exact")
            np.savez(path / "activation.npz", x=first, y=second, x_ids=ids, y_ids=ids[::-1])
            with self.assertRaisesRegex(ValueError, "ordered shared observation IDs"):
                analyze(manifest, verify_metal=False, seed=5, n_alternatives=10)

    def test_permutations_keep_collection_and_split(self):
        pairs = [Pair(str(i), collection, split)
                 for i, (collection, split) in enumerate((("a", "check"), ("a", "check"),
                 ("b", "check"), ("a", "development"), ("a", "development")))]
        options = pairing_permutations(pairs, 142, 128)
        self.assertEqual(len(options), 3)
        for ordering in options:
            for before, after in zip(pairs, (pairs[i] for i in ordering)):
                self.assertEqual((before.collection, before.split), (after.collection, after.split))
        x = np.arange(10).reshape(5, 2)
        cka = cka_reference(x, x, pairs, 142, 128)
        self.assertAlmostEqual(cka["matched"], 1)
        self.assertEqual(cka["permutation"]["n_alternatives"], 3)

    def test_pca_excludes_heldout_specific_axis(self):
        x = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 10], [1, 0, -10], [1, 1, 20], [0, 1, -20],
        ], dtype=np.float64)
        y = x + np.array([0.1, 0.01, 0])
        pairs = [Pair(str(i), "fixture", "check" if i >= 4 else "development") for i in range(8)]
        result = heldout_pca(x, y, pairs, cohort_masks(pairs), "synthetic")
        self.assertEqual(result["measured_development_rank"], 2)
        self.assertEqual(result["check_pairs"], ["4", "5", "6", "7"])
        self.assertLess(result["dimensions"][0]["authentic_retained_energy"], 0.01)
        self.assertLess(result["dimensions"][0]["edited_retained_energy"], 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
