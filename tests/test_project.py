"""Run from the project folder:  python -m unittest discover tests -v"""

import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai_prediction as ai  # noqa: E402
from parallel_hashing import run_parallel, split_into_chunks  # noqa: E402
from performance_metrics import compute_metrics  # noqa: E402
from serial_hashing import generate_passwords, hash_password, run_serial  # noqa: E402


class HashingTests(unittest.TestCase):
    def test_matches_hashlib(self):
        once = hashlib.sha256(b"saltsecret").digest()
        self.assertEqual(hash_password("secret", "salt"), once.hex())
        self.assertEqual(hash_password("secret", "salt", 2),
                         hashlib.sha256(once).hexdigest())

    def test_rejects_zero_rounds(self):
        with self.assertRaises(ValueError):
            hash_password("a", rounds=0)

    def test_generation_is_repeatable(self):
        self.assertEqual(generate_passwords(20), generate_passwords(20))

    def test_chunks_keep_every_item_in_order(self):
        for size in (0, 1, 7, 100):
            items = list(range(size))
            chunks = split_into_chunks(items, 8)
            self.assertEqual([x for c in chunks for x in c], items)

    def test_parallel_equals_serial(self):
        for count in (0, 1, 103):
            passwords = generate_passwords(count)
            serial, _ = run_serial(passwords, rounds=3)
            parallel, _ = run_parallel(passwords, 2, rounds=3)
            self.assertEqual(serial, parallel)


class MetricsTests(unittest.TestCase):
    def test_formulas(self):
        m = compute_metrics(1000, 4, 8.0, 2.5)
        self.assertAlmostEqual(m["speedup"], 3.2)
        self.assertAlmostEqual(m["efficiency"], 0.8)
        self.assertAlmostEqual(m["cost"], 10.0)
        self.assertAlmostEqual(m["overhead"], 2.0)
        self.assertAlmostEqual(m["parallel_throughput"], 400.0)
        self.assertEqual(m["better"], "Parallel")

    def test_rejects_zero_time(self):
        with self.assertRaises(ValueError):
            compute_metrics(10, 2, 1.0, 0)


class ModelTests(unittest.TestCase):
    """Uses made-up timing data in a temporary folder to test the code paths."""

    def write_data(self, folder, labels):
        path = Path(folder) / "data.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["operations", "rounds", "processes", "better"])
            for i, label in enumerate(labels):
                operations = 100 + i if label == "Serial" else 100_000 + i
                writer.writerow([operations, 10, 2, label])
        return path

    def test_train_and_predict(self):
        with tempfile.TemporaryDirectory() as folder:
            data = self.write_data(folder, ["Serial"] * 20 + ["Parallel"] * 20)
            model_path = Path(folder) / "model.pkl"
            bundle = ai.load_model(model_path, data)  # trains because missing
            self.assertTrue(model_path.exists())
            self.assertEqual(ai.predict(bundle, 105, 10, 2)["prediction"], "Serial")
            large = ai.predict(bundle, 100_005, 10, 2)
            self.assertEqual(large["prediction"], "Parallel")
            outside = ai.predict(bundle, 5, 10, 2)
            self.assertTrue(any("Outside" in w for w in outside["warnings"]))

    def test_one_class_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            data = self.write_data(folder, ["Serial"] * 20)
            with self.assertRaises(ValueError):
                ai.train_model(data, Path(folder) / "model.pkl")


if __name__ == "__main__":
    unittest.main()
