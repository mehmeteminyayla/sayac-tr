"""CPU-only release checks. Run with python -B -m unittest -v."""
import hashlib
import json
import unittest
from fractions import Fraction

from release.run_locked import execute
from review_mix import RELEASE, crossover, expected_score, read_test_rows


class ReleaseChecks(unittest.TestCase):
    def test_frozen_release(self):
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        manifest = RELEASE / "SHA256SUMS"
        self.assertEqual(digest(manifest),
                         "7742e27feac60e91c1be32d5ca39b34e087eba38da587b65f6b8971401058edf")
        rows = manifest.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 16)
        for line in rows:
            expected, name = line.split("  ")
            with self.subTest(name=name):
                self.assertEqual(digest(RELEASE / name), expected)

    def test_all_examples(self):
        rows = json.loads((RELEASE / "examples.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 6)
        for r in rows:
            with self.subTest(name=r["name_en"]):
                self.assertEqual(execute(r["text"], r["command"]), r["expected"])

    def test_same_readings_different_evidence(self):
        text = "Önce 9987,500 ölçüldü. Bugün 12,250 görünüyor."
        self.assertEqual(execute(text, "F12"), "KONTROL=AZALMA")
        self.assertEqual(execute(text + " 10000 sınırında tek devir oldu.", "R12"), "WH=24750")
        self.assertEqual(execute(text, "R12"), "")
        self.assertEqual(execute(text, "F12 with explanation"), "")

    def test_order_can_change_the_decision(self):
        self.assertEqual(execute("Önce 110, şimdi 120.", "F12"), "WH=10000")
        self.assertEqual(execute("Şimdi 120, önce 110.", "F21"), "WH=10000")
        self.assertEqual(execute("Şimdi 120, önce 110.", "F12"), "KONTROL=AZALMA")

    def test_measured_mix(self):
        rows = read_test_rows()
        self.assertEqual(len(rows), 6)
        for model, row in rows.items():
            with self.subTest(model=model):
                self.assertEqual(expected_score(row, Fraction(3, 10)),
                                 Fraction(int(row["ok"]), int(row["n"])))

    def test_two_model_crossover(self):
        rows = read_test_rows()
        b, n = rows["bf16"], rows["nf4"]
        self.assertEqual(crossover(b, n), Fraction(1, 8))
        for p in [Fraction(0), Fraction(1, 10), Fraction(1, 8), Fraction(3, 10), Fraction(1)]:
            self.assertEqual(expected_score(b, p) - expected_score(n, p), (8 * p - 1) / 56)

    def test_share_bounds(self):
        for bad_share in [-0.01, 1.01]:
            with self.assertRaises(ValueError):
                expected_score(read_test_rows()["nf4"], bad_share)


if __name__ == "__main__":
    unittest.main()
