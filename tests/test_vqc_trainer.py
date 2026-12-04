"""VQC trainer data governance and evaluation gates, exercised offline."""
from __future__ import annotations

import argparse
import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import train_vqc


def wine_archive(rows: dict[str, int] | None = None, header: list[str] | None = None) -> bytes:
    rows = rows or train_vqc.WINE["expected_rows"]
    rng = np.random.default_rng(5)
    header = header or train_vqc.WINE["features"] + ["quality"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for kind, count in rows.items():
            out = io.StringIO()
            writer = csv.writer(out, delimiter=";", lineterminator="\n", quoting=csv.QUOTE_ALL)
            writer.writerow(header)
            for _ in range(count):
                row = [f"{v:.4f}" for v in rng.uniform(0.1, 10.0, len(header) - 1)] + [str(int(rng.integers(3, 9)))]
                out.write(";".join(row) + "\n")
            archive.writestr(f"wine+quality/{train_vqc.WINE['members'][kind]}", out.getvalue())
    return buffer.getvalue()


class TrainerGovernanceTests(unittest.TestCase):
    def namespace(self, root: Path, **overrides) -> argparse.Namespace:
        args = train_vqc.build_parser().parse_args(["collect"])
        args.raw_dir = str(root / "raw")
        args.prepared_dir = str(root / "prepared")
        args.registry = str(Path("data/approved_datasets.json"))
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_parse_wine_archive_validates_structure(self):
        rows, counts = train_vqc.parse_wine_archive(wine_archive(), "combined")
        self.assertEqual(counts, {"red": 1599, "white": 4898})
        self.assertEqual(len(rows), 6497)
        self.assertEqual({r[-1] for r in rows}, {0.0, 1.0})
        red, _ = train_vqc.parse_wine_archive(wine_archive(), "red")
        self.assertEqual(len(red), 1599)
        with self.assertRaises(ValueError):
            train_vqc.parse_wine_archive(wine_archive({"red": 10, "white": 4898}), "combined")
        with self.assertRaises(ValueError):
            train_vqc.parse_wine_archive(wine_archive(header=["a"] * 12), "combined")
        with self.assertRaises(ValueError):
            train_vqc.parse_wine_archive(b"not a zip", "combined")

    def test_download_is_https_and_host_pinned(self):
        with self.assertRaises(ValueError):
            train_vqc.download_archive("http://archive.ics.uci.edu/x.zip", "archive.ics.uci.edu", max_bytes=10, timeout=1)
        with self.assertRaises(ValueError):
            train_vqc.download_archive("https://evil.example/x.zip", "archive.ics.uci.edu", max_bytes=10, timeout=1)

        class Redirected:
            def __enter__(self): return self
            def __exit__(self, *exc): return False
            def geturl(self): return "https://evil.example/x.zip"
            def read(self, n): return b"x"

        with patch("urllib.request.urlopen", return_value=Redirected()), self.assertRaises(ValueError):
            train_vqc.download_archive("https://archive.ics.uci.edu/x.zip", "archive.ics.uci.edu", max_bytes=10, timeout=1)

    def test_registry_collect_records_provenance_and_detects_upstream_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "wine.zip"
            archive.write_bytes(wine_archive())
            args = self.namespace(root, archive=str(archive))
            manifest = train_vqc.collect_registry(args)
            self.assertEqual(manifest["license"], "CC BY 4.0")
            self.assertEqual(manifest["subset"], "combined")
            self.assertEqual(manifest["archive_sha256"], train_vqc.sha(archive.read_bytes()))
            self.assertIn("doi.org/10.24432/C56S3T", manifest["attribution"])
            _, columns, table = train_vqc.load_raw(root / "raw")
            self.assertEqual(table.shape, (6497, 13))
            self.assertEqual(columns[-2:], ["quality", "is_white"])

            changed = root / "other.zip"
            changed.write_bytes(wine_archive() + b"\0")  # different bytes, same content
            with self.assertRaises(ValueError):
                train_vqc.collect_registry(self.namespace(root, archive=str(changed)))
            with self.assertRaises(ValueError):
                train_vqc.collect_registry(self.namespace(root, archive=str(archive), expected_sha256="0" * 64, force=True))

    def test_prepare_deduplicates_before_splitting_and_selects_on_train_only(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = rng.normal(size=(150, 5))
            label = (base[:, 0] + 0.3 * rng.normal(size=150) > 0).astype(int)
            table = np.column_stack([base, label])
            table = np.vstack([table, table[:50]])  # 50 exact duplicates
            source = root / "d.csv"
            with source.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow([f"f{i}" for i in range(5)] + ["y"])
                writer.writerows(table.tolist())
            args = self.namespace(root, source="csv", csv=str(source), label="y", source_name="synthetic-test",
                                  source_license="internal", features=[f"f{i}" for i in range(5)])
            train_vqc.collect(args)
            args.features = None
            train_vqc.prepare(args)
            manifest, split = train_vqc.load_prepared(root / "prepared")
            self.assertEqual(manifest["duplicates_removed"], 50)
            self.assertEqual(manifest["rows_unique"], 150)
            self.assertEqual(split["train"]["X"].shape[1], 4)
            seen = [set(map(tuple, split[name]["X_all"].round(9))) for name in ("train", "validation", "test")]
            self.assertFalse(seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
            self.assertEqual(manifest["selected_features"][0], "f0")  # the only informative feature

    def test_gate_requires_beating_the_prior_with_confidence(self):
        good = {"test": {"vqc": {"log_loss": 0.5, "outside_fitted_bounds_rate": 0.01},
                         "baselines": {"prior_predictor": {"log_loss": 0.69}},
                         "bootstrap": {"paired_difference_ci95": {"prior_predictor": [0.05, 0.2]}}}}
        self.assertTrue(train_vqc.apply_gate(good, 0.1)["passed"])
        good["test"]["bootstrap"]["paired_difference_ci95"]["prior_predictor"] = [-0.01, 0.2]
        self.assertFalse(train_vqc.apply_gate(good, 0.1)["passed"])

    def test_bootstrap_separates_informative_from_constant_predictions(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 400)
        informative = np.where(y == 1, 0.8, 0.2)
        result = train_vqc.bootstrap(y, informative, {"prior": np.full(400, y.mean())}, draws=300, seed=1)
        self.assertGreater(result["paired_difference_ci95"]["prior"][0], 0.0)

    def test_main_returns_nonzero_with_message_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            code = train_vqc.main(["prepare", "--raw-dir", str(Path(directory) / "nothing")])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
