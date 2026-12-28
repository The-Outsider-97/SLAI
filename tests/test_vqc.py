"""VQC contract tests: classifier mechanics and artifact integrity.

Synthetic arrays and archives appear here only to exercise code paths (no network, no training
data for any shipped model); the trainer itself never fabricates rows.
"""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.agents.qnn.utils.quantum_errors import (
    QNNCheckpointStateError, QNNConfigurationError, QNNDimensionError, QNNError, QNNGradientError,
    QNNInputError, QNNResourceLimitError,
)
from src.agents.qnn.variational_classifier import VariationalQuantumClassifier as VQC
from src.agents.qnn_agent import StateVectorCircuit


def circuit(qubits: int = 2, layers: int = 1, entanglement: str = "linear") -> StateVectorCircuit:
    return StateVectorCircuit(num_qubits=qubits, num_layers=layers, entanglement=entanglement)


def separable(rows: int = 80, seed: int = 3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, (rows, 2))
    return X, (X[:, 0] + 0.25 * X[:, 1] > 0.0).astype(int)


class ClassifierTests(unittest.TestCase):
    def candidate(self, **kwargs):
        c = circuit(**kwargs)
        X, y = separable()
        weights = np.random.default_rng(0).uniform(-0.3, 0.3, c.weight_shape)
        return c, VQC.training_candidate(c, weights, X), X, y

    def test_classifier(self):
        with self.subTest("batch route equals per example forward"):
            c, model, X, _ = self.candidate()
            states = model._encode(X)
            batch = model._probabilities(states, model.weights)
            single = np.array([model._probabilities(states[i:i + 1], model.weights)[0] for i in range(len(X))])
            np.testing.assert_allclose(batch, single, atol=1e-12)
        with self.subTest("parameter shift gradient matches finite difference"):
            _, model, X, y = self.candidate()
            states = model._encode(X)
            p = np.clip(model._probabilities(states, model.weights), 1e-7, 1 - 1e-7)
            gradient = model._gradient(states, (p - y) / (p * (1 - p)))
            loss = lambda w: VQC.binary_log_loss(model._probabilities(states, w), y)
            for index in np.ndindex(model.weights.shape):
                plus, minus = model.weights.copy(), model.weights.copy()
                plus[index] += 1e-5
                minus[index] -= 1e-5
                self.assertAlmostEqual(gradient[index], (loss(plus) - loss(minus)) / 2e-5, places=6)
        with self.subTest("fit improves loss and keeps best weights"):
            _, model, X, y = self.candidate()
            stats = model.fit(X, y, epochs=20, learning_rate=0.2, class_weight="balanced")
            self.assertLess(stats["train_loss"], stats["initial_train_loss"])
            self.assertEqual(model.training_steps, stats["steps"])
        with self.subTest("fit refuses features the readout cannot see"):
            c = circuit(entanglement="none")
            X, y = separable()
            model = VQC.training_candidate(c, np.zeros(c.weight_shape), X)
            with self.assertRaises(QNNConfigurationError):
                model.fit(X, y, epochs=2)
        with self.subTest("constructor rejects non circuits and missing config"):
            with self.assertRaises(QNNConfigurationError):
                VQC(8, 128, [], [])
            c = circuit()
            with self.assertRaises(QNNConfigurationError):
                VQC(c, np.zeros(c.weight_shape), [0, 0], [1, 1], config={"vqc": {}})
        with self.subTest("out of range rows are flagged"):
            _, model, _, _ = self.candidate()
            _, outside = model.predict_proba([[0.0, 0.0], [99.0, 0.0]])
            self.assertEqual(outside.tolist(), [False, True])
        with self.subTest("save rejects bad path and unserialisable provenance"):
            _, model, _, _ = self.candidate()
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(QNNInputError):
                    model.save(Path(directory) / "m.bin")
                with self.assertRaises(QNNInputError):
                    model.save(Path(directory) / "m.npz", provenance={"bad": object()})
                self.assertEqual(list(Path(directory).iterdir()), [])  # nothing half-written

    def test_failed_fit_restores_weights_and_steps(self):
        _, model, X, y = self.candidate()
        before, steps = model.weights.copy(), model.training_steps
        calls = {"n": 0}
        original = model._probabilities

        def flaky(states, weights):
            calls["n"] += 1
            if calls["n"] > 40:
                raise RuntimeError("simulated circuit failure")
            return original(states, weights)

        with patch.object(model, "_probabilities", flaky), self.assertRaises(QNNGradientError):
            model.fit(X, y, epochs=10)
        np.testing.assert_array_equal(model.weights, before)
        self.assertEqual(model.training_steps, steps)

    def test_input_validation_uses_typed_errors(self):
        _, model, X, y = self.candidate()
        with self.assertRaises(QNNDimensionError):
            model.predict_proba([[0.0, 1.0, 2.0]])
        with self.assertRaises(QNNResourceLimitError):
            model.predict_proba(np.zeros((model.limits.max_inference_rows + 1, 2)))
        with self.assertRaises(QNNInputError):
            model.fit(X, np.zeros(len(y)))
        with self.assertRaises(QNNConfigurationError):
            model.fit(X, y, epochs=True)
        with self.assertRaises(QNNConfigurationError):
            model.fit(X, y, optimizer="rmsprop")
        with self.assertRaises(QNNInputError):
            model.fit(X, y, validation_features=X)
        with self.assertRaises(ValueError):  # taxonomy stays ValueError-compatible
            model.predict_proba([[np.nan, 0.0]])

    def test_save_load_roundtrip_and_tamper_detection(self):
        c, model, X, y = self.candidate()
        model.fit(X, y, epochs=3)
        with tempfile.TemporaryDirectory() as directory:
            path = model.save(Path(directory) / "m.npz", provenance={"source": Path("some/where.csv")})
            manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["provenance"]["source"], str(Path("some/where.csv")))
            self.assertEqual(manifest["readout"], "born_p_qubit1_one")
            reloaded = VQC.load(c, path)
            np.testing.assert_allclose(reloaded.predict_proba(X[:6])[0], model.predict_proba(X[:6])[0])
            self.assertEqual(reloaded.training_steps, model.training_steps)

            with self.assertRaises(QNNCheckpointStateError):
                VQC.load(circuit(layers=2), path)  # circuit schema mismatch
            tampered = Path(directory) / "t.npz"
            tampered.write_bytes(path.read_bytes() + b"\0")
            tampered.with_suffix(".json").write_bytes(path.with_suffix(".json").read_bytes())
            with self.assertRaises(QNNCheckpointStateError):
                VQC.load(c, tampered)
            with self.assertRaises(QNNInputError):
                VQC.load(c, Path(directory) / "missing.npz")
            path.with_suffix(".json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(QNNCheckpointStateError):
                VQC.load(c, path)

    def test_archive_with_unexpected_members_is_rejected(self):
        c, model, X, y = self.candidate()
        model.fit(X, y, epochs=1)
        with tempfile.TemporaryDirectory() as directory:
            path = model.save(Path(directory) / "m.npz")
            buffer = io.BytesIO()
            np.savez_compressed(buffer, weights=model.weights, feature_min=model.feature_min,
                                feature_max=model.feature_max, extra=np.zeros(3))
            forged = buffer.getvalue()
            path.write_bytes(forged)
            manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            manifest["sha256"] = hashlib.sha256(forged).hexdigest()
            path.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(QNNCheckpointStateError):
                VQC.load(c, path)


if __name__ == "__main__":
    unittest.main()
