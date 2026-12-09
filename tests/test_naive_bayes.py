"""Numerical Bayes behavior, leakage prevention, persistence and rollouts."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from cellab import BinaryCodec, Rule
from cellab_ml.common import definition_for, file_hash, to_array, to_state
from cellab_ml.data import load_manifest, load_split
from cellab_ml.generate import generate_dataset
from cellab_ml.naive_bayes import NaiveBayes, load_naive_bayes, train_naive_bayes


class NaiveBayesTests(unittest.TestCase):
    def test_learns_center_state_without_consulting_rules(self):
        definition = definition_for("game_of_life")
        x = np.random.default_rng(42).integers(0, 2, (80, 8, 8), dtype=np.uint8)
        y = 1 - x
        model = NaiveBayes(definition).fit(x, y)
        # Training labels deliberately contradict Game of Life.
        test = np.random.default_rng(92).integers(0, 2, (9, 7), dtype=np.uint8)
        np.testing.assert_array_equal(model.predict_array(test), 1 - test)
        changed_rules = replace(definition, rules=(), default="ALIVE")
        other = NaiveBayes(changed_rules).fit(x, y)
        np.testing.assert_array_equal(other.predict_array(test), model.predict_array(test))

    def test_fixed_and_wrap_features_and_laplace_probability(self):
        definition = definition_for("game_of_life")
        grid = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        fixed = NaiveBayes(definition)
        self.assertEqual([int(f[0]) for f in fixed.features(grid)], [0, 0, 0, 0, 1, 0, 0, 0, 1])
        from cellab import Boundary
        wrap = NaiveBayes(replace(definition, boundary=Boundary("wrap")))
        self.assertEqual([int(f[0]) for f in wrap.features(grid)], [1, 0, 1, 0, 1, 0, 1, 0, 1])
        fixed.fit(grid[None], grid[None])
        np.testing.assert_allclose(np.exp(fixed.log_likelihood[4]), [[.75, .25], [.25, .75]])
        np.testing.assert_allclose(np.exp(fixed.log_prior), [.5, .5])

    def test_train_only_counts_roundtrip_and_dataset_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generate_dataset(root / "dataset", runs=9, steps=3, size=6)
            metadata = train_naive_bayes(root / "dataset", root / "model")
            manifest, definition = load_manifest(root / "dataset")
            training = load_split(root / "dataset", "train", manifest)
            model, _ = load_naive_bayes(root / "model", definition, metadata["dataset_manifest_sha256"])
            expected = np.bincount(training["y"].ravel(), minlength=2)
            np.testing.assert_array_equal(model.class_counts, expected)
            self.assertEqual(metadata["training_cells"], training["y"].size)
            state = to_state(training["x"][0], definition)
            self.assertEqual(model.predict_state(state).height, 6)
            with self.assertRaises(ValueError):
                load_naive_bayes(root / "model", definition, "wrong dataset")
            with self.assertRaises(ValueError):
                train_naive_bayes(root / "dataset", root / "wrong", expected_manifest_hash="wrong")
            self.assertFalse((root / "wrong").exists())
            path = root / "model" / "naive_bayes.npz"
            path.write_bytes(path.read_bytes() + b"tampered")
            with self.assertRaises(ValueError):
                load_naive_bayes(root / "model", definition, metadata["dataset_manifest_sha256"])

    def test_comparison_keeps_bayes_autonomous_and_records_separate_errors(self):
        from cellab_ml.model import TransitionCNN
        from cellab_ml.queries import compare_trajectory
        definition = definition_for("game_of_life")
        x = np.random.default_rng(5).integers(0, 2, (80, 6, 6), dtype=np.uint8)
        bayes = NaiveBayes(definition).fit(x, 1 - x)
        initial = to_state(x[0], definition)
        comparison = compare_trajectory(TransitionCNN(definition, hidden=4), initial, 4, bayes_model=bayes)
        try:
            self.assertEqual(len(comparison.bayes), 5)
            predicted = initial
            for step in range(1, 5):
                predicted = bayes.predict_state(predicted)
                self.assertEqual(comparison.bayes.get_binary_state(step), predicted)
                exact = to_array(comparison.exact.get_binary_state(step))
                self.assertEqual(comparison.rows[step - 1]["bayes_wrong_cells"],
                                 int(np.count_nonzero(exact != to_array(predicted))))
        finally:
            directory = comparison.bayes.directory
            comparison.close()
            self.assertFalse(directory.exists())
