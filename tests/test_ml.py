"""Corectitudinea datasetului, izolarea testului și experiment NN cap-coadă."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cellab import Simulator, Boundary
from cellab_ml.common import AUTOMATA, definition_for, to_array, to_state, write_json
from cellab_ml.data import load_manifest, load_split
from cellab_ml.generate import generate_dataset
from cellab_ml.metrics import Metrics


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def generate(self, name="data", slug="game_of_life"):
        path = self.root / name
        with redirect_stdout(StringIO()):
            generate_dataset(path, slug, runs=9, steps=4, size=6, seed=17)
        return path

    def test_all_automata_labels_match_exact_engine_and_splits_are_disjoint(self):
        for slug in AUTOMATA:
            path = self.generate(slug, slug)
            manifest, definition = load_manifest(path)
            seen = set()
            initials = set()
            for split in ("train", "validation", "test"):
                arrays = load_split(path, split, manifest)
                ids = set(arrays["run_ids"].tolist())
                self.assertFalse(seen.intersection(ids))
                seen.update(ids)
                for world in arrays["initial"]:
                    self.assertNotIn(world.tobytes(), initials)
                    initials.add(world.tobytes())
                for x, y in zip(arrays["x"], arrays["y"]):
                    actual = Simulator(definition, to_state(x, definition)).step_binary()
                    np.testing.assert_array_equal(to_array(actual), y)
            self.assertEqual(len(seen), 9)

    def test_generation_is_reproducible_and_existing_output_is_preserved(self):
        first, second = self.generate("one"), self.generate("two")
        for split in ("train", "validation", "test"):
            with np.load(first / f"{split}.npz") as a, np.load(second / f"{split}.npz") as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
        original = (first / "manifest.json").read_bytes()
        with self.assertRaises(ValueError):
            generate_dataset(first, runs=9)
        self.assertEqual(original, (first / "manifest.json").read_bytes())

    def test_tampering_and_partition_overlap_are_rejected(self):
        path = self.generate()
        manifest, _ = load_manifest(path)
        manifest["splits"]["test"]["run_ids"][0] = manifest["splits"]["train"]["run_ids"][0]
        write_json(path / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "comune"):
            load_manifest(path)
        path = self.generate("corrupt")
        with (path / "test.npz").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "corupt"):
            load_manifest(path)

    def test_repeated_world_does_not_produce_more_duplicate_transitions(self):
        path = self.generate()
        manifest, _ = load_manifest(path)
        for split in ("train", "validation", "test"):
            arrays = load_split(path, split, manifest)
            for run_id in arrays["initial_run_ids"]:
                current = arrays["x"][arrays["run_ids"] == run_id]
                self.assertEqual(len(current), len({world.tobytes() for world in current}))

    def test_invalid_parameters_do_not_create_output(self):
        with self.assertRaises(ValueError):
            generate_dataset(self.root / "invalid", runs=2)
        self.assertFalse((self.root / "invalid").exists())


class MetricTests(unittest.TestCase):
    def test_class_and_exact_metrics_expose_majority_prediction_failure(self):
        metrics = Metrics(("DEAD", "ALIVE"))
        expected = np.array([[[0, 0], [0, 1]], [[0, 0], [0, 0]]], dtype=np.int64)
        metrics.update(expected, np.zeros_like(expected), np.zeros_like(expected))
        result = metrics.result()
        self.assertEqual(result["cell_accuracy"], 7 / 8)
        self.assertEqual(result["exact_matrix_accuracy"], .5)
        self.assertEqual(result["per_class"]["ALIVE"]["recall"], 0)
        self.assertEqual(result["changed_cell_accuracy"], 0)
        self.assertLess(result["macro_f1"], .5)
        stable = Metrics(("DEAD", "ALIVE"))
        stable.update(np.zeros((2, 2), dtype=int), np.zeros((2, 2), dtype=int), np.zeros((2, 2)))
        self.assertIsNone(stable.result()["changed_cell_accuracy"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Instalează requirements-ml.txt pentru testele NN.")
class NetworkTests(unittest.TestCase):
    def test_auto_selects_cuda_then_mps_then_cpu(self):
        from cellab_ml.model import choose_device

        with patch("torch.cuda.is_available", return_value=False) as cuda, \
                patch("torch.backends.mps.is_available", return_value=False) as mps:
            self.assertEqual(choose_device().type, "cpu")
            with self.assertRaisesRegex(ValueError, "GPU Metal"):
                choose_device("mps")
            mps.return_value = True
            self.assertEqual(choose_device().type, "mps")
            self.assertEqual(choose_device("mps").type, "mps")
            self.assertEqual(choose_device("cpu").type, "cpu")
            cuda.return_value = True
            self.assertEqual(choose_device().type, "cuda")

    def test_padding_matches_fixed_outside_state_and_wrap_geometry(self):
        import torch
        from dataclasses import replace
        from cellab_ml.model import TransitionCNN

        codes = torch.tensor([[[0, 1], [1, 0]]])
        definition = replace(definition_for("game_of_life"), boundary=Boundary("fixed", "ALIVE"))
        model = TransitionCNN(definition, hidden=4)
        encoded = model.encode(codes).argmax(1)[0].numpy()
        np.testing.assert_array_equal(encoded, np.pad(codes[0].numpy(), 1, constant_values=1))
        model = TransitionCNN(replace(definition, boundary=Boundary("wrap")), hidden=4)
        encoded = model.encode(codes).argmax(1)[0].numpy()
        np.testing.assert_array_equal(encoded, np.pad(codes[0].numpy(), 1, mode="wrap"))
        self.assertEqual(model(codes).shape, (1, 2, 2, 2))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Instalează Matplotlib pentru raport.")
    def test_train_reload_and_evaluate_with_real_simulator_data(self):
        import torch
        from cellab_ml.train import train
        from cellab_ml.model import load_model, predict_state
        from cellab_ml.evaluate import evaluate, compare_rollout

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            dataset, output = root / "data", root / "run"
            generate_dataset(dataset, runs=18, steps=6, size=8, seed=42)
            summary = train(dataset, output, epochs=3, hidden=8, batch_size=16, device="cpu")
            self.assertLess(summary["best_validation_loss"], summary["initial_validation_loss"])
            self.assertFalse(summary["test_evaluated"])
            model, checkpoint = load_model(output / "best.pt", definition_for("game_of_life"))
            self.assertEqual(summary["best_epoch"], checkpoint["epoch"])
            manifest, definition = load_manifest(dataset)
            initial = to_state(load_split(dataset, "test", manifest)["initial"][0], definition)
            actual, predicted, rows = compare_rollout(model, initial, 3)
            simulator = Simulator(definition, initial)
            self.assertEqual(actual, simulator.run_binary(3))
            repeat = initial
            for _ in range(3):
                repeat = predict_state(model, repeat)
            self.assertEqual(repeat, predicted)
            self.assertEqual(len(rows), 3)
            with self.assertRaisesRegex(ValueError, "altui automat"):
                load_model(output / "best.pt", definition_for("forest_fire"))
            report = evaluate(dataset, output / "best.pt", rollout_steps=[1, 3], device="cpu", rollout_runs=2)
            self.assertEqual(report["rollout_runs"], 2)
            self.assertEqual(report["one_step"]["cnn"]["matrices"], len(load_split(dataset, "test", manifest)["x"]))
            self.assertIn("glider", report["known_patterns"])
            for name in ("report.json", "report.md", "confusion.png", "rollout.png", "example.png"):
                self.assertGreater((output / "evaluation" / name).stat().st_size, 0)
            # Un alt dataset cu aceeași definiție nu poate fi prezentat drept testul modelului.
            generate_dataset(root / "different", runs=6, steps=2, size=8, seed=99)
            with self.assertRaisesRegex(ValueError, "alt dataset"):
                evaluate(root / "different", output / "best.pt", root / "invalid", rollout_steps=[1])


if __name__ == "__main__":
    unittest.main()
