"""Reguli noi, separarea evoluțiilor și limitele răspunsurilor despre viitor."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cellab import AutomatonDefinition, BinaryCodec, Boundary, Neighborhood, Rule, Simulator, automaton_to_dict
from cellab_ml.common import definition_for, fingerprint, to_array, to_state
from cellab_ml.data import load_manifest, load_split
from cellab_ml.generate import generate_dataset, main as generate_main
from cellab_ml.metrics import Metrics
from cellab_ml.queries import compare_trajectory, summarize_trajectory


def custom_definition(radius=1, classes=4):
    states = tuple(f"S{index}" for index in range(classes))
    return AutomatonDefinition(1, "Automat personalizat", states, Neighborhood("moore", radius),
                               Boundary("wrap"), tuple(Rule(state, states[(i + 1) % classes])
                                                      for i, state in enumerate(states)), "keep")


class GeneralGeneratorTests(unittest.TestCase):
    def test_custom_definition_and_cli_use_exact_simulator_without_state_name_assumptions(self):
        definition = custom_definition(radius=2)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            source = root / "custom.json"
            source.write_text(json.dumps(automaton_to_dict(definition)), encoding="utf-8")
            generate_main(["--definition", str(source), "--output", str(root / "dataset"),
                           "--runs", "9", "--steps", "6", "--size", "5"])
            manifest, loaded = load_manifest(root / "dataset")
            self.assertEqual(loaded, definition)
            self.assertIsNone(manifest["automaton_slug"])
            initials, run_ids = set(), set()
            present = set()
            for split in ("train", "validation", "test"):
                arrays = load_split(root / "dataset", split, manifest)
                self.assertFalse(run_ids.intersection(arrays["initial_run_ids"].tolist()))
                run_ids.update(arrays["initial_run_ids"].tolist())
                for world in arrays["initial"]:
                    self.assertNotIn(world.tobytes(), initials)
                    initials.add(world.tobytes())
                    present.update(np.unique(world).tolist())
                for x, y in zip(arrays["x"], arrays["y"]):
                    actual = Simulator(definition, to_state(x, definition)).step_binary()
                    np.testing.assert_array_equal(to_array(actual), y)
                # The fourth transition closes the four-state cycle.
                self.assertTrue(np.all(arrays["generations"] < 4))
            self.assertEqual(present, set(range(4)))
            generate_dataset(root / "repeat", definition=definition, runs=9, steps=6, size=5)
            for split in ("train", "validation", "test"):
                with np.load(root / "dataset" / f"{split}.npz") as a, np.load(root / "repeat" / f"{split}.npz") as b:
                    np.testing.assert_array_equal(a["initial"], b["initial"])

    def test_more_than_256_states_are_not_truncated(self):
        definition = replace(custom_definition(classes=300), rules=())
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            generate_dataset(temporary, definition=definition, runs=6, steps=1, size=20)
            manifest, _ = load_manifest(temporary)
            arrays = load_split(temporary, "train", manifest)
            self.assertGreater(int(arrays["x"].max()), 255)
            np.testing.assert_array_equal(arrays["x"], arrays["y"])

    def test_many_class_metrics_do_not_overflow_cell_dtype(self):
        metrics = Metrics(tuple(str(i) for i in range(20)))
        states = np.array([[19, 18]], dtype=np.uint8)
        metrics.update(states, states)
        self.assertEqual(metrics.result()["cell_accuracy"], 1)
        self.assertEqual(metrics.result()["confusion_matrix"][19][19], 1)


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.definition = definition_for("game_of_life")
        self.initial = BinaryCodec(self.definition).encode([
            ["DEAD"] * 5, ["DEAD"] * 5,
            ["DEAD", "ALIVE", "ALIVE", "ALIVE", "DEAD"],
            ["DEAD"] * 5, ["DEAD"] * 5])

    def test_cycle_excludes_future_stability_and_absent_configuration(self):
        simulator = Simulator(self.definition, self.initial)
        states = [self.initial, simulator.step_binary(), simulator.step_binary()]
        absent = to_state(np.zeros((5, 5), dtype=np.uint8), self.definition)
        answer = summarize_trajectory(states, self.definition, cell_type="ALIVE", target=absent)
        self.assertEqual(answer["cycle"], {"start": 0, "period": 2, "detected_at": 2})
        self.assertTrue(answer["stable_impossible"])
        self.assertTrue(answer["occurrence_impossible"])
        self.assertEqual(answer["count"], 3)
        initial_match = summarize_trajectory(states, self.definition, cell_type="ALIVE", target=self.initial)
        self.assertEqual(initial_match["occurrence"], 0)
        found = summarize_trajectory(states, self.definition, cell_type="ALIVE", target=states[1])
        self.assertEqual(found["occurrence"], 1)

    def test_short_horizon_is_unknown_and_fixed_point_includes_generation_zero(self):
        next_state = Simulator(self.definition, self.initial).step_binary()
        answer = summarize_trajectory([self.initial, next_state], self.definition,
                                      cell_type="ALIVE", target=self.initial)
        self.assertIsNone(answer["cycle"])
        self.assertFalse(answer["stable_impossible"])
        absent = to_state(np.zeros((5, 5), dtype=np.uint8), self.definition)
        answer = summarize_trajectory([self.initial, next_state], self.definition, cell_type="ALIVE", target=absent)
        self.assertIsNone(answer["occurrence"])
        self.assertFalse(answer["occurrence_impossible"])
        answer = summarize_trajectory([absent, absent], self.definition, cell_type="ALIVE")
        self.assertEqual(answer["stable_from"], 0)
        self.assertEqual(answer["cycle"]["period"], 1)
        with self.assertRaisesRegex(ValueError, "dimensiuni"):
            summarize_trajectory([self.initial], self.definition, cell_type="ALIVE",
                                 target=to_state(np.zeros((2, 2), dtype=np.uint8), self.definition))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Instalează PyTorch.")
    def test_autonomous_predictions_are_not_replaced_by_exact_inputs(self):
        model = SimpleNamespace(definition=self.definition)
        with patch("cellab_ml.model.predict_state", side_effect=lambda model, state: state):
            comparison = compare_trajectory(model, self.initial, 2)
        self.addCleanup(comparison.close)
        self.assertEqual(list(comparison.predicted.iter_binary_states()), [self.initial] * 3)
        self.assertEqual(comparison.exact.get_binary_state(2), self.initial)
        self.assertNotEqual(comparison.exact.get_binary_state(1), self.initial)
        self.assertEqual(comparison.rows[1]["cell_accuracy"], 1)
        self.assertLess(comparison.rows[1]["one_step_accuracy"], 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Instalează PyTorch.")
    def test_comparison_cleans_temporary_files_after_a_write_error(self):
        model = SimpleNamespace(definition=self.definition)
        with tempfile.TemporaryDirectory() as parent:
            storage = tempfile.TemporaryDirectory(dir=parent)
            with (patch("cellab_ml.queries.TemporaryDirectory", return_value=storage),
                  patch("cellab_ml.model.predict_state", side_effect=lambda model, state: state),
                  patch("cellab_ml.queries.SimulationHistory.flush", side_effect=OSError("Eroare de scriere"))):
                with self.assertRaisesRegex(OSError, "Eroare de scriere"):
                    compare_trajectory(model, self.initial, 40)
            self.assertFalse(Path(storage.name).exists())


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("matplotlib"),
                     "Instalează dependențele ML.")
class WorkflowTests(unittest.TestCase):
    def test_new_rules_generate_train_reload_and_evaluate(self):
        from cellab_ml.workflow import train_automaton
        from cellab_ml.model import load_model

        definition = custom_definition()
        events = []
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            existing = root / "ml_runs" / "existing" / "best.pt"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"preserved")
            result = train_automaton(definition, root, runs=6, steps=2, size=4, epochs=1,
                                     device="cpu",
                                     progress=lambda phase, fraction, message: events.append((phase, fraction)))
            model, _ = load_model(result["checkpoint"], definition)
            self.assertEqual(model.classes, 4)
            self.assertEqual(result["fingerprint"], fingerprint(definition))
            self.assertEqual(result["samples"], 12)
            self.assertEqual(result["evaluation"]["known_patterns"], {})
            self.assertEqual(existing.read_bytes(), b"preserved")
            self.assertEqual(events[-1], ("evaluation", 1))
            self.assertEqual({phase for phase, _ in events}, {"dataset", "training", "evaluation"})
            with self.assertRaisesRegex(ValueError, "Moore"):
                train_automaton(custom_definition(radius=2), root / "invalid")
            self.assertFalse((root / "invalid").exists())
            with self.assertRaisesRegex(ValueError, "256 000 000"):
                train_automaton(definition, root / "too_large", runs=20_000, steps=1_000, size=500, epochs=2_000)
            self.assertFalse((root / "too_large").exists())

    def test_automatic_seed_changes_matrices_and_can_be_replayed(self):
        from cellab_ml.workflow import train_automaton

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            definition = custom_definition()
            options = {"runs": 6, "steps": 2, "size": 4, "epochs": 1, "device": "cpu"}
            with patch("cellab_ml.workflow.randbits", side_effect=[42, 10042]) as random_seed:
                first = train_automaton(definition, temporary, **options)
                second = train_automaton(definition, temporary, **options)
                replay = train_automaton(definition, temporary, seed=second["seed"], **options)
            self.assertEqual(random_seed.call_count, 2)
            self.assertEqual((first["seed"], second["seed"], replay["seed"]), (42, 10042, 10042))

            def initial_matrices(result):
                dataset = result["dataset"]
                manifest, _ = load_manifest(dataset)
                self.assertEqual(manifest["config"]["seed"], result["seed"])
                return {split: load_split(dataset, split, manifest)["initial"] for split in manifest["splits"]}

            first_matrices, second_matrices, replay_matrices = map(initial_matrices, (first, second, replay))
            for split in first_matrices:
                self.assertFalse(np.array_equal(first_matrices[split], second_matrices[split]))
                np.testing.assert_array_equal(second_matrices[split], replay_matrices[split])

    def test_mps_trains_and_evaluates_on_apple_gpu(self):
        import torch
        from cellab_ml.model import load_model
        from cellab_ml.workflow import train_automaton

        if not torch.backends.mps.is_available():
            self.skipTest("GPU Metal indisponibil în acest mediu.")
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            for definition in (definition_for("game_of_life"), custom_definition()):
                with self.subTest(automaton=definition.name):
                    result = train_automaton(definition, root, runs=6, steps=2, size=4, epochs=1, device="mps")
                    self.assertEqual(result["training"]["device"], "mps")
                    self.assertGreater(result["evaluation"]["test_pairs"], 0)
                    model, _ = load_model(result["checkpoint"], definition)
                    self.assertEqual(next(model.parameters()).device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
