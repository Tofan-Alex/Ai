"""Comenzi UI, temporizare și navigare fără modificarea trecutului."""

import tempfile
import unittest
from pathlib import Path

from cellab import BinaryCodec, Simulator
from cellab_ui.controller import MAX_SIDE, Experiment, LabSession, definition_for, example_grid, random_grid
from cellab_ui.presentation import matrix_svg, rule_descriptions


class ControllerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.lab = LabSession(Path(temporary.name))
        self.addCleanup(self.lab.close)
        self.experiment = self.lab.select("game_of_life")

    def test_manual_and_timed_steps_match_engine_for_all_automata(self):
        for slug in ("game_of_life", "brians_brain", "forest_fire"):
            with self.subTest(slug=slug):
                experiment = self.lab.select(slug)
                reference = Simulator(experiment.definition, experiment.initial)
                experiment.forward()
                self.assertEqual(experiment.displayed, reference.step_binary())
                experiment.start(now=10)
                self.assertFalse(experiment.tick(now=10.49))
                self.assertTrue(experiment.tick(now=10.5))
                self.assertEqual(experiment.displayed, reference.step_binary())
                self.assertEqual(experiment.cursor, 2)
                self.assertFalse(experiment.forward())  # Pas manual blocat în timpul animației.

    def test_replay_reads_history_then_continues_without_overwriting(self):
        experiment = self.experiment
        for _ in range(6):
            experiment.forward()
        hashes = experiment.history.hashes
        experiment.seek(2)
        experiment.forward()
        self.assertEqual((experiment.cursor, experiment.latest), (3, 6))
        experiment.start(now=0)
        for now in (1, 2, 3):
            experiment.tick(now=now)
        self.assertEqual((experiment.cursor, experiment.latest), (6, 6))
        self.assertEqual(experiment.history.hashes, hashes)
        experiment.tick(now=4)
        self.assertEqual((experiment.cursor, experiment.latest), (7, 7))
        self.assertEqual(experiment.history.hashes[:7], hashes)

    def test_speed_pause_resume_and_late_tick_do_not_skip_generations(self):
        experiment = self.experiment
        experiment.start(now=0)
        experiment.set_speed(4, now=0)
        self.assertFalse(experiment.tick(now=.24))
        self.assertTrue(experiment.tick(now=.25))
        experiment.tick(now=100)
        self.assertEqual(experiment.latest, 2)
        self.assertFalse(experiment.tick(now=100))
        experiment.pause()
        self.assertEqual(experiment.history.buffered_count, 0)
        self.assertFalse(experiment.tick(now=200))
        experiment.start(now=300)
        experiment.tick(now=300.25)
        self.assertEqual(experiment.latest, 3)

    def test_empty_matrix_stops_auto_flushes_and_can_be_replayed(self):
        experiment = self.lab.select("forest_fire")
        experiment.start(now=0)
        self.assertTrue(experiment.tick(now=1))
        self.assertTrue(experiment.running)
        self.assertTrue(experiment.tick(now=2))
        self.assertFalse(experiment.running)
        self.assertTrue(experiment.is_empty)
        self.assertEqual(experiment.status, "Matrice goală")
        self.assertEqual(experiment.history.buffered_count, 0)
        self.assertFalse(experiment.forward())
        experiment.start(now=3)
        self.assertFalse(experiment.running)
        self.assertEqual(experiment.latest, 2)
        experiment.seek(0)
        experiment.start(now=4)
        experiment.tick(now=5)
        self.assertEqual((experiment.cursor, experiment.latest), (1, 2))
        experiment.tick(now=6)
        self.assertEqual((experiment.cursor, experiment.latest), (2, 2))
        self.assertFalse(experiment.running)

    def test_game_of_life_examples_continue_past_old_stop_generations(self):
        experiment = self.experiment
        for name, grid in (("Exemplu inclus", example_grid("game_of_life", 20, 20)),
                           ("Aleatoare", random_grid("game_of_life", 20, 20, 42))):
            with self.subTest(source=name):
                experiment.replace(grid, name)
                experiment.start(now=0)
                for generation in range(1, 151):
                    self.assertTrue(experiment.running)
                    self.assertTrue(experiment.tick(now=generation))
                    self.assertEqual(experiment.latest, generation)
                self.assertFalse(experiment.is_empty)
                self.assertTrue(experiment.running)

    def test_all_automata_stop_when_initially_empty(self):
        for slug, state in (("game_of_life", "DEAD"), ("brians_brain", "OFF"), ("forest_fire", "EMPTY")):
            with self.subTest(slug=slug):
                experiment = self.lab.select(slug)
                experiment.replace([[state] * 4 for _ in range(3)], "goală")
                experiment.start(now=0)
                self.assertFalse(experiment.running)
                self.assertFalse(experiment.tick(now=1))
                self.assertFalse(experiment.forward())
                self.assertEqual(experiment.latest, 0)

    def test_single_live_cell_stops_after_one_step_and_reset_reenables(self):
        experiment = self.experiment
        experiment.replace([["ALIVE"]], "o celulă")
        self.assertTrue(experiment.forward())
        self.assertTrue(experiment.is_empty)
        self.assertFalse(experiment.forward())
        self.assertEqual(experiment.latest, 1)
        experiment.reset()
        self.assertFalse(experiment.is_empty)
        self.assertTrue(experiment.can_forward)

    def test_brians_brain_waits_for_dying_cells_before_stopping(self):
        experiment = self.lab.select("brians_brain")
        for name, grid, empty_generation in (
            ("Exemplu inclus", example_grid("brians_brain", 20, 20), 32),
            ("Aleatoare", random_grid("brians_brain", 20, 20, 42), 41),
        ):
            with self.subTest(source=name):
                experiment.replace(grid, name)
                experiment.start(now=0)
                for generation in range(1, empty_generation):
                    experiment.tick(now=generation)
                    self.assertTrue(experiment.running)
                self.assertEqual(experiment.counts["FIRING"], 0)
                self.assertGreater(experiment.counts["DYING"], 0)
                experiment.tick(now=empty_generation)
                self.assertTrue(experiment.is_empty)
                self.assertFalse(experiment.running)
                self.assertEqual(experiment.latest, empty_generation)

    def test_remaining_trees_are_not_an_empty_matrix(self):
        experiment = self.lab.select("forest_fire")
        experiment.replace([["TREE", "EMPTY", "FIRE"]], "copac izolat")
        experiment.start(now=0)
        for generation in range(1, 5):
            experiment.tick(now=generation)
        self.assertEqual(experiment.counts["FIRE"], 0)
        self.assertEqual(experiment.counts["TREE"], 1)
        self.assertFalse(experiment.is_empty)
        self.assertTrue(experiment.running)

    def test_reset_preserves_random_initial_state_and_discards_old_history(self):
        experiment = self.experiment
        experiment.replace(random_grid("game_of_life", 12, 17, 19), "seed 19")
        initial = experiment.initial
        old_history = experiment.history
        experiment.forward()
        experiment.start(now=0)
        experiment.reset()
        self.assertFalse(experiment.running)
        self.assertEqual((experiment.latest, experiment.cursor), (0, 0))
        self.assertEqual(experiment.displayed, initial)
        self.assertTrue(old_history.closed)
        self.assertFalse(old_history.directory.exists())
        self.assertNotEqual(experiment.history.directory, old_history.directory)

    def test_invalid_configuration_preserves_existing_experiment(self):
        experiment = self.experiment
        experiment.forward()
        simulator = experiment.simulator
        for grid in ([], [["ALIEN"]], [["ALIVE"], ["DEAD", "ALIVE"]], [["DEAD"] * (MAX_SIDE + 1)]):
            with self.subTest(grid=repr(grid)[:40]):
                with self.assertRaises(ValueError):
                    experiment.replace(grid, "invalid")
                self.assertIs(experiment.simulator, simulator)
                self.assertEqual(experiment.latest, 1)
                self.assertFalse(experiment.history.closed)

    def test_switching_keeps_independent_state_and_pauses_previous(self):
        first = self.experiment
        first.forward()
        first.set_speed(5)
        first.start(now=0)
        second = self.lab.select("forest_fire")
        second.forward()
        self.assertFalse(first.running)
        self.assertFalse(first.tick(now=100))
        self.assertIs(self.lab.select("game_of_life"), first)
        self.assertEqual((first.latest, first.speed), (1, 5))
        self.assertNotEqual(first.history.directory, second.history.directory)

    def test_statistics_follow_displayed_snapshot(self):
        experiment = self.lab.select("forest_fire")
        experiment.forward()
        experiment.forward()
        self.assertEqual(experiment.counts["FIRE"], 0)
        experiment.seek(0)
        self.assertEqual(experiment.counts["FIRE"], 1)
        self.assertEqual(experiment.latest, 2)

    def test_buffer_bounded_and_history_still_readable(self):
        experiment = self.experiment
        for _ in range(70):
            experiment.forward()
            self.assertLessEqual(experiment.history.buffered_count, 32)
        experiment.seek(1)
        expected = Simulator(experiment.definition, experiment.initial).step_binary()
        self.assertEqual(experiment.displayed, expected)

    def test_example_dimensions_random_reproducibility_and_input_limits(self):
        for slug in ("game_of_life", "brians_brain", "forest_fire"):
            definition = definition_for(slug)
            grid = example_grid(slug, 12, 19)
            self.assertEqual((len(grid), len(grid[0])), (12, 19))
            self.assertEqual(example_grid(slug), BinaryCodec(definition).decode(BinaryCodec(definition).encode(example_grid(slug))))
            one = random_grid(slug, 15, 17, 42)
            self.assertEqual(one, random_grid(slug, 15, 17, 42))
            self.assertNotEqual(one, random_grid(slug, 15, 17, 43))
            BinaryCodec(definition).encode(one)
        with self.assertRaises(ValueError):
            random_grid("forest_fire", 20, 20, 42, .9, .2)
        with self.assertRaises(ValueError):
            random_grid("game_of_life", MAX_SIDE + 1, 10, 42)
        with self.assertRaises(ValueError):
            example_grid("game_of_life", 3, 3)

    def test_original_examples_and_rectangular_rendering(self):
        for slug in ("game_of_life", "brians_brain", "forest_fire"):
            experiment = self.lab.select(slug)
            experiment.replace(example_grid(slug), "original")
            initial = experiment.initial
            experiment.forward()
            experiment.forward()
            if slug == "game_of_life":
                self.assertEqual(experiment.displayed, initial)
                self.assertEqual(experiment.history.cycle.period, 2)
            elif slug == "forest_fire":
                self.assertEqual(experiment.counts["EMPTY"], 25)
            self.assertEqual(len(rule_descriptions(experiment.definition)), len(experiment.definition.rules) + 1)
        state = BinaryCodec(self.experiment.definition).encode(example_grid("game_of_life", 10, 20))
        svg = matrix_svg(state, self.experiment.definition)
        self.assertIn('viewBox="0 0 20 10"', svg)
        self.assertIn('width="480" height="240"', svg)


if __name__ == "__main__":
    unittest.main()
