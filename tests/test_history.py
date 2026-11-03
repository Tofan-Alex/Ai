"""Memorie limitată, acces aleator, cicluri și continuarea experimentelor."""

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cellab import (
    HistoryCorruptionError,
    InvalidWorldState,
    SimulationHistory,
    Simulator,
    automaton_from_dict,
    automaton_to_dict,
    load_automaton,
)


ROOT = Path(__file__).resolve().parents[1]


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "experiment"
        self.definition = load_automaton(ROOT / "automata" / "game_of_life.json")
        self.initial = json.loads((ROOT / "examples" / "game_of_life_state.json").read_text(encoding="utf-8"))

    def create(self, buffer_size=3):
        history = SimulationHistory(self.directory, self.definition, buffer_size)
        self.addCleanup(history.close)
        return history

    def test_buffer_stays_bounded_and_access_spans_disk_and_memory(self):
        history = self.create(buffer_size=3)
        simulator = Simulator(self.definition, self.initial, history=history)
        reference = Simulator(self.definition, self.initial)
        states = [reference.current_state]
        for _ in range(10):
            states.append(reference.step())
            simulator.step()
            self.assertLessEqual(history.buffered_count, 3)
            self.assertEqual(len(history), history.persisted_count + history.buffered_count)

        self.assertEqual(len(history), 11)
        self.assertEqual(history.persisted_count, 9)
        self.assertEqual(history.buffered_count, 2)
        self.assertEqual(len(list(self.directory.glob("chunk_*.bin"))), 3)
        for generation in (10, 0, 7, 2, 9, 3, 6, 1, 8, 4, 5):
            self.assertEqual(history.get_state(generation), states[generation])

    def test_full_buffer_flushes_before_next_append(self):
        history = self.create(buffer_size=2)
        simulator = Simulator(self.definition, self.initial, history)
        simulator.step()
        self.assertEqual(history.buffered_count, 2)
        self.assertEqual(history.persisted_count, 0)
        simulator.step()
        self.assertEqual(history.buffered_count, 1)
        self.assertEqual(history.persisted_count, 2)

    def test_buffer_size_one_and_explicit_partial_flush(self):
        history = self.create(buffer_size=1)
        simulator = Simulator(self.definition, self.initial, history)
        simulator.run(3)
        self.assertEqual(history.persisted_count, 3)
        self.assertEqual(history.buffered_count, 1)
        history.flush()
        self.assertEqual(history.persisted_count, 4)
        self.assertEqual(history.buffered_count, 0)
        history.flush()
        self.assertEqual(len(list(self.directory.glob("*.idx"))), 4)

    def test_close_saves_last_partial_batch_and_is_idempotent(self):
        history = self.create(buffer_size=10)
        simulator = Simulator(self.definition, self.initial, history)
        simulator.run(2)
        history.close()
        history.close()
        self.assertTrue(history.closed)
        self.assertEqual(history.persisted_count, 3)
        self.assertEqual(history.buffered_count, 0)
        self.assertEqual(history.get_state(2), simulator.current_state)
        with self.assertRaises(RuntimeError):
            history.append(self.initial)

    def test_context_manager_saves_buffer_even_on_exception(self):
        with self.assertRaisesRegex(RuntimeError, "test"):
            with SimulationHistory(self.directory, self.definition, 10) as history:
                Simulator(self.definition, self.initial, history).step()
                raise RuntimeError("test")
        reopened = SimulationHistory.open(self.directory)
        self.addCleanup(reopened.close)
        self.assertEqual(len(reopened), 2)

    def test_hashes_are_stable_and_include_every_generation(self):
        history = self.create()
        simulator = Simulator(self.definition, self.initial, history)
        simulator.run(4)
        expected = hashlib.sha256(
            struct.pack("<QQB", 5, 5, 1)
            + bytes(self.definition.states.index(cell) for row in self.initial for cell in row)
        ).hexdigest()
        self.assertEqual(history.hashes[0], expected)
        self.assertEqual(len(history.hashes), 5)
        self.assertEqual(history.hashes[0], history.hashes[2])
        self.assertNotEqual(history.hashes[0], history.hashes[1])
        history.close()
        with SimulationHistory.open(self.directory) as reopened:
            self.assertEqual(reopened.hashes, history.hashes)

    def test_blinker_cycle_has_period_two_and_survives_reopening(self):
        history = self.create(buffer_size=1)
        simulator = Simulator(self.definition, self.initial, history)
        simulator.step()
        self.assertIsNone(history.cycle)
        simulator.run(4)
        self.assertEqual(history.cycle.start_generation, 0)
        self.assertEqual(history.cycle.repeated_generation, 2)
        self.assertEqual(history.cycle.period, 2)
        history.close()
        with SimulationHistory.open(self.directory) as reopened:
            self.assertEqual(reopened.cycle, history.cycle)

    def test_stable_state_has_period_one(self):
        history = self.create()
        simulator = Simulator(self.definition, [["DEAD"]], history)
        simulator.step()
        self.assertEqual(history.cycle.period, 1)

    def test_hash_collision_is_not_sufficient_to_report_cycle(self):
        history = self.create()
        with patch("cellab.history.hashlib.sha256") as sha:
            sha.return_value.digest.return_value = b"a" * 32
            history.append([["DEAD"]])
            history.append([["ALIVE"]])
            self.assertIsNone(history.cycle)
            history.append([["DEAD"]])
            self.assertEqual(history.cycle.start_generation, 0)
            self.assertEqual(history.cycle.period, 2)

    def test_reopen_and_resume_matches_uninterrupted_run_for_all_automata(self):
        for name in ("game_of_life", "brians_brain", "forest_fire"):
            with self.subTest(name=name):
                definition = load_automaton(ROOT / "automata" / f"{name}.json")
                initial = json.loads((ROOT / "examples" / f"{name}_state.json").read_text(encoding="utf-8"))
                directory = self.directory.parent / name
                reference = Simulator(definition, initial)
                expected = [reference.current_state]
                for _ in range(9):
                    expected.append(reference.step())

                with SimulationHistory(directory, definition, 3) as history:
                    Simulator(definition, initial, history).run(4)
                with SimulationHistory.open(directory) as history:
                    resumed = Simulator.from_history(history)
                    self.assertEqual(resumed.generation, 4)
                    self.assertEqual(resumed.current_state, expected[4])
                    resumed.run(5)
                    self.assertEqual(resumed.generation, 9)
                    self.assertEqual(resumed.current_state, expected[9])
                    self.assertEqual(list(history.iter_states()), expected)
                with SimulationHistory.open(directory) as final:
                    self.assertEqual(len(final), 10)
                    self.assertEqual(final.get_state(9), expected[9])

    def test_slideshow_is_lazy_and_preserves_generation_order(self):
        history = self.create(buffer_size=2)
        simulator = Simulator(self.definition, self.initial, history)
        simulator.run(6)
        with patch.object(history, "get_state", wraps=history.get_state) as get_state:
            frames = history.iter_states(1, 6)
            self.assertEqual(get_state.call_count, 0)
            first = next(frames)
            self.assertEqual(first, history.get_state(1))
            get_state.reset_mock()
            rest = list(frames)
            self.assertEqual(len(rest), 4)
            self.assertEqual([call.args[0] for call in get_state.call_args_list], [2, 3, 4, 5])

    def test_access_and_slideshow_return_independent_grids(self):
        history = self.create(buffer_size=2)
        simulator = Simulator(self.definition, self.initial, history)
        simulator.run(3)
        for generation in (0, 3):
            snapshot = history.get_state(generation)
            snapshot[0][0] = "ALIVE"
            self.assertEqual(history.get_state(generation)[0][0], "DEAD")
        snapshot = next(history.iter_states())
        snapshot[0][0] = "ALIVE"
        self.assertEqual(history.get_state(0), self.initial)

    def test_partial_flush_can_be_followed_by_more_batches(self):
        history = self.create(buffer_size=5)
        simulator = Simulator(self.definition, self.initial, history)
        simulator.step()
        history.flush()
        simulator.run(8)
        history.close()
        with SimulationHistory.open(self.directory) as reopened:
            self.assertEqual(len(reopened), 10)
            self.assertEqual(list(reopened.iter_states()), list(history.iter_states()))

    def test_flush_failure_does_not_advance_simulator_or_lose_buffer(self):
        history = self.create(buffer_size=1)
        simulator = Simulator(self.definition, self.initial, history)
        with patch("cellab.history._atomic_write", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                simulator.step()
        self.assertEqual(simulator.generation, 0)
        self.assertEqual(simulator.current_state, self.initial)
        self.assertEqual(history.buffered_count, 1)
        self.assertEqual(history.persisted_count, 0)
        self.assertEqual(len(history.hashes), 1)
        self.assertFalse(list(self.directory.glob("*.tmp")))
        simulator.step()
        history.close()
        with SimulationHistory.open(self.directory) as reopened:
            self.assertEqual(len(reopened), 2)

    def test_uncommitted_data_file_is_ignored_on_reopen(self):
        history = self.create(buffer_size=1)
        simulator = Simulator(self.definition, self.initial, history)
        simulator.step()
        # Lotul 0 este confirmat; un fișier fără index simulează o scriere întreruptă.
        (self.directory / "chunk_000000000001.bin").write_bytes(b"incomplete")
        with SimulationHistory.open(self.directory) as reopened:
            self.assertEqual(len(reopened), 1)
        simulator.step()
        history.close()
        with SimulationHistory.open(self.directory) as reopened:
            self.assertEqual(len(reopened), 3)

    def test_corrupted_matrix_is_detected_when_read(self):
        history = self.create()
        history.append(self.initial)
        history.flush()
        path = next(self.directory.glob("chunk_*.bin"))
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
        with self.assertRaises(HistoryCorruptionError):
            history.get_state(0)

    def test_invalid_index_is_rejected(self):
        history = self.create()
        history.append(self.initial)
        history.flush()
        path = next(self.directory.glob("*.idx"))
        from cellab.history import INDEX_HEADER
        raw = path.read_bytes()
        magic, _, count = INDEX_HEADER.unpack_from(raw)
        path.write_bytes(INDEX_HEADER.pack(magic, 2, count) + raw[INDEX_HEADER.size:])
        with self.assertRaises(HistoryCorruptionError):
            SimulationHistory.open(self.directory)

    def test_missing_committed_chunk_is_reported(self):
        history = self.create()
        history.append(self.initial)
        history.flush()
        next(self.directory.glob("chunk_*.bin")).unlink()
        with self.assertRaises(HistoryCorruptionError):
            SimulationHistory.open(self.directory)

    def test_existing_directory_is_never_overwritten(self):
        history = self.create()
        original = (self.directory / "metadata.json").read_bytes()
        with self.assertRaises(FileExistsError):
            SimulationHistory(self.directory, self.definition)
        self.assertEqual((self.directory / "metadata.json").read_bytes(), original)
        self.assertEqual(len(history), 0)

    def test_invalid_buffer_sizes(self):
        for value in (0, -1, True, 2.0, "2", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SimulationHistory(self.directory, self.definition, value)
        self.assertFalse(self.directory.exists())

    def test_generation_and_slideshow_bounds(self):
        history = self.create()
        history.append(self.initial)
        for generation in (-1, 1, True, 0.0, "0", None):
            with self.subTest(generation=generation):
                with self.assertRaises(IndexError):
                    history.get_state(generation)
        for start, stop in ((-1, 1), (0, 2), (1, 0), (True, 1), (0, 1.0)):
            with self.subTest(start=start, stop=stop):
                with self.assertRaises(ValueError):
                    list(history.iter_states(start, stop))
        self.assertEqual(list(history.iter_states(1, 1)), [])

    def test_invalid_or_differently_sized_state_does_not_change_history(self):
        history = self.create()
        history.append([["DEAD"]])
        for grid in ([["UNKNOWN"]], [["DEAD", "DEAD"]], []):
            with self.subTest(grid=grid):
                with self.assertRaises(InvalidWorldState):
                    history.append(grid)
                self.assertEqual(len(history), 1)

    def test_resume_requires_nonempty_open_history(self):
        history = self.create()
        with self.assertRaises(ValueError):
            Simulator.from_history(history)
        history.append(self.initial)
        with self.assertRaises(ValueError):
            Simulator(self.definition, self.initial, history)
        history.close()
        with self.assertRaises(ValueError):
            Simulator.from_history(history)

    def test_history_definition_must_match_simulator(self):
        history = self.create()
        other = load_automaton(ROOT / "automata" / "forest_fire.json")
        with self.assertRaises(ValueError):
            Simulator(other, [["EMPTY"]], history)
        self.assertEqual(len(history), 0)

    def test_external_append_is_detected_before_simulator_advances(self):
        history = self.create()
        simulator = Simulator(self.definition, self.initial, history)
        history.append(self.initial)
        with self.assertRaises(RuntimeError):
            simulator.step()
        self.assertEqual(simulator.generation, 0)

    def test_unicode_offsets_and_custom_state_names(self):
        data = automaton_to_dict(self.definition)
        data.update({
            "name": "Probă șț", "states": ["stinsă", "aprinsă"],
            "boundary": {"type": "fixed", "outside_state": "stinsă"},
            "rules": [], "default": "keep",
        })
        definition = automaton_from_dict(data)
        initial = [["stinsă", "aprinsă"]]
        with SimulationHistory(self.directory, definition, 2) as history:
            Simulator(definition, initial, history).run(4)
        with SimulationHistory.open(self.directory) as reopened:
            self.assertEqual(reopened.automaton, definition)
            self.assertEqual(list(reopened.iter_states()), [initial] * 5)

    def test_empty_history_can_be_reopened(self):
        history = self.create()
        history.close()
        with SimulationHistory.open(self.directory) as reopened:
            self.assertEqual(len(reopened), 0)
            self.assertEqual(list(reopened.iter_states()), [])


if __name__ == "__main__":
    unittest.main()
