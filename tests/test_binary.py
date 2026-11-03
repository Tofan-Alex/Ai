"""Codificare numerică, execuție fără JSON și format binar independent de platformă."""

import json
import struct
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from cellab import (
    BinaryCodec, BinaryState, Boundary, HistoryCorruptionError, InvalidWorldState,
    SimulationHistory, Simulator, load_automaton, step, step_binary,
)
from cellab.history import CHUNK_HEADER, CHUNK_MAGIC, INDEX_HEADER, INDEX_MAGIC


ROOT = Path(__file__).resolve().parents[1]


class BinaryTests(unittest.TestCase):
    def setUp(self):
        self.definition = load_automaton(ROOT / "automata" / "game_of_life.json")
        self.initial = json.loads((ROOT / "examples" / "game_of_life_state.json").read_text(encoding="utf-8"))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "history"

    def test_all_examples_round_trip_at_one_byte_per_cell(self):
        for name in ("game_of_life", "brians_brain", "forest_fire"):
            with self.subTest(name=name):
                definition = load_automaton(ROOT / "automata" / f"{name}.json")
                grid = json.loads((ROOT / "examples" / f"{name}_state.json").read_text(encoding="utf-8"))
                codec = BinaryCodec(definition)
                state = codec.encode(grid)
                self.assertEqual(state.cell_width, 1)
                self.assertEqual(len(state.data), 25)
                self.assertEqual(codec.decode(state), grid)
                self.assertEqual(list(state.iter_ids()), [definition.states.index(cell) for row in grid for cell in row])

    def test_payload_does_not_contain_state_names_or_json(self):
        state = BinaryCodec(self.definition).encode(self.initial)
        self.assertEqual(set(state.data), {0, 1})
        self.assertNotIn(b"DEAD", state.data)
        self.assertNotIn(b"[", state.data)

    def test_binary_state_is_immutable(self):
        state = BinaryState(1, 2, b"\x00\x01")
        with self.assertRaises(FrozenInstanceError):
            state.data = b"\x01\x00"
        with self.assertRaises(TypeError):
            state.data[0] = 1

    def test_invalid_binary_layouts(self):
        for args in (
            (0, 1, b""), (1, 0, b""), (True, 1, b"\x00"),
            (1, 1, b""), (1, 1, b"\x00\x01"), (1, 1, bytearray(b"\x00")),
            (1, 1, b"\x00", 3), (1, 1, b"\x00", True),
        ):
            with self.subTest(args=args):
                with self.assertRaises(InvalidWorldState):
                    BinaryState(*args)

    def test_unknown_numeric_code_or_wrong_cell_width_is_rejected(self):
        codec = BinaryCodec(self.definition)
        for state in (BinaryState(1, 1, b"\xff"), BinaryState(1, 1, b"\x00\x00", 2)):
            with self.subTest(state=state):
                with self.assertRaises(InvalidWorldState):
                    codec.decode(state)
                with self.assertRaises(InvalidWorldState):
                    Simulator(self.definition, state)
                with self.assertRaises(InvalidWorldState):
                    step_binary(state, self.definition)

    def test_unsigned_encoding_boundaries_and_little_endian(self):
        for count, cell_width in ((256, 1), (257, 2), (65536, 2), (65537, 4)):
            with self.subTest(count=count):
                names = tuple(f"S{i}" for i in range(count))
                definition = replace(
                    self.definition, states=names, boundary=Boundary("fixed", names[0]),
                    rules=(), default="keep",
                )
                codec = BinaryCodec(definition)
                grid = [[names[0], names[-1]]]
                state = codec.encode(grid)
                self.assertEqual(state.cell_width, cell_width)
                self.assertEqual(state.data, (0).to_bytes(cell_width, "little") + (count - 1).to_bytes(cell_width, "little"))
                self.assertEqual(state.cell_id(1), count - 1)
                self.assertEqual(codec.decode(state), grid)
                self.assertEqual(step_binary(state, definition), state)
                with SimulationHistory(self.directory.parent / f"width_{count}", definition, 2) as history:
                    history.append_binary(state)
                with SimulationHistory.open(self.directory.parent / f"width_{count}") as reopened:
                    self.assertEqual(reopened.get_binary_state(0), state)

    def test_binary_step_matches_public_view_for_all_examples(self):
        for name in ("game_of_life", "brians_brain", "forest_fire"):
            with self.subTest(name=name):
                definition = load_automaton(ROOT / "automata" / f"{name}.json")
                grid = json.loads((ROOT / "examples" / f"{name}_state.json").read_text(encoding="utf-8"))
                codec = BinaryCodec(definition)
                state = codec.encode(grid)
                for _ in range(5):
                    grid = step(grid, definition)
                    state = step_binary(state, definition)
                    self.assertEqual(codec.decode(state), grid)

    def test_runtime_save_load_and_resume_do_not_decode_or_serialize_json_states(self):
        with SimulationHistory(self.directory, self.definition, 2) as history:
            simulator = Simulator(self.definition, self.initial, history)
            with patch.object(BinaryCodec, "encode", side_effect=AssertionError("Unexpected encode")):
                with patch.object(BinaryCodec, "decode", side_effect=AssertionError("Unexpected decode")):
                    with patch("cellab.history.json.dumps", side_effect=AssertionError("Unexpected JSON")):
                        simulator.run_binary(7)
                        state = history.get_binary_state(4)
                        self.assertIsInstance(state.data, bytes)
                        self.assertEqual(len(list(history.iter_binary_states())), 8)
                        history.flush()
        with patch.object(BinaryCodec, "encode", side_effect=AssertionError("Unexpected encode")):
            with patch.object(BinaryCodec, "decode", side_effect=AssertionError("Unexpected decode")):
                with SimulationHistory.open(self.directory) as history:
                    resumed = Simulator.from_history(history)
                    resumed.run_binary(3)
                    self.assertEqual(resumed.generation, 10)

    def test_chunk_and_index_are_compact_binary_records(self):
        with SimulationHistory(self.directory, self.definition, 3) as history:
            simulator = Simulator(self.definition, self.initial, history)
            simulator.run_binary(2)
        self.assertFalse(list(self.directory.glob("*.jsonl")))
        self.assertFalse(list(self.directory.glob("*.index.json")))
        chunk = (self.directory / "chunk_000000000000.bin").read_bytes()
        index = (self.directory / "chunk_000000000000.idx").read_bytes()
        self.assertEqual(len(chunk), CHUNK_HEADER.size + 3 * 25)
        self.assertEqual(len(index), INDEX_HEADER.size + 3 * 32)
        self.assertEqual(CHUNK_HEADER.unpack_from(chunk), (CHUNK_MAGIC, 0, 3, 5, 5, 1))
        self.assertEqual(INDEX_HEADER.unpack_from(index), (INDEX_MAGIC, 0, 3))

    def test_random_generation_can_seed_an_independent_binary_simulation(self):
        with SimulationHistory(self.directory, self.definition, 2) as history:
            original = Simulator(self.definition, self.initial, history)
            original.run_binary(8)
            branch = Simulator.from_snapshot(self.definition, history.get_binary_state(3), generation=3)
            branch.run_binary(3)
            self.assertEqual(branch.generation, 6)
            self.assertEqual(branch.current_binary_state, history.get_binary_state(6))
            self.assertEqual(original.generation, 8)
            self.assertEqual(len(history), 9)
            self.assertIsNone(branch.history)

    def test_retrieved_bytes_are_readable_after_history_closes(self):
        with SimulationHistory(self.directory, self.definition, 2) as history:
            Simulator(self.definition, self.initial, history).run_binary(3)
            frame = history.get_binary_state(2)
        self.assertEqual(BinaryCodec(self.definition).decode(frame), self.initial)

    def test_hash_distinguishes_dimensions_with_identical_cell_bytes(self):
        from cellab.history import _digest
        self.assertNotEqual(_digest(BinaryState(1, 2, b"\x00\x01")), _digest(BinaryState(2, 1, b"\x00\x01")))

    def test_truncated_chunk_and_invalid_headers_are_detected(self):
        with SimulationHistory(self.directory, self.definition) as history:
            history.append(self.initial)
        path = next(self.directory.glob("*.bin"))
        original = path.read_bytes()
        bad_headers = (
            b"bad",
            CHUNK_HEADER.pack(b"INVALID!", 0, 1, 5, 5, 1) + original[CHUNK_HEADER.size:],
            CHUNK_HEADER.pack(CHUNK_MAGIC, 0, 1, 5, 5, 2) + original[CHUNK_HEADER.size:],
            original[:-1],
        )
        for raw in bad_headers:
            with self.subTest(length=len(raw)):
                path.write_bytes(raw)
                with self.assertRaises(HistoryCorruptionError):
                    SimulationHistory.open(self.directory)
        path.write_bytes(original)

    def test_truncated_index_is_detected(self):
        with SimulationHistory(self.directory, self.definition) as history:
            history.append(self.initial)
        path = next(self.directory.glob("*.idx"))
        original = path.read_bytes()
        for raw in (b"bad", original[:-1]):
            path.write_bytes(raw)
            with self.assertRaises(HistoryCorruptionError):
                SimulationHistory.open(self.directory)


if __name__ == "__main__":
    unittest.main()
