"""Conversia păstrează generațiile și lasă fișierele JSONL originale intacte."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cellab import (
    HistoryCorruptionError, SimulationHistory, Simulator,
    automaton_to_dict, convert_legacy_history, load_automaton,
)
from demo import main


ROOT = Path(__file__).resolve().parents[1]


class MigrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name) / "legacy"
        self.destination = Path(temporary.name) / "binary"
        self.definition = load_automaton(ROOT / "automata" / "game_of_life.json")
        initial = json.loads((ROOT / "examples" / "game_of_life_state.json").read_text(encoding="utf-8"))
        reference = Simulator(self.definition, initial)
        self.states = [initial] + [reference.step() for _ in range(5)]
        self.source.mkdir()
        metadata = {"format_version": 1, "buffer_size": 4, "automaton": automaton_to_dict(self.definition)}
        (self.source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        for start in range(0, len(self.states), 4):
            raw = bytearray()
            entries = []
            for state in self.states[start:start + 4]:
                payload = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                entries.append({"hash": hashlib.sha256(payload).hexdigest(), "offset": len(raw), "length": len(payload) + 1})
                raw.extend(payload + b"\n")
            stem = f"chunk_{start:012d}"
            (self.source / f"{stem}.jsonl").write_bytes(raw)
            (self.source / f"{stem}.index.json").write_text(
                json.dumps({"start_generation": start, "states": entries}), encoding="utf-8",
            )

    def test_conversion_preserves_states_definition_and_source_files(self):
        before = {path.name: path.read_bytes() for path in self.source.iterdir()}
        self.assertEqual(convert_legacy_history(self.source, self.destination), 6)
        with SimulationHistory.open(self.destination) as history:
            self.assertEqual(history.automaton, self.definition)
            self.assertEqual(history.buffer_size, 4)
            self.assertEqual(list(history.iter_states()), self.states)
            self.assertEqual(history.cycle.period, 2)
            resumed = Simulator.from_history(history)
            resumed.run_binary(3)
            self.assertEqual(resumed.generation, 8)
        after = {path.name: path.read_bytes() for path in self.source.iterdir()}
        self.assertEqual(before, after)
        self.assertFalse(list(self.destination.glob("*.jsonl")))

    def test_conversion_can_change_batch_size(self):
        convert_legacy_history(self.source, self.destination, buffer_size=2)
        with SimulationHistory.open(self.destination) as history:
            self.assertEqual(history.buffer_size, 2)
            for generation in (5, 0, 3, 1, 4, 2):
                self.assertEqual(history.get_state(generation), self.states[generation])
        self.assertEqual(len(list(self.destination.glob("*.bin"))), 3)

    def test_existing_destination_is_not_overwritten(self):
        self.destination.mkdir()
        marker = self.destination / "keep.txt"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            convert_legacy_history(self.source, self.destination)
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_legacy_open_requests_explicit_conversion(self):
        with self.assertRaisesRegex(ValueError, "convert-jsonl"):
            SimulationHistory.open(self.source)

    def test_bad_legacy_hash_is_rejected(self):
        path = self.source / "chunk_000000000000.jsonl"
        path.write_bytes(path.read_bytes().replace(b"DEAD", b"XXXX", 1))
        with self.assertRaises(HistoryCorruptionError):
            convert_legacy_history(self.source, self.destination)

    def test_missing_legacy_chunk_is_reported(self):
        (self.source / "chunk_000000000000.jsonl").unlink()
        with self.assertRaises(HistoryCorruptionError):
            convert_legacy_history(self.source, self.destination)

    def test_cli_conversion(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = main([
                "--convert-jsonl", str(self.source), "--output", str(self.destination),
                "--buffer-size", "2",
            ])
        self.assertEqual(result, 0)
        self.assertIn("6 stări", output.getvalue())
        with SimulationHistory.open(self.destination) as history:
            self.assertEqual(list(history.iter_states()), self.states)

    def test_conversion_requires_output_argument(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as context:
                main(["--convert-jsonl", str(self.source)])
        self.assertEqual(context.exception.code, 2)
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
