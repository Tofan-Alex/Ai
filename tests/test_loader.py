"""Teste de integrare pentru citirea fișierelor și construirea modelelor."""

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from cellab import (
    AutomatonDefinition,
    InvalidAutomatonDefinition,
    NeighborCondition,
    Rule,
    load_automaton,
)


AUTOMATA = Path(__file__).resolve().parents[1] / "automata"


class LoaderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "automaton.json"

    def load_data(self, data):
        self.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return load_automaton(self.path)

    def test_load_game_of_life(self):
        model = load_automaton(str(AUTOMATA / "game_of_life.json"))

        self.assertIsInstance(model, AutomatonDefinition)
        self.assertEqual(model.schema_version, 1)
        self.assertEqual(model.name, "Game of Life")
        self.assertEqual(model.states, ("DEAD", "ALIVE"))
        self.assertEqual(model.neighborhood.type, "moore")
        self.assertEqual(model.neighborhood.radius, 1)
        self.assertEqual(model.boundary.type, "fixed")
        self.assertEqual(model.boundary.outside_state, "DEAD")
        self.assertEqual(model.default, "DEAD")
        self.assertEqual(
            model.rules,
            (
                Rule("ALIVE", "ALIVE", NeighborCondition("ALIVE", count_in=(2, 3))),
                Rule("DEAD", "ALIVE", NeighborCondition("ALIVE", count=3)),
            ),
        )

    def test_load_brians_brain_with_unconditional_rules(self):
        model = load_automaton(AUTOMATA / "brians_brain.json")

        self.assertEqual(model.name, "Brian's Brain")
        self.assertEqual(model.states, ("OFF", "FIRING", "DYING"))
        self.assertEqual(
            model.rules,
            (
                Rule("FIRING", "DYING"),
                Rule("DYING", "OFF"),
                Rule("OFF", "FIRING", NeighborCondition("FIRING", count=2)),
            ),
        )
        self.assertEqual(model.default, "OFF")

    def test_load_forest_fire_with_minimum_and_keep(self):
        model = load_automaton(AUTOMATA / "forest_fire.json")

        self.assertEqual(model.name, "Forest Fire")
        self.assertEqual(model.states, ("EMPTY", "TREE", "FIRE"))
        self.assertEqual(
            model.rules,
            (
                Rule("FIRE", "EMPTY"),
                Rule("TREE", "FIRE", NeighborCondition("FIRE", min=1)),
            ),
        )
        self.assertEqual(model.default, "keep")

    def test_wrap_unicode_and_custom_name(self):
        data = json.loads((AUTOMATA / "game_of_life.json").read_text(encoding="utf-8"))
        data["name"] = "Automat de probă — șț"
        data["boundary"] = {"type": "wrap"}
        model = self.load_data(data)

        self.assertEqual(model.name, data["name"])
        self.assertEqual(model.boundary.type, "wrap")
        self.assertIsNone(model.boundary.outside_state)

    def test_larger_radius_and_interval_are_preserved(self):
        data = json.loads((AUTOMATA / "game_of_life.json").read_text(encoding="utf-8"))
        data["neighborhood"]["radius"] = 2
        data["rules"][0]["when"]["neighbors"] = {"state": "ALIVE", "min": 8, "max": 24}
        model = self.load_data(data)

        self.assertEqual(model.neighborhood.radius, 2)
        self.assertEqual(model.rules[0].neighbors, NeighborCondition("ALIVE", min=8, max=24))

    def test_loaded_model_is_immutable(self):
        model = load_automaton(AUTOMATA / "game_of_life.json")

        with self.assertRaises(FrozenInstanceError):
            model.name = "Changed"
        with self.assertRaises(FrozenInstanceError):
            model.rules[0].neighbors.count = 5
        self.assertIsInstance(model.states, tuple)
        self.assertIsInstance(model.rules, tuple)
        self.assertIsInstance(model.rules[0].neighbors.count_in, tuple)

    def test_missing_file_preserves_native_exception(self):
        with self.assertRaises(FileNotFoundError):
            load_automaton(self.path)

    def test_invalid_json_reports_file_line_and_column(self):
        self.path.write_text('{\n  "name":\n}', encoding="utf-8")

        with self.assertRaises(InvalidAutomatonDefinition) as context:
            load_automaton(self.path)
        message = str(context.exception)
        self.assertIn(str(self.path), message)
        self.assertIn("linia 3", message)
        self.assertIn("coloana 1", message)
        self.assertIsInstance(context.exception.__cause__, json.JSONDecodeError)

    def test_invalid_encoding_reports_utf8(self):
        self.path.write_bytes(b"\xff\xfe")

        with self.assertRaises(InvalidAutomatonDefinition) as context:
            load_automaton(self.path)
        self.assertIn(str(self.path), str(context.exception))
        self.assertIn("UTF-8", str(context.exception))

    def test_invalid_definition_reports_file_and_field(self):
        data = json.loads((AUTOMATA / "game_of_life.json").read_text(encoding="utf-8"))
        data["rules"][0]["then"] = "UNKNOWN"

        with self.assertRaises(InvalidAutomatonDefinition) as context:
            self.load_data(data)
        self.assertIn(str(self.path), str(context.exception))
        self.assertIn("rules[0].then", str(context.exception))
        self.assertIn("UNKNOWN", str(context.exception))


if __name__ == "__main__":
    unittest.main()
