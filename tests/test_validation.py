"""Teste pentru contractul definițiilor, inclusiv condiții invalide."""

import copy
import json
import unittest
from pathlib import Path

from cellab import InvalidAutomatonDefinition, validate_definition


AUTOMATA = Path(__file__).resolve().parents[1] / "automata"


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((AUTOMATA / "game_of_life.json").read_text(encoding="utf-8"))

    def assert_invalid(self, data, field):
        with self.assertRaises(InvalidAutomatonDefinition) as context:
            validate_definition(data)
        self.assertIn(field, str(context.exception))

    def test_all_bundled_definitions_are_valid(self):
        for path in sorted(AUTOMATA.glob("*.json")):
            with self.subTest(path=path.name):
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertIsNone(validate_definition(data))

    def test_validation_does_not_mutate_input(self):
        original = copy.deepcopy(self.data)
        validate_definition(self.data)
        self.assertEqual(self.data, original)

    def test_root_must_be_object(self):
        for value in (None, [], "text", 1, True):
            with self.subTest(value=value):
                self.assert_invalid(value, "definition")

    def test_all_root_fields_are_required(self):
        for field in self.data:
            with self.subTest(field=field):
                data = copy.deepcopy(self.data)
                del data[field]
                self.assert_invalid(data, field)

    def test_unknown_fields_are_rejected_at_each_level(self):
        objects = (
            self.data,
            self.data["neighborhood"],
            self.data["boundary"],
            self.data["rules"][0],
            self.data["rules"][0]["when"],
            self.data["rules"][0]["when"]["neighbors"],
        )
        for index, target in enumerate(objects):
            with self.subTest(level=index):
                target["typo"] = 1
                self.assert_invalid(self.data, "typo")
                del target["typo"]

    def test_schema_version_is_integer_one(self):
        for value in (0, 2, True, 1.0, "1", None):
            with self.subTest(value=value):
                self.data["schema_version"] = value
                self.assert_invalid(self.data, "schema_version")

    def test_name_is_nonempty_text(self):
        for value in ("", "  ", None, 42, []):
            with self.subTest(value=value):
                self.data["name"] = value
                self.assert_invalid(self.data, "name")

    def test_invalid_states(self):
        for value in (
            None, "DEAD", [], ["DEAD"], ["DEAD", "DEAD"],
            ["DEAD", ""], ["DEAD", "  "], ["DEAD", 1],
            ["DEAD", []], ["DEAD", "keep"],
        ):
            with self.subTest(value=value):
                self.data["states"] = value
                self.assert_invalid(self.data, "states")

    def test_invalid_neighborhood(self):
        for value in (None, [], {}, {"type": "moore"}, {"type": "other", "radius": 1}):
            with self.subTest(value=value):
                self.data["neighborhood"] = value
                self.assert_invalid(self.data, "neighborhood")

    def test_radius_must_be_positive_integer(self):
        for value in (0, -1, True, 1.0, "1", None):
            with self.subTest(value=value):
                self.data["neighborhood"]["radius"] = value
                self.assert_invalid(self.data, "neighborhood.radius")

    def test_invalid_boundaries(self):
        for value in (
            None, [], {}, {"type": "other"}, {"type": "fixed"},
            {"type": "fixed", "outside_state": "UNKNOWN"},
            {"type": "fixed", "outside_state": None},
            {"type": "wrap", "outside_state": "DEAD"},
            {"type": "wrap", "outside_state": None},
        ):
            with self.subTest(value=value):
                self.data["boundary"] = value
                self.assert_invalid(self.data, "boundary")

    def test_invalid_rules_structure(self):
        for value in (None, {}, "rules", [None], [{}], [{"when": {"state": "ALIVE"}}]):
            with self.subTest(value=value):
                self.data["rules"] = value
                self.assert_invalid(self.data, "rules")

    def test_empty_rules_use_only_default(self):
        self.data["rules"] = []
        self.assertIsNone(validate_definition(self.data))

    def test_invalid_when(self):
        for value in (None, [], {}, {"state": "UNKNOWN"}, {"state": []}):
            with self.subTest(value=value):
                self.data["rules"][0]["when"] = value
                self.assert_invalid(self.data, "rules[0].when")

    def test_invalid_result_state(self):
        for value in ("UNKNOWN", "keep", None, [], 1):
            with self.subTest(value=value):
                self.data["rules"][0]["then"] = value
                self.assert_invalid(self.data, "rules[0].then")

    def test_invalid_default(self):
        for value in ("UNKNOWN", None, [], True):
            with self.subTest(value=value):
                self.data["default"] = value
                self.assert_invalid(self.data, "default")

    def test_invalid_neighbor_structure_and_state(self):
        for value in (None, [], {}, {"count": 2}, {"state": "UNKNOWN", "count": 2}):
            with self.subTest(value=value):
                self.data["rules"][0]["when"]["neighbors"] = value
                self.assert_invalid(self.data, "rules[0].when.neighbors")

    def test_neighbor_predicate_requires_exactly_one_mode(self):
        for fields in (
            {}, {"count": 2, "count_in": [2]}, {"count": 2, "min": 1},
            {"count_in": [2], "max": 3},
        ):
            with self.subTest(fields=fields):
                self.data["rules"][0]["when"]["neighbors"] = {"state": "ALIVE", **fields}
                self.assert_invalid(self.data, "rules[0].when.neighbors")

    def test_neighbor_counts_reject_boolean_float_null_and_out_of_range(self):
        for field in ("count", "min", "max"):
            for value in (-1, 9, True, 2.0, "2", None):
                with self.subTest(field=field, value=value):
                    self.data["rules"][0]["when"]["neighbors"] = {"state": "ALIVE", field: value}
                    self.assert_invalid(self.data, f"neighbors.{field}")

    def test_invalid_count_in(self):
        for value in ([], None, 2, "2", [-1], [9], [True], [2.0], [None], [[]]):
            with self.subTest(value=value):
                self.data["rules"][0]["when"]["neighbors"] = {"state": "ALIVE", "count_in": value}
                self.assert_invalid(self.data, "neighbors.count_in")

    def test_reversed_interval(self):
        self.data["rules"][0]["when"]["neighbors"] = {"state": "ALIVE", "min": 4, "max": 2}
        self.assert_invalid(self.data, "min nu poate depăși max")

    def test_valid_predicate_boundaries_and_optional_limits(self):
        for fields in (
            {"count": 0}, {"count": 8}, {"count_in": [0, 8]},
            {"min": 0}, {"max": 0}, {"min": 8}, {"max": 8},
            {"min": 0, "max": 8}, {"min": 2, "max": 2},
        ):
            with self.subTest(fields=fields):
                self.data["rules"][0]["when"]["neighbors"] = {"state": "ALIVE", **fields}
                self.assertIsNone(validate_definition(self.data))

    def test_neighbor_limit_depends_on_radius(self):
        self.data["neighborhood"]["radius"] = 2
        self.data["rules"][0]["when"]["neighbors"] = {"state": "ALIVE", "count": 24}
        self.assertIsNone(validate_definition(self.data))
        self.data["rules"][0]["when"]["neighbors"]["count"] = 25
        self.assert_invalid(self.data, "neighbors.count")


if __name__ == "__main__":
    unittest.main()
