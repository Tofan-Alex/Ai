"""Corectitudinea generațiilor, vecinătăților și izolarea stării simulării."""

import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path

from cellab import Boundary, InvalidWorldState, Neighborhood, NeighborCondition, Rule
from cellab import Simulator, load_automaton, step


ROOT = Path(__file__).resolve().parents[1]


def example(name):
    definition = load_automaton(ROOT / "automata" / f"{name}.json")
    grid = json.loads((ROOT / "examples" / f"{name}_state.json").read_text(encoding="utf-8"))
    return definition, grid


class StepTests(unittest.TestCase):
    def setUp(self):
        self.life, self.blinker = example("game_of_life")

    def test_blinker_becomes_vertical(self):
        expected = [
            ["DEAD", "DEAD", "DEAD", "DEAD", "DEAD"],
            ["DEAD", "DEAD", "ALIVE", "DEAD", "DEAD"],
            ["DEAD", "DEAD", "ALIVE", "DEAD", "DEAD"],
            ["DEAD", "DEAD", "ALIVE", "DEAD", "DEAD"],
            ["DEAD", "DEAD", "DEAD", "DEAD", "DEAD"],
        ]
        self.assertEqual(step(self.blinker, self.life), expected)

    def test_step_does_not_mutate_or_share_rows_with_input(self):
        original = copy.deepcopy(self.blinker)
        result = step(self.blinker, self.life)
        self.assertEqual(self.blinker, original)
        for row, input_row in zip(result, self.blinker):
            self.assertIsNot(row, input_row)
        self.assertIsNot(result[0], result[1])
        result[0][0] = "ALIVE"
        self.assertEqual(self.blinker, original)

    def test_blinker_returns_after_two_generations(self):
        self.assertEqual(step(step(self.blinker, self.life), self.life), self.blinker)

    def test_block_is_stable_on_rectangular_grid(self):
        grid = [
            ["DEAD", "ALIVE", "ALIVE", "DEAD"],
            ["DEAD", "ALIVE", "ALIVE", "DEAD"],
            ["DEAD", "DEAD", "DEAD", "DEAD"],
        ]
        self.assertEqual(step(grid, self.life), grid)

    def test_glider_moves_diagonally_after_four_generations(self):
        alive = {(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)}
        grid = [["ALIVE" if (r, c) in alive else "DEAD" for c in range(6)] for r in range(6)]
        shifted = {(r + 1, c + 1) for r, c in alive}
        expected = [["ALIVE" if (r, c) in shifted else "DEAD" for c in range(6)] for r in range(6)]
        self.assertEqual(Simulator(self.life, grid).run(4), expected)

    def test_isolated_cell_dies(self):
        self.assertEqual(step([["ALIVE"]], self.life), [["DEAD"]])

    def test_brians_brain_next_generation(self):
        definition, grid = example("brians_brain")
        expected = [
            ["OFF", "OFF", "OFF", "OFF", "OFF"],
            ["OFF", "FIRING", "FIRING", "OFF", "OFF"],
            ["OFF", "DYING", "DYING", "OFF", "OFF"],
            ["OFF", "FIRING", "FIRING", "OFF", "OFF"],
            ["OFF", "OFF", "OFF", "OFF", "OFF"],
        ]
        self.assertEqual(step(grid, definition), expected)

    def test_dying_cell_goes_off_even_with_two_firing_neighbors(self):
        definition, _ = example("brians_brain")
        self.assertEqual(step([["FIRING", "DYING", "FIRING"]], definition)[0][1], "OFF")

    def test_forest_fire_spreads_then_burns_out(self):
        definition, grid = example("forest_fire")
        expected = [
            ["EMPTY", "EMPTY", "EMPTY", "EMPTY", "EMPTY"],
            ["EMPTY", "FIRE", "FIRE", "FIRE", "EMPTY"],
            ["EMPTY", "FIRE", "EMPTY", "FIRE", "EMPTY"],
            ["EMPTY", "FIRE", "FIRE", "FIRE", "EMPTY"],
            ["EMPTY", "EMPTY", "EMPTY", "EMPTY", "EMPTY"],
        ]
        next_grid = step(grid, definition)
        self.assertEqual(next_grid, expected)
        self.assertEqual(step(next_grid, definition), [["EMPTY"] * 5 for _ in range(5)])

    def test_keep_preserves_trees_without_fire_and_empty_cells(self):
        definition, _ = example("forest_fire")
        self.assertEqual(step([["TREE"]], definition), [["TREE"]])
        self.assertEqual(step([["EMPTY", "FIRE"]], definition), [["EMPTY", "EMPTY"]])

    def test_fixed_and_wrap_have_different_edge_neighbors(self):
        grid = [["DEAD"] * 5 for _ in range(5)]
        grid[0] = ["DEAD", "ALIVE", "ALIVE", "ALIVE", "DEAD"]
        fixed_expected = [["DEAD"] * 5 for _ in range(5)]
        fixed_expected[0][2] = fixed_expected[1][2] = "ALIVE"
        wrap_expected = copy.deepcopy(fixed_expected)
        wrap_expected[4][2] = "ALIVE"

        self.assertEqual(step(grid, self.life), fixed_expected)
        wrapped = replace(self.life, boundary=Boundary("wrap"))
        self.assertEqual(step(grid, wrapped), wrap_expected)

    def test_fixed_boundary_uses_configured_outside_state(self):
        definition = replace(
            self.life,
            boundary=Boundary("fixed", "ALIVE"),
            rules=(Rule("DEAD", "ALIVE", NeighborCondition("ALIVE", count=8)),),
        )
        self.assertEqual(step([["DEAD"]], definition), [["ALIVE"]])

    def test_center_is_excluded_from_its_own_neighborhood(self):
        definition = replace(
            self.life,
            rules=(Rule("ALIVE", "ALIVE", NeighborCondition("ALIVE", count=0)),),
        )
        self.assertEqual(step([["ALIVE"]], definition), [["ALIVE"]])

    def test_wrap_counts_each_offset_on_small_grids(self):
        definition = replace(
            self.life,
            boundary=Boundary("wrap"),
            rules=(Rule("ALIVE", "ALIVE", NeighborCondition("ALIVE", count=8)),),
        )
        self.assertEqual(step([["ALIVE"]], definition), [["ALIVE"]])

    def test_neighborhood_radius_two_reaches_distant_cells(self):
        grid = [["DEAD"] * 5 for _ in range(5)]
        grid[0][0] = "ALIVE"
        definition = replace(
            self.life,
            rules=(Rule("DEAD", "ALIVE", NeighborCondition("ALIVE", count=1)),),
        )
        self.assertEqual(step(grid, definition)[2][2], "DEAD")
        larger = replace(definition, neighborhood=Neighborhood(radius=2))
        self.assertEqual(step(grid, larger)[2][2], "ALIVE")

    def test_all_neighbor_predicates(self):
        grid = [["ALIVE", "ALIVE", "ALIVE"], ["DEAD"] * 3, ["DEAD"] * 3]
        cases = (
            ({"count": 3}, True), ({"count": 2}, False),
            ({"count_in": (2, 3)}, True), ({"count_in": (1, 2)}, False),
            ({"min": 3}, True), ({"min": 4}, False),
            ({"max": 3}, True), ({"max": 2}, False),
            ({"min": 3, "max": 3}, True), ({"min": 1, "max": 2}, False),
        )
        for fields, matches in cases:
            with self.subTest(fields=fields):
                definition = replace(
                    self.life,
                    rules=(Rule("DEAD", "ALIVE", NeighborCondition("ALIVE", **fields)),),
                )
                self.assertEqual(step(grid, definition)[1][1], "ALIVE" if matches else "DEAD")

    def test_zero_maximum_is_not_treated_as_missing(self):
        definition = replace(
            self.life,
            rules=(Rule("DEAD", "ALIVE", NeighborCondition("ALIVE", max=0)),),
        )
        self.assertEqual(step([["DEAD", "ALIVE"]], definition)[0][0], "DEAD")
        self.assertEqual(step([["DEAD"]], definition), [["ALIVE"]])

    def test_first_matching_rule_wins(self):
        definition = replace(
            self.life,
            rules=(Rule("DEAD", "ALIVE"), Rule("DEAD", "DEAD")),
        )
        self.assertEqual(step([["DEAD"]], definition), [["ALIVE"]])
        reversed_rules = replace(definition, rules=tuple(reversed(definition.rules)))
        self.assertEqual(step([["DEAD"]], reversed_rules), [["DEAD"]])

    def test_no_rules_use_default_state_or_keep(self):
        grid = [["ALIVE", "DEAD"]]
        definition = replace(self.life, rules=())
        self.assertEqual(step(grid, definition), [["DEAD", "DEAD"]])
        self.assertEqual(step(grid, replace(definition, default="keep")), grid)

    def test_engine_supports_custom_names_and_states(self):
        definition = replace(
            self.life, name="Custom", states=("A", "B"),
            boundary=Boundary("fixed", "A"),
            rules=(Rule("A", "B"), Rule("B", "A")), default="keep",
        )
        self.assertEqual(step([["A", "B", "A"]], definition), [["B", "A", "B"]])

    def test_invalid_grids_are_rejected_by_step_and_constructor(self):
        cases = (
            None, [], [[]], "DEAD", ["DEAD"],
            [["DEAD"], []], [["DEAD"], ["DEAD", "DEAD"]],
            [["UNKNOWN"]], [[1]], [[True]], [[None]], [[[]]], [[{}]],
        )
        for grid in cases:
            with self.subTest(grid=grid):
                with self.assertRaises(InvalidWorldState):
                    step(grid, self.life)
                with self.assertRaises(InvalidWorldState):
                    Simulator(self.life, grid)

    def test_invalid_cell_reports_coordinates(self):
        with self.assertRaises(InvalidWorldState) as context:
            step([["DEAD", "UNKNOWN"]], self.life)
        self.assertIn("grid[0][1]", str(context.exception))


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.definition, self.grid = example("game_of_life")
        self.simulator = Simulator(self.definition, self.grid)

    def test_initial_state_and_generation(self):
        self.assertIs(self.simulator.automaton, self.definition)
        self.assertEqual(self.simulator.current_state, self.grid)
        self.assertEqual(self.simulator.generation, 0)

    def test_initial_grid_is_copied(self):
        self.grid[0][0] = "ALIVE"
        self.assertEqual(self.simulator.current_state[0][0], "DEAD")

    def test_step_updates_state_and_generation(self):
        expected = step(self.grid, self.definition)
        result = self.simulator.step()
        self.assertEqual(result, expected)
        self.assertEqual(self.simulator.current_state, expected)
        self.assertEqual(self.simulator.generation, 1)

    def test_returned_grids_do_not_expose_internal_state(self):
        snapshot = self.simulator.current_state
        snapshot[0][0] = "ALIVE"
        self.assertEqual(self.simulator.current_state[0][0], "DEAD")
        result = self.simulator.step()
        result[0][0] = "ALIVE"
        self.assertEqual(self.simulator.current_state[0][0], "DEAD")
        result = self.simulator.run(1)
        result[0][0] = "ALIVE"
        self.assertEqual(self.simulator.current_state[0][0], "DEAD")

    def test_run_continues_from_current_generation(self):
        self.simulator.step()
        result = self.simulator.run(3)
        self.assertEqual(self.simulator.generation, 4)
        self.assertEqual(result, self.grid)

    def test_run_zero_returns_unchanged_state(self):
        self.assertEqual(self.simulator.run(0), self.grid)
        self.assertEqual(self.simulator.generation, 0)

    def test_run_rejects_invalid_counts_without_advancing(self):
        for value in (-1, True, 2.0, "2", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.simulator.run(value)
                self.assertEqual(self.simulator.generation, 0)
                self.assertEqual(self.simulator.current_state, self.grid)


if __name__ == "__main__":
    unittest.main()
