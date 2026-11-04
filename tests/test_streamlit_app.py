"""Verificări de integrare; necesită dependențele opționale ale interfeței."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from cellab_ui.controller import ROOT, LabSession, random_grid


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Instalează requirements.txt pentru testele Streamlit.")
class StreamlitTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.lab = LabSession(Path(temporary.name))
        self.addCleanup(self.lab.close)
        self.app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
        self.app.session_state["lab"] = self.lab
        self.app.run()
        self.assertFalse(self.app.exception)

    def button(self, label):
        return next(button for button in self.app.button if button.label == label)

    def send_editor_grid(self, grid):
        # AppTest nu are încă un widget dedicat componentelor v2. Simulăm mesajul
        # clientului, trecând prin deserializarea și callbackul reale Streamlit.
        component = self.app.get("bidi_component")[0]
        states = self.app._tree.get_widget_states()
        state = states.widgets.add()
        state.id = component.proto.id
        state.json_value = json.dumps({"grid": grid})
        self.app._run(states)
        self.assertFalse(self.app.exception)

    def test_visual_editor_applies_clicks_only_on_submit_and_resets(self):
        self.button("Pas înainte").click().run()
        self.app.radio(key="game_of_life_source").set_value("Editor vizual").run()
        self.assertFalse(self.app.exception)
        self.assertNotIn("Fișier JSON", self.app.radio(key="game_of_life_source").options)
        self.assertFalse(self.app.get("file_uploader"))
        grid = [["DEAD"] * 20 for _ in range(20)]
        grid[5][4:7] = ["ALIVE"] * 3
        self.send_editor_grid(grid)
        self.assertEqual(self.lab.active.latest, 1)
        self.button("Aplică configurația").click().run()
        self.assertEqual(self.lab.active.cursor, 0)
        self.assertEqual(self.lab.active.counts["ALIVE"], 3)
        self.button("Pas înainte").click().run()
        self.assertEqual(self.lab.active.counts["ALIVE"], 3)
        self.button("Resetare").click().run()
        self.assertEqual(self.lab.active.simulator.current_state, grid)
        self.button("Golește matricea").click().run()
        self.assertEqual(self.lab.active.counts["ALIVE"], 3)
        self.button("Aplică configurația").click().run()
        self.assertTrue(self.button("Pornește").disabled)
        self.assertFalse(self.app.exception)

    def test_visual_editor_three_state_drafts_survive_switch_and_resize(self):
        for slug, states in (("brians_brain", ["OFF", "FIRING", "DYING"]),
                             ("forest_fire", ["EMPTY", "TREE", "FIRE"])):
            self.app.radio(key="automaton").set_value(slug).run()
            self.app.radio(key=f"{slug}_source").set_value("Editor vizual").run()
            grid = [[states[0]] * 20 for _ in range(20)]
            grid[0][:3] = states
            self.send_editor_grid(grid)
            self.app.number_input(key=f"{slug}_editor_rows").set_value(7).run()
            self.app.number_input(key=f"{slug}_editor_columns").set_value(9).run()
            self.app.radio(key=f"{slug}_source").set_value("Aleatoare").run()
            self.app.radio(key=f"{slug}_source").set_value("Editor vizual").run()
            self.button("Aplică configurația").click().run()
            self.assertEqual(self.lab.active.displayed.height, 7)
            self.assertEqual(self.lab.active.displayed.width, 9)
            for active in states[1:]:
                self.assertEqual(self.lab.active.counts[active], 1)
            self.assertFalse(self.app.exception)

    def test_manual_history_reset_and_automaton_switch(self):
        self.assertEqual(self.lab.active.cursor, 0)
        self.assertTrue(self.button("Pas înapoi").disabled)
        self.button("Pas înainte").click().run()
        self.assertEqual((self.lab.active.cursor, self.lab.active.latest), (1, 1))
        self.button("Pas înainte").click().run()
        self.button("Pas înapoi").click().run()
        self.assertEqual((self.lab.active.cursor, self.lab.active.latest), (1, 2))
        history = next(slider for slider in self.app.slider if slider.label.startswith("Istoric"))
        history.set_value(0).run()
        self.assertEqual((self.lab.active.cursor, self.lab.active.latest), (0, 2))
        self.button("Pas înainte").click().run()
        self.assertEqual((self.lab.active.cursor, self.lab.active.latest), (1, 2))
        self.app.radio(key="automaton").set_value("brians_brain").run()
        self.assertEqual(self.lab.active.latest, 0)
        self.app.radio(key="automaton").set_value("game_of_life").run()
        self.assertEqual(self.lab.active.cursor, 1)
        self.button("Resetare").click().run()
        self.assertEqual((self.lab.active.cursor, self.lab.active.latest), (0, 0))
        self.assertFalse(self.app.exception)

    def test_widget_changes_do_not_advance_and_empty_matrix_disables_play(self):
        speed = next(slider for slider in self.app.slider if slider.label.startswith("Viteză"))
        speed.set_value(4.0).run()
        self.assertEqual(self.lab.active.latest, 0)
        self.assertEqual(self.lab.active.speed, 4)
        self.assertFalse(any(field.label == "Limită generații" for field in self.app.number_input))
        self.lab.active.replace([["ALIVE"]], "o celulă")
        self.app.run()
        self.button("Pas înainte").click().run()
        self.assertTrue(self.button("Pas înainte").disabled)
        self.assertTrue(self.button("Pornește").disabled)
        self.assertEqual(self.lab.active.latest, 1)
        self.assertFalse(self.app.exception)

    def test_apply_is_explicit_and_invalid_size_preserves_run(self):
        self.button("Pas înainte").click().run()
        rows = next(field for field in self.app.number_input if field.label == "Linii")
        rows.set_value(3)
        self.button("Aplică configurația").click().run()
        self.assertEqual(self.lab.active.latest, 1)
        self.assertTrue(self.app.error)
        rows = next(field for field in self.app.number_input if field.label == "Linii")
        rows.set_value(10)
        self.button("Aplică configurația").click().run()
        self.assertEqual(self.lab.active.latest, 0)
        self.assertEqual(self.lab.active.displayed.height, 10)
        self.assertFalse(self.app.exception)

    def test_random_game_of_life_continues_past_9_and_23_without_limit(self):
        experiment = self.lab.active
        experiment.replace(random_grid("game_of_life", 20, 20, 42), "seed 42")
        self.app.run()
        experiment.start(now=0)
        for generation in range(1, 25):
            experiment.tick(now=generation)
            self.app.run()
            self.assertTrue(experiment.running)
            self.assertFalse(self.app.exception)
        self.assertEqual(experiment.latest, 24)
        self.assertFalse(any(field.label == "Limită generații" for field in self.app.number_input))
        self.button("Pauză").click().run()
        self.assertFalse(experiment.running)
        self.assertFalse(self.app.exception)


if __name__ == "__main__":
    unittest.main()
