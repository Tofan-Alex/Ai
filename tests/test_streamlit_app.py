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

    @property
    def scope(self):
        return self.lab.active_id

    def select_automaton(self, slug):
        project = self.lab.select(slug)
        self.app.selectbox(key="project_selector").set_value(project.project_id).run()

    def restart_app(self):
        from streamlit.testing.v1 import AppTest
        root = self.lab.directory
        self.lab.close()
        self.lab = LabSession(root)
        self.addCleanup(self.lab.close)
        self.app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
        self.app.session_state["lab"] = self.lab
        self.app.run()
        self.assertFalse(self.app.exception)

    def test_project_crud_dialog_rename_selection_delete(self):
        original = self.lab.active_id
        self.button("Proiect nou").click().run()
        name = next(field for field in self.app.text_input if field.label == "Numele proiectului")
        name.set_value("Al doilea Game of Life").run()
        self.button("Creează proiectul").click().run()
        self.assertFalse(self.app.exception)
        created = self.lab.active_id
        self.assertNotEqual(created, original)
        self.assertEqual(len(self.lab.manager.list_projects()), 2)
        rename = next(field for field in self.app.text_input if field.label == "Nume")
        rename.set_value("Redenumit")
        self.button("Redenumește").click().run()
        self.assertEqual(self.lab.active.metadata.name, "Redenumit")
        self.app.selectbox(key="project_selector").set_value(original).run()
        self.assertEqual(self.lab.active_id, original)
        self.app.selectbox(key="project_selector").set_value(created).run()
        self.assertTrue(self.button("Șterge proiectul").disabled)
        self.app.checkbox(key=f"delete_confirm_{created}").check().run()
        self.button("Șterge proiectul").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.lab.active_id, original)
        self.assertEqual(len(list(self.lab.directory.joinpath(".trash").iterdir())), 1)

    def test_experiment_opens_separate_screen_and_returns_to_same_simulation(self):
        self.assertFalse(any(widget.key == "ml_enabled" for widget in self.app.checkbox))
        self.button("Pas înainte").click().run()
        self.button("Pas înainte").click().run()
        self.button("Pas înapoi").click().run()
        initial = self.lab.active.displayed
        cursor, latest = self.lab.active.cursor, self.lab.active.latest
        self.button("Pornește").click().run()
        self.assertTrue(self.lab.active.running)
        self.app.button(key="open_experiment").click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.lab.active.running)
        self.assertEqual(self.app.title[0].value, "Experiment NN")
        self.assertFalse(any(button.label == "Pornește" for button in self.app.button))
        self.assertFalse(any(field.label == "Sursă" for field in self.app.radio))
        self.assertFalse(any(widget.key == "ml_enabled" for widget in self.app.checkbox))
        self.assertEqual(initial, self.lab.active.displayed)
        self.assertEqual((cursor, latest), (self.lab.active.cursor, self.lab.active.latest))
        if importlib.util.find_spec("torch"):
            self.app.number_input(key="ml_train_runs").set_value(12).run()
            self.app.radio(key="ml_source").set_value("Automat nou (JSON)").run()
            definition_text = self.app.text_area(key="ml_definition").value
        self.app.button(key="back_to_simulator").click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.title)
        self.assertFalse(any(button.key == "ml_compare" for button in self.app.button))
        self.assertFalse(self.lab.active.running)
        self.assertEqual(initial, self.lab.active.displayed)
        self.assertEqual((cursor, latest), (self.lab.active.cursor, self.lab.active.latest))
        self.app.button(key="open_experiment").click().run()
        self.assertFalse(self.app.exception)
        if importlib.util.find_spec("torch"):
            self.assertEqual(self.app.number_input(key="ml_train_runs").value, 12)
            self.assertEqual(self.app.radio(key="ml_source").value, "Automat nou (JSON)")
            self.assertEqual(self.app.text_area(key="ml_definition").value, definition_text)

    def test_refresh_restores_editor_random_controls_and_cursor(self):
        scope = self.scope
        self.app.radio(key=f"{scope}_source").set_value("Editor vizual").run()
        grid = [["DEAD"] * 20 for _ in range(20)]
        grid[3][4] = "ALIVE"
        self.send_editor_grid(grid)
        self.app.radio(key=f"{scope}_source").set_value("Aleatoare").run()
        self.app.number_input(key=f"{scope}_seed").set_value(123).run()
        next(slider for slider in self.app.slider if slider.label == "Celule active (%)").set_value(31).run()
        self.button("Pas înainte").click().run()
        self.button("Pas înainte").click().run()
        self.button("Pas înapoi").click().run()
        next(slider for slider in self.app.slider if slider.label.startswith("Viteză")).set_value(4.0).run()
        self.restart_app()
        self.assertEqual((self.lab.active.cursor, self.lab.active.latest, self.lab.active.speed), (1, 2, 4.0))
        self.assertEqual(self.app.radio(key=f"{scope}_source").value, "Aleatoare")
        self.assertEqual(self.app.number_input(key=f"{scope}_seed").value, 123)
        self.assertEqual(next(slider for slider in self.app.slider if slider.label == "Celule active (%)").value, 31)
        self.app.radio(key=f"{scope}_source").set_value("Editor vizual").run()
        self.assertEqual(self.app.session_state[f"{scope}_matrix_draft"]["grid"], grid)

    def test_reset_has_no_run_selector_and_replaces_history(self):
        self.button("Pas înainte").click().run()
        old_history = self.lab.active.history.directory
        self.button("Resetare").click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(any(widget.label == "Rulare" for widget in self.app.selectbox))
        self.assertEqual((self.lab.active.latest, self.lab.active.cursor), (0, 0))
        self.assertFalse(old_history.exists())

    def send_editor_grid(self, grid):
        # AppTest nu are încă un widget dedicat componentelor v2. Simulăm mesajul
        # clientului, trecând prin deserializarea și callbackul reale Streamlit.
        component = next(item for item in self.app.get('bidi_component') if '_editor_cells_' in item.proto.id)
        states = self.app._tree.get_widget_states()
        state = states.widgets.add()
        state.id = component.proto.id
        draft = self.app.session_state[f'{self.scope}_matrix_draft']
        codes = self.lab.active.definition.states
        width = len(grid[0])
        cells = [[row * width + column, codes.index(value)]
                 for row, line in enumerate(grid) for column, value in enumerate(line)
                 if value != draft['grid'][row][column]]
        state.json_value = json.dumps({'changes': {'revision': draft['revision'], 'sequence': 1, 'cells': cells}})
        self.app._run(states)
        self.assertFalse(self.app.exception)

    def test_visual_editor_applies_clicks_only_on_submit_and_resets(self):
        self.button("Pas înainte").click().run()
        self.app.radio(key=f"{self.scope}_source").set_value("Editor vizual").run()
        self.assertFalse(self.app.exception)
        self.assertNotIn("Fișier JSON", self.app.radio(key=f"{self.scope}_source").options)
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
            project = self.lab.select(slug)
            self.app.session_state["pending_project"] = project.project_id
            self.app.run()
            self.app.radio(key=f"{self.scope}_source").set_value("Editor vizual").run()
            grid = [[states[0]] * 20 for _ in range(20)]
            grid[0][:3] = states
            self.send_editor_grid(grid)
            self.app.number_input(key=f"{self.scope}_editor_rows").set_value(7).run()
            self.app.number_input(key=f"{self.scope}_editor_columns").set_value(9).run()
            self.app.radio(key=f"{self.scope}_source").set_value("Aleatoare").run()
            self.app.radio(key=f"{self.scope}_source").set_value("Editor vizual").run()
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
        history = next(item for item in self.app.get('bidi_component') if 'history_cursor' in item.proto.component_name)
        widgets = self.app._tree.get_widget_states()
        message = widgets.widgets.add()
        message.id = history.proto.id
        message.json_value = json.dumps({'command': {'frame': 0, 'sequence': 1}})
        self.app._run(widgets)
        self.assertEqual((self.lab.active.cursor, self.lab.active.latest), (0, 2))
        for _ in range(3):
            self.app.run()
            self.assertEqual((self.lab.active.cursor, self.lab.active.latest), (0, 2))
        self.button("Pas înainte").click().run()
        self.assertEqual((self.lab.active.cursor, self.lab.active.latest), (1, 2))
        project = self.lab.select("brians_brain")
        self.app.session_state["pending_project"] = project.project_id
        self.app.run()
        self.assertEqual(self.lab.active.latest, 0)
        project = self.lab.select("game_of_life")
        self.app.selectbox(key="project_selector").set_value(project.project_id).run()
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

    def test_high_speed_and_independent_display_controls(self):
        speed = next(slider for slider in self.app.slider if slider.label.startswith('Viteză'))
        self.assertEqual(speed.proto.max, 50)
        speed.set_value(50.0).run()
        next(slider for slider in self.app.slider if slider.label.startswith('Afișare')).set_value(5).run()
        self.assertEqual((self.lab.active.speed, self.lab.active.display_fps), (50, 5))
        self.assertEqual(self.lab.active.latest, 0)
        self.restart_app()
        self.assertEqual((self.lab.active.speed, self.lab.active.display_fps), (50, 5))
        self.assertFalse(self.app.exception)

    def test_running_speed_changes_and_presets_never_request_full_rerun(self):
        import streamlit as st
        from unittest.mock import patch

        self.assertEqual(next(s for s in self.app.slider if s.label.startswith('Viteză')).value, 2.)
        self.assertEqual(next(s for s in self.app.slider if s.label.startswith('Afișare')).value, 10)
        self.button("Pornește").click().run()
        with patch("streamlit.rerun", wraps=st.rerun) as rerun:
            for value in (8., 50., 2., 24.):
                next(s for s in self.app.slider if s.label.startswith('Viteză')).set_value(value).run()
                self.assertFalse(self.app.exception)
                self.assertEqual(self.lab.active.speed, value)
                self.assertTrue(self.lab.active.running)
            self.app.radio(key=f"{self.scope}_playback_preset").set_value("Foarte rapidă").run()
            self.assertEqual((self.lab.active.speed, self.lab.active.display_fps), (50., 30))
            rerun.assert_not_called()
        self.button("Pauză").click().run()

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
