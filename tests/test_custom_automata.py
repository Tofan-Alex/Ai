"""Custom projects preserve arbitrary states/rules through UI and restart."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from cellab import AutomatonDefinition, Boundary, Neighborhood, Rule, Simulator, automaton_to_dict
from cellab_ui.controller import LabSession, random_grid


def custom_definition():
    return AutomatonDefinition(1, "Ciclu în trei stări", ("A", "B", "C"), Neighborhood("moore", 2),
                               Boundary("wrap"), (Rule("A", "B"), Rule("B", "C"), Rule("C", "A")), "keep")


class CustomProjectTests(unittest.TestCase):
    def test_create_advance_edit_and_restart_without_builtin_rules(self):
        with tempfile.TemporaryDirectory() as temporary:
            lab = LabSession(temporary)
            definition = custom_definition()
            exp = lab.create_and_select("Custom", "custom", [["A", "B"]], definition=definition)
            exp.forward()
            self.assertEqual(exp.simulator.current_state, [["B", "C"]])
            exp.replace([["A", "A"]], "edit", definition=replace(definition, name="Edited"))
            self.assertTrue(exp.can_forward)  # A uniform first-state world can evolve.
            exp.forward()
            project_id = exp.project_id
            lab.close()
            with patch("cellab_ui.controller.definition_for", side_effect=AssertionError("builtin lookup")):
                reopened = LabSession(temporary)
                try:
                    exp = reopened.restore()
                    self.assertEqual(exp.project_id, project_id)
                    self.assertEqual(exp.definition.name, "Edited")
                    self.assertEqual(exp.displayed, exp.simulator.current_binary_state)
                    self.assertEqual(exp.simulator.current_state, [["B", "B"]])
                    self.assertEqual(exp.metadata.editor_draft["grid"], [["A", "A"]])
                finally:
                    reopened.close()

    def test_random_custom_matrix_uses_every_declared_state_reproducibly(self):
        definition = custom_definition()
        first = random_grid("custom", 30, 20, 42, .6, definition=definition)
        self.assertEqual(first, random_grid("custom", 30, 20, 42, .6, definition=definition))
        self.assertEqual({cell for row in first for cell in row}, set(definition.states))
        self.assertEqual(random_grid("custom", 1, 2, 0, 0, definition=definition), [["A", "A"]])

    def test_invalid_definition_does_not_replace_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            lab = LabSession(temporary)
            try:
                exp = lab.create_and_select("Custom", "custom", [["A"]], definition=custom_definition())
                original = exp.history.directory
                with self.assertRaises(ValueError):
                    exp.replace([["A"]], "invalid", definition=replace(exp.definition, default="UNKNOWN"))
                self.assertEqual(exp.history.directory, original)
                self.assertFalse(exp.history.closed)
            finally:
                lab.close()


class CustomUITests(unittest.TestCase):
    def test_custom_creation_edit_export_and_resume(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as temporary:
            lab = LabSession(temporary)
            try:
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=30)
                app.session_state["lab"] = lab
                app.run()
                next(b for b in app.button if b.label == "Proiect nou").click().run()
                next(s for s in app.selectbox if s.label == "Tipul automatului").set_value("custom").run()
                app.text_area(key="new_custom_definition").set_value(json.dumps(automaton_to_dict(custom_definition()))).run()
                self.assertFalse(app.exception)
                next(b for b in app.button if b.label == "Creează proiectul").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                exp = lab.active
                self.assertEqual(exp.slug, "custom")
                self.assertEqual(exp.definition, custom_definition())
                self.assertNotIn("Exemplu inclus", app.radio(key=f"{exp.project_id}_source").options)
                app.radio(key=f"{exp.project_id}_source").set_value("Editor vizual").run()
                self.assertFalse(app.exception)
                changed = replace(exp.definition, states=("X", "Y"), rules=(Rule("X", "Y"),), default="keep")
                key = f"{exp.project_id}_definition"
                app.text_area(key=key).set_value(json.dumps(automaton_to_dict(changed))).run()
                app.button(key=f"{key}_apply").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(exp.definition, changed)
                self.assertEqual(exp.latest, 0)
                next(b for b in app.button if b.label == "Pas înainte").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(exp.simulator.current_state[0][0], "Y")
                self.assertTrue(any(x.key == "export_automaton" for x in app.get("download_button")))
                project_id = exp.project_id
                lab.close()
                lab = LabSession(temporary)
                self.assertEqual(lab.restore().project_id, project_id)
                self.assertEqual(lab.active.definition, changed)
            finally:
                lab.close()
