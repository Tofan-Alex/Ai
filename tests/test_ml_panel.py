"""Integrarea panoului NN prin Streamlit AppTest, fără animația aplicației."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cellab import automaton_to_dict
from cellab_ui.controller import LabSession
from cellab_ml.common import fingerprint

APP = '''
import streamlit as st
from cellab_ui.ml_panel import render_ml_panel
render_ml_panel(st.session_state["lab"].active)
'''


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Instalează Streamlit pentru testele UI.")
class MLPanelTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.lab = LabSession(self.root / "projects")
        self.addCleanup(self.lab.close)
        self.patch = patch("cellab_ui.ml_panel.ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.app = AppTest.from_string(APP, default_timeout=15)
        self.app.session_state["lab"] = self.lab

    def test_optional_panel_does_not_require_a_model(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        self.app.checkbox(key="ml_enabled").check().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.info)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("matplotlib"),
                         "Instalează dependențele ML pentru antrenarea din UI.")
    def test_mps_is_selectable_and_unavailable_gpu_is_reported_before_generating_data(self):
        self.app.run()
        self.app.checkbox(key="ml_enabled").check().run()
        device = self.app.selectbox(key="ml_train_device")
        self.assertEqual(device.value, "auto")
        self.assertIn("GPU Apple Silicon (MPS)", device.options)
        with patch("torch.backends.mps.is_available", return_value=False):
            device.set_value("mps")
            self.app.button(key="ml_train_submit").click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("GPU Metal", self.app.error[0].value)
        self.assertFalse((self.root / "datasets").exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Instalează PyTorch pentru comparația NN.")
    def test_comparison_preserves_project_and_rejects_incompatible_model(self):
        import torch
        from cellab_ml.model import TransitionCNN
        from cellab_ml.common import definition_for

        output = self.root / "ml_runs" / "model"
        output.mkdir(parents=True)
        definition = self.lab.active.definition

        def save_model(definition):
            model = TransitionCNN(definition, hidden=4)
            torch.save({"format_version": 1, "state_dict": model.state_dict(), "hidden": 4,
                        "automaton": automaton_to_dict(definition), "automaton_fingerprint": fingerprint(definition)},
                       output / "best.pt")

        save_model(definition)
        self.app.run()
        self.app.checkbox(key="ml_enabled").check().run()
        initial = self.lab.active.displayed
        history_length = len(self.lab.active.history)
        self.app.button(key="ml_compare").click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertEqual(self.app.metric[0].label, "Acuratețe NN la pasul afișat")
        self.assertEqual(initial, self.lab.active.displayed)
        self.assertEqual(history_length, len(self.lab.active.history))
        save_model(definition_for("forest_fire"))
        self.app.button(key="ml_compare").click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("altui automat", self.app.error[0].value)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("matplotlib"),
                         "Instalează dependențele ML pentru antrenarea din UI.")
    def test_custom_automaton_can_be_trained_compared_and_queried_from_ui(self):
        from cellab import AutomatonDefinition, Boundary, Neighborhood, Rule
        from cellab_ml.data import load_manifest

        definition = AutomatonDefinition(1, "Alternanță", ("A", "B"), Neighborhood(), Boundary("wrap"),
                                         (Rule("A", "B"), Rule("B", "A")), "keep")
        grid = [["A", "B", "A"], ["B", "A", "B"], ["A", "B", "A"]]
        self.app.run()
        self.app.checkbox(key="ml_enabled").check().run()
        self.app.radio(key="ml_source").set_value("Automat nou (JSON)").run()
        self.app.text_area(key="ml_definition").set_value(json.dumps(automaton_to_dict(definition)))
        self.app.text_area(key="ml_initial").set_value(json.dumps(grid)).run()
        self.assertFalse(self.app.error)
        self.app.number_input(key="ml_train_runs").set_value(6)
        self.app.number_input(key="ml_train_steps").set_value(3)
        self.app.number_input(key="ml_train_size").set_value(4)
        self.app.number_input(key="ml_train_epochs").set_value(1)
        self.app.selectbox(key="ml_train_device").set_value("cpu")
        original = self.lab.active.displayed
        history_length = len(self.lab.active.history)
        submit = next(button for button in self.app.button if button.label == "Generează, antrenează și evaluează")
        submit.click().run(timeout=45)
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        trained = self.app.session_state["ml_training_result"]
        self.assertTrue(Path(trained["checkpoint"]).is_file())
        _, loaded = load_manifest(trained["dataset"])
        self.assertEqual(loaded, definition)
        self.assertEqual(self.app.selectbox(key="ml_checkpoint").value, Path(trained["checkpoint"]))
        test_accuracy = next(metric for metric in self.app.metric if metric.label == "Acuratețe pe test")
        self.assertEqual(test_accuracy.value, f"{trained['evaluation']['one_step']['cnn']['cell_accuracy']:.2%}")
        self.app.button(key="ml_compare").click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.app.slider(key="ml_frame_5").set_value(0).run()
        step_accuracy = next(metric for metric in self.app.metric if metric.label == "Acuratețe NN la pasul afișat")
        self.assertEqual(step_accuracy.value, "100.00%")
        self.app.text_area(key="ml_target").set_value(json.dumps(grid)).run()
        answers = self.app.dataframe[-1].value
        self.assertEqual(len(answers), 5)
        self.assertIn("prima apariție la pasul 0", answers.iloc[-1]["Simulator exact"])
        self.assertIn("perioadă: 2", answers.iloc[3]["Simulator exact"])
        self.assertEqual(original, self.lab.active.displayed)
        self.assertEqual(history_length, len(self.lab.active.history))
        # An invalid target must not be interpreted as "never occurs".
        self.app.text_area(key="ml_target").set_value('[["A"]]').run()
        self.assertFalse(self.app.exception)
        self.assertIn("dimensiuni", self.app.error[0].value)
        # Saved test accuracy remains available without the training session.
        self.app.text_area(key="ml_target").set_value("")
        del self.app.session_state["ml_training_result"]
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any(metric.label == "Acuratețe pe test" for metric in self.app.metric))
        # Do not present scores computed for an older checkpoint as current.
        report_path = Path(trained["checkpoint"]).parent / "evaluation" / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["checkpoint_sha256"] = "outdated"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(any(metric.label == "Acuratețe pe test" for metric in self.app.metric))
        self.assertIn("nu corespunde", self.app.warning[0].value)


if __name__ == "__main__":
    unittest.main()
