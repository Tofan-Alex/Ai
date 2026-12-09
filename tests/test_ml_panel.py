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

    def navigate(self, frame, steps):
        """Send the same acknowledged command as the real browser component."""
        result = self.app.session_state["ml_result"][1]
        key = f"ml_frame_{steps}_navigation_{id(result)}"
        component = next(item for item in self.app.get('bidi_component') if key in item.proto.id)
        widgets = self.app._tree.get_widget_states()
        message = widgets.widgets.add()
        message.id = component.proto.id
        sequence = self.app.session_state[f"{key}_ack"] + 1
        message.json_value = json.dumps({"command": {"frame": frame, "sequence": sequence,
                                                      "rate": 6, "playing": False}})
        self.app._run(widgets)

    def player_data(self):
        component = next(item for item in self.app.get('bidi_component')
                         if 'buffered_comparison' in item.proto.component_name)
        return json.loads(component.proto.json)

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

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("matplotlib"),
                         "Instalează dependențele ML pentru antrenarea din UI.")
    def test_training_accepts_100_by_100_and_displays_oversized_combinations(self):
        from cellab_ml.data import load_manifest
        from cellab_ui.controller import example_grid

        slug = "brians_brain"
        self.lab.create_and_select("Test Brian’s Brain", slug, example_grid(slug))
        self.app.run()
        self.app.checkbox(key="ml_enabled").check().run()
        self.app.number_input(key="ml_train_size").set_value(100)
        self.app.number_input(key="ml_train_epochs").set_value(1)
        self.app.selectbox(key="ml_train_device").set_value("cpu")
        self.app.checkbox(key="ml_train_fixed_seed").check().run()
        self.app.button(key="ml_train_submit").click().run(timeout=90)
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        trained = self.app.session_state["ml_training_result"]
        manifest, _ = load_manifest(trained["dataset"])
        self.assertEqual(manifest["config"], {"runs": 60, "steps": 15, "size": 100, "seed": 42})
        config_path = Path(trained["checkpoint"]).with_name("config.json")
        self.assertLess(json.loads(config_path.read_text(encoding="utf-8"))["batch_size"], 32)
        self.assertGreater(trained["evaluation"]["test_pairs"], 0)

        self.app.number_input(key="ml_train_runs").set_value(20_000)
        self.app.number_input(key="ml_train_steps").set_value(1_000)
        self.app.number_input(key="ml_train_size").set_value(500)
        self.app.number_input(key="ml_train_epochs").set_value(2_000).run()
        self.assertTrue(self.app.button(key="ml_train_submit").proto.disabled)
        self.assertIn("256 000 000", self.app.warning[0].value)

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
        self.assertEqual(self.player_data()["maximum"], 5)
        self.assertFalse(self.player_data()["has_bayes"])
        self.assertEqual(initial, self.lab.active.displayed)
        self.assertEqual(history_length, len(self.lab.active.history))
        save_model(definition_for("forest_fire"))
        self.app.button(key="ml_compare").click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("altui automat", self.app.error[0].value)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("matplotlib"),
                         "Instalează dependențele ML pentru antrenarea din UI.")
    def test_trained_model_can_be_tested_on_simulator_generated_matrix_for_4000_steps(self):
        from cellab import BinaryCodec, Simulator
        from cellab_ml.common import to_array
        from cellab_ui.controller import example_grid, random_grid

        slug = "brians_brain"
        project = self.lab.create_and_select("Test Brian’s Brain", slug, example_grid(slug))
        original = project.displayed
        self.app.run()
        self.app.checkbox(key="ml_enabled").check().run()
        self.app.number_input(key="ml_train_runs").set_value(6)
        self.app.number_input(key="ml_train_steps").set_value(3)
        self.app.number_input(key="ml_train_size").set_value(6)
        self.app.number_input(key="ml_train_epochs").set_value(1)
        self.app.selectbox(key="ml_train_device").set_value("cpu")
        self.app.button(key="ml_train_submit").click().run(timeout=45)
        trained = self.app.session_state["ml_training_result"]
        self.assertEqual(self.app.selectbox(key="ml_checkpoint").value, Path(trained["checkpoint"]))

        self.app.radio(key="ml_test_source").set_value("Matrice aleatoare").run()
        self.app.number_input(key="ml_test_rows").set_value(100)
        self.app.number_input(key="ml_test_columns").set_value(100)
        self.app.number_input(key="ml_test_seed").set_value(27)
        self.app.slider(key=f"ml_test_density_{slug}").set_value(30)
        self.app.button(key="ml_generate_test").click().run()
        self.assertFalse(self.app.error)
        self.app.number_input(key="ml_steps").set_value(4000)
        self.app.button(key="ml_compare").click().run(timeout=45)
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        _, result = self.app.session_state["ml_result"]
        self.addCleanup(result.close)
        expected = BinaryCodec(project.definition).encode(random_grid(slug, 100, 100, 27, .30))
        for history in (result.exact, result.predicted):
            self.assertEqual(history.persisted_count, 4001)
            self.assertEqual(history.buffered_count, 0)
            self.assertTrue(any(history.directory.glob("chunk_*.bin")))
            self.assertEqual(history.get_binary_state(0), expected)
        self.assertIsNotNone(result.bayes)
        self.assertEqual(result.bayes.persisted_count, 4001)
        self.assertEqual(result.bayes.get_binary_state(0), expected)
        final_exact = result.exact.get_binary_state(4000)
        final_prediction = result.predicted.get_binary_state(4000)
        self.assertEqual(final_exact, Simulator(project.definition, expected).run_binary(4000))
        self.assertEqual(result.rows[-1]["step"], 4000)
        expected_accuracy = (to_array(final_exact) == to_array(final_prediction)).mean()
        data = self.player_data()
        packet = next(p for p in data["windows"] if p["start"] <= 4000 < p["start"] + p["count"])
        row = packet["rows"][4000 - packet["start"]]
        self.assertEqual(row["cell_accuracy"], expected_accuracy)
        expected_bayes_accuracy = (to_array(final_exact) == to_array(result.bayes.get_binary_state(4000))).mean()
        self.assertEqual(row["bayes_cell_accuracy"], expected_bayes_accuracy)
        self.assertEqual(self.app.session_state["ml_frame_4000"], 4000)
        self.navigate(125, 4000)
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state["ml_frame_4000"], 125)
        self.navigate(3999, 4000)
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state["ml_frame_number_4000"], 3999)
        self.app.number_input(key="ml_test_seed").set_value(28).run()
        self.assertFalse(any('buffered_comparison' in item.proto.component_name for item in self.app.get('bidi_component')))
        self.app.button(key="ml_generate_test").click().run()
        self.assertNotEqual(self.app.session_state["ml_generated_test"][2], expected)
        self.app.number_input(key="ml_steps").set_value(5)
        self.app.button(key="ml_compare").click().run()
        self.assertFalse(self.app.error)
        self.assertFalse(result.exact.directory.exists())
        self.addCleanup(self.app.session_state["ml_result"][1].close)
        self.assertEqual(project.displayed, original)
        self.assertEqual(project.latest, 0)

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
        self.assertFalse(self.app.checkbox(key="ml_train_fixed_seed").value)
        self.assertTrue(self.app.number_input(key="ml_train_seed").proto.disabled)
        original = self.lab.active.displayed
        history_length = len(self.lab.active.history)
        submit = next(button for button in self.app.button if button.label == "Generează, antrenează și evaluează")
        submit.click().run(timeout=45)
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        trained = self.app.session_state["ml_training_result"]
        self.assertTrue(Path(trained["checkpoint"]).is_file())
        self.assertTrue((Path(trained["checkpoint"]).parent / "naive_bayes.npz").is_file())
        self.assertTrue(any("Validation CNN" in metric.label for metric in self.app.metric))
        self.assertTrue(any("Validation Naive Bayes" in metric.label for metric in self.app.metric))
        manifest, loaded = load_manifest(trained["dataset"])
        self.assertEqual(loaded, definition)
        self.assertEqual(manifest["config"]["seed"], trained["seed"])
        self.assertIn(f"Seed folosit {trained['seed']}", self.app.success[0].value)
        self.assertEqual(self.app.selectbox(key="ml_checkpoint").value, Path(trained["checkpoint"]))
        test_accuracy = next(metric for metric in self.app.metric if metric.label == "Acuratețe pe test")
        self.assertEqual(test_accuracy.value, f"{trained['evaluation']['one_step']['cnn']['cell_accuracy']:.2%}")
        import streamlit as st
        import csv
        from io import StringIO
        downloads, curves = {}, []
        original_download, original_chart = st.download_button, st.line_chart

        def capture_download(label, data, *args, **kwargs):
            downloads[label] = data
            return original_download(label, data, *args, **kwargs)

        def capture_chart(data, *args, **kwargs):
            curves.append(data)
            return original_chart(data, *args, **kwargs)

        with patch("streamlit.download_button", side_effect=capture_download), \
                patch("streamlit.line_chart", side_effect=capture_chart):
            self.app.button(key="ml_compare").click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        csv_rows = list(csv.DictReader(StringIO(downloads["Descarcă rezultatele CSV"])))
        self.assertIn("bayes_cell_accuracy", csv_rows[0])
        self.assertIn("bayes_one_step_accuracy", csv_rows[0])
        self.assertEqual(len(csv_rows), 5)
        self.assertIn("Evoluție Naive Bayes autonomă", curves[0])
        self.assertIn("Evoluție NN autonomă", curves[0])
        self.addCleanup(self.app.session_state["ml_result"][1].close)
        comparison = self.app.session_state["ml_result"][1]
        self.assertIsNotNone(comparison.bayes)
        self.assertIn("bayes_one_step_accuracy", comparison.rows[0])
        self.app.number_input(key="ml_query_step").set_value(10**12 - 1).run()
        self.assertFalse(self.app.exception)
        query_rows = self.app.dataframe[-1].value
        count_row = query_rows.iloc[2]
        # Exact alternating automaton resolves this beyond the five visual frames.
        self.assertEqual(count_row["Simulator exact"], "4")
        self.assertEqual(len(comparison.exact), 6)
        self.assertEqual(self.app.session_state["ml_frame_5"], 5)
        with patch("streamlit.download_button", side_effect=capture_download):
            self.app.number_input(key="ml_matrix_query_step").set_value(17).run()
        query_rows = self.app.dataframe[-1].value
        self.assertIn("17 pași", query_rows.iloc[0]["Întrebare"])
        self.assertIn(str(10**12 - 1), query_rows.iloc[2]["Întrebare"])
        self.assertEqual(query_rows.iloc[2]["Simulator exact"], "4")
        from cellab import Simulator
        expected_matrix = Simulator(definition, grid).run(17)
        self.assertEqual(json.loads(downloads["Descarcă matricea · Simulator exact"]), expected_matrix)
        self.assertEqual(self.app.number_input(key="ml_steps").value, 5)
        self.assertEqual(self.app.session_state["ml_frame_5"], 5)
        self.navigate(0, 5)
        self.assertEqual(self.player_data()["frame"], 0)
        import base64
        initial_packet = self.player_data()["windows"][0]
        frames = initial_packet["frames"]
        self.assertEqual(base64.b64decode(frames['exact'])[:9], base64.b64decode(frames['cnn'])[:9])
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
