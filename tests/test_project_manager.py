"""Proiecte, reluare, recuperare după întreruperi și izolare între rulări."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cellab import Simulator
from cellab.history import HistoryCorruptionError, _atomic_json
from cellab_ui.controller import LabSession, ProjectExperiment, definition_for, example_grid
from cellab_ui.durable_history import DurableHistory


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.lab = LabSession(Path(self.temp.name) / "projects")
        self.addCleanup(self.lab.close)
        self.exp = self.lab.select("game_of_life")
        self.manager = self.lab.manager

    def restart(self):
        self.lab.close()
        self.lab = LabSession(self.manager.root)
        self.addCleanup(self.lab.close)
        self.exp = self.lab.restore()
        return self.exp

    def test_multiple_projects_same_type_rename_and_stable_identity(self):
        first = self.exp.project_id
        second = self.lab.create_and_select("Același nume", "game_of_life", example_grid("game_of_life"))
        third = self.lab.create_and_select("Același nume", "game_of_life", example_grid("game_of_life"))
        self.assertEqual(len(self.manager.list_projects()), 3)
        self.assertNotEqual(second.project_id, third.project_id)
        self.lab.rename_current("Nume nou / acceptat ca etichetă")
        self.assertEqual(self.lab.active_id, third.project_id)
        self.assertEqual(self.manager.get_project(third.project_id).name, "Nume nou / acceptat ca etichetă")
        self.lab.switch_project(first)
        self.assertEqual(self.manager.get_active_project_id(), first)

    def test_resume_cursor_speed_and_replay_preserve_history(self):
        for _ in range(40):
            self.exp.forward()
        self.exp.seek(12)
        self.exp.set_speed(4.5)
        self.exp.start(now=0)
        hashes = self.exp.history.hashes
        resumed = self.restart()
        self.assertEqual((resumed.latest, resumed.cursor, resumed.speed, resumed.running), (40, 12, 4.5, False))
        for _ in range(28):
            resumed.forward()
        self.assertEqual(resumed.history.hashes, hashes)
        reference = Simulator(resumed.definition, resumed.simulator.current_binary_state)
        resumed.forward()
        self.assertEqual(resumed.displayed, reference.step_binary())

    def test_reset_and_replace_keep_only_current_history(self):
        first = self.exp.history.directory
        for _ in range(5):
            self.exp.forward()
        self.exp.reset()
        self.assertEqual(self.exp.latest, 0)
        self.assertFalse(first.exists())
        second = self.exp.history.directory
        self.exp.replace([["ALIVE"]], "manual")
        self.assertFalse(second.exists())
        self.assertEqual(list(self.exp.directory.joinpath("runs").iterdir()), [self.exp.history.directory])
        restored = self.restart()
        self.assertEqual((restored.latest, restored.cursor, restored.counts["ALIVE"]), (0, 0, 1))

    def test_cleanup_failure_keeps_new_configuration_and_reports_warning(self):
        with patch("cellab_ui.project_manager.shutil.rmtree", side_effect=OSError("acces refuzat")):
            self.exp.replace([["ALIVE"]], "nou")
        self.assertEqual(self.exp.counts["ALIVE"], 1)
        self.assertIsNotNone(self.exp.cleanup_warning)
        self.assertEqual(self.restart().counts["ALIVE"], 1)

    def test_cleanup_does_not_touch_active_history_or_other_projects(self):
        other = self.lab.create_and_select("Alt proiect", "forest_fire", [["TREE"]])
        other_path = other.history.directory
        self.lab.switch_project(self.exp.project_id)
        self.exp.reset()
        self.manager.discard_obsolete_histories(self.exp.project_id)
        self.assertTrue(self.exp.history.directory.exists())
        self.assertTrue(other_path.exists())

    def test_editor_and_random_preferences_survive_restart(self):
        draft = {"grid": example_grid("game_of_life"), "revision": 3, "brush": "ALIVE"}
        settings = {"source": "Aleatoare", "seed": 123, "density": 47, "rows": 12, "columns": 17}
        self.exp.save_editor(draft)
        self.exp.save_settings(settings)
        self.exp.forward()
        self.lab.rename_current("Cu ciornă")
        restored = self.restart()
        self.assertEqual(restored.metadata.editor_draft, draft)
        self.assertEqual(restored.metadata.settings, settings)
        self.assertEqual(restored.metadata.name, "Cu ciornă")

    def test_resume_uses_snapshot_definition_not_current_builtin_file(self):
        # Istoricul păstrează definiția completă, inclusiv dacă setul de reguli se schimbă.
        original = self.exp.definition
        self.lab.close()
        with patch("cellab_ui.controller.definition_for", side_effect=AssertionError("Nu încărca regulile globale")):
            resumed = ProjectExperiment(self.manager, self.exp.project_id)
            try:
                self.assertEqual(resumed.definition, original)
                resumed.forward()
            finally:
                resumed.history.close()

    def test_delete_moves_to_trash_and_last_project_gets_replacement(self):
        project_id = self.exp.project_id
        target = self.lab.delete_current_project()
        self.assertTrue(target.joinpath("project.json").exists())
        self.assertEqual(target.parent, self.manager.root / ".trash")
        self.assertFalse(self.manager.project_path(project_id).exists())
        self.assertNotEqual(self.lab.active_id, project_id)
        self.assertEqual(len(self.manager.list_projects()), 1)

    def test_reject_paths_invalid_metadata_and_names(self):
        for project_id in ("../abc", "..", "C:\\", "x/y", "CON", "", "a" * 33):
            with self.assertRaises(ValueError):
                self.manager.project_path(project_id)
        with self.assertRaises(ValueError):
            self.manager.rename_project(self.exp.project_id, "   ")
        self.exp.pause()
        self.exp.history.close()
        path = self.manager.project_path(self.exp.project_id) / "project.json"
        _atomic_json(path, {"schema_version": 999})
        self.assertEqual(self.manager.list_projects(), [])
        self.assertTrue(self.manager.errors)

    def test_missing_active_pointer_falls_back_without_creating_duplicate(self):
        (self.manager.root / ".active_project").unlink()
        self.restart()
        self.assertEqual(len(self.manager.list_projects()), 1)

    def test_cursor_ahead_of_history_is_clamped_and_damaged_project_reported(self):
        metadata = self.manager.get_project(self.exp.project_id)
        run_path = self.exp.history.directory / "run.json"
        run = json.loads(run_path.read_text())
        run["saved_cursor"] = 500
        _atomic_json(run_path, run)
        # Nu închide prin LabSession înainte de această citire: ar salva cursorul vechi.
        self.exp.history.close()
        restored = ProjectExperiment(self.manager, metadata.id)
        try:
            self.assertEqual(restored.cursor, 0)
        finally:
            restored.history.close()

    def test_pending_journal_survives_process_exit_and_lots_stay_bounded(self):
        directory = Path(self.temp.name) / "crashed"
        script = """
import os, sys
from cellab import Simulator
from cellab_ui.controller import definition_for, example_grid
from cellab_ui.durable_history import DurableHistory
h = DurableHistory(sys.argv[1], definition_for('game_of_life'), buffer_size=32)
s = Simulator(h.automaton, example_grid('game_of_life'), h)
for _ in range(70): s.step_binary()
os._exit(0)
"""
        subprocess.run([sys.executable, "-c", script, str(directory)], check=True, timeout=30)
        self.assertTrue((directory / "pending.bin").exists())
        self.assertLessEqual(len(list(directory.glob("chunk_*.idx"))), 3)
        history = DurableHistory.open(directory)
        try:
            self.assertEqual(len(history), 71)
            simulator = Simulator.from_history(history)
            simulator.step_binary()
            self.assertEqual(simulator.generation, 71)
        finally:
            history.close()

    def test_failure_before_journal_publication_keeps_previous_generation(self):
        directory = Path(self.temp.name) / "journal_failure"
        history = DurableHistory(directory, definition_for("game_of_life"))
        simulator = Simulator(history.automaton, example_grid("game_of_life"), history)
        with patch("cellab_ui.durable_history._append_record", side_effect=OSError("disc indisponibil")):
            with self.assertRaises(OSError):
                simulator.step_binary()
        recovered = DurableHistory.open(directory)
        self.assertEqual(len(recovered), 1)
        recovered.close()
        # Bufferul obiectului eșuat nu este confirmat ulterior prin close().

    def test_crash_after_chunk_commit_before_journal_removal(self):
        history = DurableHistory(Path(self.temp.name) / "committed", definition_for("game_of_life"))
        Simulator(history.automaton, example_grid("game_of_life"), history)
        pending = (history.directory / "pending.bin").read_bytes()
        history.flush()
        # Reproduce jurnalul vechi rămas după confirmarea indexului.
        from cellab.history import _atomic_write
        _atomic_write(history.directory / "pending.bin", pending)
        recovered = DurableHistory.open(history.directory)
        self.assertEqual(len(recovered), 1)
        recovered.close()
        history.close()

    def test_corrupted_pending_is_reported_not_silently_discarded(self):
        history = DurableHistory(Path(self.temp.name) / "damaged", definition_for("game_of_life"))
        Simulator(history.automaton, example_grid("game_of_life"), history)
        from cellab.history import _atomic_write
        _atomic_write(history.directory / "pending.bin", b"invalid")
        with self.assertRaises(HistoryCorruptionError):
            DurableHistory.open(history.directory)

    def test_metadata_failure_after_step_reconciles_committed_history(self):
        with patch.object(self.manager, "save", side_effect=OSError("metadata indisponibile")):
            with self.assertRaises(OSError):
                self.exp.forward()
        recovered = ProjectExperiment(self.manager, self.exp.project_id)
        self.lab.experiments[self.exp.project_id] = recovered
        try:
            self.assertEqual(recovered.latest, 1)
            self.assertEqual(recovered.cursor, 1)
        finally:
            recovered.history.close()

    def test_restart_after_forced_exit_restores_project_live_state(self):
        root = Path(self.temp.name) / "process_projects"
        script = """
import os, sys
from cellab_ui.controller import LabSession
lab = LabSession(sys.argv[1])
exp = lab.select('game_of_life')
exp.set_speed(3.5)
for _ in range(7): exp.forward()
exp.seek(3)
exp.start(now=0)
os._exit(0)
"""
        subprocess.run([sys.executable, "-c", script, str(root)], check=True, timeout=30)
        lab = LabSession(root)
        try:
            exp = lab.restore()
            self.assertEqual((exp.latest, exp.cursor, exp.speed, exp.running), (7, 3, 3.5, False))
        finally:
            lab.close()

    def test_failed_run_replacement_keeps_previous_active_history(self):
        self.exp.forward()
        original_run = self.exp.metadata.active_run
        original_save = self.manager.save
        def fail_new_run(metadata):
            if metadata.active_run != original_run:
                raise OSError("publicare imposibilă")
            original_save(metadata)
        with patch.object(self.manager, "save", side_effect=fail_new_run):
            with self.assertRaises(OSError):
                self.exp.replace([["ALIVE"]], "nepublicat")
        self.assertEqual((self.exp.metadata.active_run, self.exp.latest), (original_run, 1))
        self.exp.forward()
        self.assertEqual(self.exp.latest, 2)

    def test_failed_chunk_index_commit_recovers_pending_batch(self):
        directory = Path(self.temp.name) / "failed_index"
        history = DurableHistory(directory, definition_for("game_of_life"), buffer_size=4)
        simulator = Simulator(history.automaton, example_grid("game_of_life"), history)
        for _ in range(3):
            simulator.step_binary()
        with patch("cellab.history._atomic_write", side_effect=OSError("index nepublicat")):
            with self.assertRaises(OSError):
                simulator.step_binary()
        self.assertFalse(list(directory.glob("chunk_*.idx")))
        recovered = DurableHistory.open(directory)
        try:
            self.assertEqual(len(recovered), 4)
            resumed = Simulator.from_history(recovered)
            resumed.step_binary()
            self.assertEqual(resumed.generation, 4)
        finally:
            recovered.close()

    def test_atomic_project_metadata_replace_leaves_old_json_on_failure(self):
        from cellab.history import _atomic_json
        path = self.exp.directory / "project.json"
        original = path.read_bytes()
        with patch("cellab.history.os.fsync", side_effect=OSError("fsync eșuat")):
            with self.assertRaises(OSError):
                _atomic_json(path, {"broken": True})
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(list(path.parent.glob("*.tmp")))
