"""Comenzile de salvare, reluare și slideshow folosesc același istoric."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cellab import SimulationHistory
from demo import main


class DemoHistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "history"

    def run_cli(self, arguments):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(arguments), 0)
        return output.getvalue()

    def create_history(self):
        return self.run_cli(["--history", str(self.directory), "--buffer-size", "2", "--steps", "4"])

    def test_save_flushes_final_batch(self):
        output = self.create_history()
        self.assertIn("Generația 4", output)
        self.assertIn("perioadă 2", output)
        with SimulationHistory.open(self.directory) as history:
            self.assertEqual(len(history), 5)
            self.assertEqual(history.persisted_count, 5)

    def test_resume_advances_from_last_generation(self):
        self.create_history()
        output = self.run_cli(["--resume", str(self.directory), "--steps", "3"])
        self.assertIn("Generația 4", output)
        self.assertIn("Generația 7", output)
        self.assertNotIn("Generația 0", output)
        with SimulationHistory.open(self.directory) as history:
            self.assertEqual(len(history), 8)

    def test_replay_streams_saved_frames_without_running_simulator_or_writing(self):
        self.create_history()
        before = {path.name: path.stat().st_mtime_ns for path in self.directory.iterdir()}
        with patch("demo.Simulator", side_effect=AssertionError("Replay must not simulate")):
            with patch("demo.time.sleep") as sleep:
                output = self.run_cli(["--replay", str(self.directory), "--delay", "0.25"])
        positions = [output.index(f"Generația {generation}") for generation in range(5)]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(sleep.call_count, 4)
        self.assertTrue(all(call.args == (0.25,) for call in sleep.call_args_list))
        after = {path.name: path.stat().st_mtime_ns for path in self.directory.iterdir()}
        self.assertEqual(before, after)

    def test_zero_delay_does_not_sleep(self):
        self.create_history()
        with patch("demo.time.sleep") as sleep:
            self.run_cli(["--replay", str(self.directory), "--delay", "0"])
        sleep.assert_not_called()

    def test_replay_one_generation(self):
        self.create_history()
        output = self.run_cli(["--replay", str(self.directory), "--generation", "3", "--delay", "0"])
        self.assertIn("Generația 3", output)
        self.assertNotIn("Generația 0", output)
        self.assertNotIn("Generația 2", output)
        self.assertNotIn("Generația 4", output)

    def test_replay_nonexistent_generation_is_rejected(self):
        self.create_history()
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as context:
                main(["--replay", str(self.directory), "--generation", "5", "--delay", "0"])
        self.assertEqual(context.exception.code, 2)

    def test_existing_history_is_not_overwritten(self):
        self.create_history()
        before = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as context:
                main(["--history", str(self.directory)])
        self.assertEqual(context.exception.code, 2)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.directory.iterdir()})

    def test_invalid_buffer_size_or_delay_is_rejected_before_creating_history(self):
        for option, value in (
            ("--buffer-size", "0"), ("--buffer-size", "-1"),
            ("--buffer-size", "1.5"), ("--delay", "nan"),
            ("--delay", "inf"), ("--delay", "-0.1"),
        ):
            with self.subTest(option=option, value=value):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as context:
                        main(["--history", str(self.directory), option, value])
                self.assertEqual(context.exception.code, 2)
                self.assertFalse(self.directory.exists())


if __name__ == "__main__":
    unittest.main()
