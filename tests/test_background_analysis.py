"""Questions are independent of the visible horizon and resolve via cycles."""

import tempfile
import threading
import unittest
from pathlib import Path

from cellab import AutomatonDefinition, BinaryCodec, Boundary, Neighborhood, Rule, SimulationHistory, Simulator
from cellab_ml.analysis import TrajectoryAnalysis
from cellab_ui.playback import FramePlayback, PLAYBACK_RATES


def definition():
    return AutomatonDefinition(1, "Alternanță", ("A", "B"), Neighborhood(), Boundary("wrap"),
                               (Rule("A", "B"), Rule("B", "A")), "keep")


class AnalysisTests(unittest.TestCase):
    def test_completes_cycle_past_visible_horizon_and_resolves_large_y(self):
        automaton = definition()
        with tempfile.TemporaryDirectory() as temporary:
            source = SimulationHistory(Path(temporary) / "visual", automaton, buffer_size=2)
            initial = BinaryCodec(automaton).encode([["A", "A"]])
            source.append_binary(initial)
            source.close()  # No next-frame clicks at all.
            engine = Simulator(automaton, initial)
            calls = []

            def predict(state):
                calls.append(state)
                return engine._engine.advance(state)

            analysis = TrajectoryAnalysis(automaton, {"exact": source}, {"exact": predict})
            try:
                self.assertTrue(analysis.finished.wait(3))
                target = BinaryCodec(automaton).encode([["B", "B"]])
                answer = analysis.snapshot(10**12 + 1, "B", target)["exact"]
                self.assertEqual(answer["count"], 2)
                self.assertEqual(answer["state"], target)
                self.assertEqual(answer["cycle"], {"start": 0, "period": 2, "detected_at": 2})
                self.assertEqual(answer["occurrence"], 1)
                self.assertTrue(answer["stable_impossible"])
                unseen = BinaryCodec(automaton).encode([["A", "B"]])
                self.assertTrue(analysis.snapshot(0, "A", unseen)["exact"]["occurrence_impossible"])
                self.assertEqual(analysis.snapshot(10**12, "A")["exact"]["count"], 2)
                self.assertEqual(len(source), 1)
                self.assertEqual(len(calls), 2)
            finally:
                analysis.close()

    def test_pending_and_cancelled_queries_do_not_claim_impossibility(self):
        automaton = definition()
        release, started = threading.Event(), threading.Event()
        with tempfile.TemporaryDirectory() as temporary:
            source = SimulationHistory(Path(temporary) / "visual", automaton)
            initial = BinaryCodec(automaton).encode([["A"]])
            source.append_binary(initial)
            source.close()

            def slow_predict(state):
                started.set()
                release.wait(3)
                return state

            analysis = TrajectoryAnalysis(automaton, {"exact": source}, {"exact": slow_predict})
            try:
                self.assertTrue(started.wait(2))
                answer = analysis.snapshot(1000, "A", BinaryCodec(automaton).encode([["B"]]))["exact"]
                self.assertIsNone(answer["state"])
                self.assertIsNone(answer["cycle"])
                self.assertFalse(answer["occurrence_impossible"])
                analysis.stop()
                release.set()
                self.assertTrue(analysis.finished.wait(2))
                self.assertTrue(analysis.snapshot(1000, "A")["exact"]["cancelled"])
            finally:
                release.set()
                analysis.close()

    def test_known_cycle_requires_no_further_model_calls(self):
        automaton = definition()
        with tempfile.TemporaryDirectory() as temporary:
            history = SimulationHistory(Path(temporary) / "visual", automaton)
            simulator = Simulator(automaton, [["A"]], history)
            simulator.run_binary(2)
            history.close()

            def forbidden(state):
                raise AssertionError("Cycle already proves all future states")

            analysis = TrajectoryAnalysis(automaton, {"exact": history}, {"exact": forbidden})
            try:
                self.assertTrue(analysis.finished.wait(2))
                self.assertEqual(analysis.snapshot(999999999, "B")["exact"]["count"], 1)
                self.assertFalse(analysis.errors)
            finally:
                analysis.close()


class PlaybackTests(unittest.TestCase):
    def test_relative_clicks_use_current_cursor_and_clamp_at_ends(self):
        playback = FramePlayback()
        for _ in range(20):
            playback.move(1, 25)
        self.assertEqual(playback.frame, 20)
        for _ in range(30):
            playback.move(-1, 25)
        self.assertEqual(playback.frame, 0)
        playback.seek(999, 25)
        self.assertEqual(playback.frame, 25)

    def test_three_rates_pause_end_and_no_skipped_frames_after_delay(self):
        self.assertEqual(len(PLAYBACK_RATES), 3)
        for rate in PLAYBACK_RATES.values():
            playback = FramePlayback(frame=3)
            playback.set_rate(rate, now=0)
            playback.toggle(3, now=0)
            self.assertEqual(playback.frame, 0)
            self.assertFalse(playback.tick(3, now=.5 / rate))
            self.assertTrue(playback.tick(3, now=1 / rate))
            self.assertEqual(playback.frame, 1)
            playback.tick(3, now=100)
            self.assertEqual(playback.frame, 2)
            playback.tick(3, now=101)
            self.assertEqual(playback.frame, 3)
            self.assertFalse(playback.running)
