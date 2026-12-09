"""Bounded playback packets preserve exact bytes and step metrics."""

import base64
import unittest
from types import SimpleNamespace

from cellab import BinaryState
from cellab_ui.comparison_player import player_window


class SyntheticHistory:
    def __init__(self, height=2, width=3):
        self.height, self.width = height, width

    def get_binary_state(self, frame):
        return BinaryState(self.height, self.width, bytes([frame % 2]) * self.height * self.width)


class PlayerWindowTests(unittest.TestCase):
    def comparison(self, height=2, width=3):
        return SimpleNamespace(exact=SyntheticHistory(height, width), predicted=SyntheticHistory(height, width),
                               bayes=SyntheticHistory(height, width),
                               rows=[{"step": i, "cell_accuracy": 1., "one_step_accuracy": 1.} for i in range(1, 4001)])

    def test_packets_preserve_frames_and_cache_seek_results(self):
        comparison = self.comparison()
        first = player_window(comparison, 0)
        self.assertIsNone(first["rows"][0])
        self.assertIs(first, player_window(comparison, 25))
        last = player_window(comparison, 4000)
        self.assertEqual(last["start"] + last["count"], 4001)
        payload = base64.b64decode(last["frames"]["exact"])
        for offset in range(last["count"]):
            frame = last["start"] + offset
            self.assertEqual(payload[offset * 6:(offset + 1) * 6], comparison.exact.get_binary_state(frame).data)
            self.assertEqual(last["rows"][offset]["step"], frame)
        for frame in range(0, 4001, 100):
            player_window(comparison, frame)
        self.assertLessEqual(len(comparison._player_windows), 4)

    def test_large_world_packets_have_a_bounded_transfer_size(self):
        packet = player_window(self.comparison(128, 128), 1000)
        raw_size = sum(len(base64.b64decode(value)) for value in packet["frames"].values())
        self.assertLessEqual(raw_size, 1_000_000)
        self.assertGreaterEqual(packet["count"], 4)
