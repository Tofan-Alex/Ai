"""Echivalență cu o implementare scalară și integritatea optimizărilor."""

import hashlib
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from cellab import (BinaryCodec, Boundary, Neighborhood, NeighborCondition, Rule,
                    Simulator, HistoryCorruptionError)
from cellab.history import CHUNK_HEADER, CHUNK_MAGIC, _atomic_write
from cellab_ui.canvas import canvas_payload
from cellab_ui.controller import MAX_SIDE, LabSession, definition_for, example_grid
from cellab_ui.durable_history import DurableHistory


def scalar_step(grid, definition):
    """Referință independentă: nume de stări și numărare scalară explicită."""
    height, width = len(grid), len(grid[0])
    output = []
    for row in range(height):
        line = []
        for column in range(width):
            neighbors = []
            radius = definition.neighborhood.radius
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if (dr, dc) == (0, 0):
                        continue
                    r, c = row + dr, column + dc
                    if definition.boundary.type == 'wrap':
                        neighbors.append(grid[r % height][c % width])
                    else:
                        neighbors.append(grid[r][c] if 0 <= r < height and 0 <= c < width
                                         else definition.boundary.outside_state)
            value = grid[row][column] if definition.default == 'keep' else definition.default
            for rule in definition.rules:
                if rule.current_state != grid[row][column]:
                    continue
                condition = rule.neighbors
                if condition is not None:
                    count = neighbors.count(condition.state)
                    if condition.count is not None and count != condition.count:
                        continue
                    if condition.count_in is not None and count not in condition.count_in:
                        continue
                    if condition.min is not None and count < condition.min:
                        continue
                    if condition.max is not None and count > condition.max:
                        continue
                value = rule.next_state
                break
            line.append(value)
        output.append(line)
    return output


class VectorTests(unittest.TestCase):
    def test_random_generic_rules_match_scalar_reference(self):
        rng = random.Random(971)
        base = definition_for('forest_fire')
        for case in range(90):
            radius = rng.choice((1, 2, 4))
            maximum = (radius * 2 + 1) ** 2 - 1
            rules = []
            for _ in range(8):
                state = rng.choice(base.states)
                condition = rng.choice((
                    None, NeighborCondition(state, count=rng.randrange(maximum + 1)),
                    NeighborCondition(state, count_in=(0, 1, maximum)),
                    NeighborCondition(state, min=1, max=maximum // 2),
                    NeighborCondition(state, max=0), NeighborCondition(state, min=2),
                ))
                rules.append(Rule(rng.choice(base.states), rng.choice(base.states), condition))
            definition = replace(base, rules=tuple(rules), neighborhood=Neighborhood(radius=radius),
                                 boundary=Boundary('wrap') if case % 2 else Boundary('fixed', rng.choice(base.states)),
                                 default=rng.choice((*base.states, 'keep')))
            height, width = rng.randrange(1, 6), rng.randrange(1, 7)
            grid = [[rng.choice(base.states) for _ in range(width)] for _ in range(height)]
            simulator = Simulator(definition, grid)
            for generation in range(4):
                with self.subTest(case=case, generation=generation):
                    grid = scalar_step(grid, definition)
                    self.assertEqual(simulator.step(), grid)

    def test_counter_does_not_overflow_and_binary_widths_work(self):
        base = definition_for('game_of_life')
        for count in (2, 257, 65537):
            states = tuple(f'S{i}' for i in range(count))
            definition = replace(base, states=states, boundary=Boundary('wrap'),
                neighborhood=Neighborhood(radius=9), default='keep',
                rules=(Rule(states[-1], states[0], NeighborCondition(states[-1], count=360)),))
            self.assertEqual(Simulator(definition, [[states[-1]]]).step(), [[states[0]]])

    def test_snapshots_stay_immutable_when_work_buffers_are_reused(self):
        simulator = Simulator(definition_for('game_of_life'), example_grid('game_of_life'))
        first = simulator.step_binary()
        snapshot = first.data
        simulator.run_binary(8)
        self.assertEqual(first.data, snapshot)
        self.assertIsNot(first.data, simulator.current_binary_state.data)

    def test_canvas_payload_is_compact_at_new_maximum(self):
        definition = definition_for('game_of_life')
        state = BinaryCodec(definition).encode([['DEAD'] * MAX_SIDE for _ in range(MAX_SIDE)])
        payload = canvas_payload(state, definition, 0)
        self.assertEqual((payload['width'], payload['height']), (MAX_SIDE, MAX_SIDE))
        self.assertLess(len(payload['pixels']), MAX_SIDE * MAX_SIDE * 1.34)


class OptimizedHistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / 'history'
        self.definition = definition_for('game_of_life')

    def create(self):
        history = DurableHistory(self.directory, self.definition, buffer_size=4)
        self.addCleanup(history.close)
        simulator = Simulator(self.definition, example_grid('game_of_life'), history)
        return history, simulator

    def test_append_retains_prefix_and_writes_only_one_frame(self):
        history, simulator = self.create()
        path = self.directory / 'pending.bin'
        first = path.read_bytes()
        with patch('cellab_ui.durable_history._atomic_write', side_effect=AssertionError('Nu rescrie jurnalul')):
            simulator.step_binary()
        second = path.read_bytes()
        self.assertTrue(second.startswith(first))
        self.assertEqual(len(second) - len(first), CHUNK_HEADER.size + 25 + 32)

    def test_truncated_last_record_retains_complete_prefix(self):
        history, simulator = self.create()
        simulator.step_binary()
        path = self.directory / 'pending.bin'
        confirmed = path.read_bytes()
        simulator.step_binary()
        extra = path.read_bytes()[len(confirmed):]
        # Simulăm o întrerupere în antet, payload și checksum.
        for tail in (extra[:5], extra[:CHUNK_HEADER.size + 3], extra[:-1]):
            with self.subTest(tail=len(tail)):
                path.write_bytes(confirmed + tail)
                reopened = DurableHistory.open(self.directory)
                self.assertEqual(len(reopened), 2)
                reopened.close()
                # Lotul recuperat se potrivește cu prefixul jurnalului rămas.
        history._failed = True  # Obiectul anterior nu mai deține un jurnal activ.

    def test_complete_record_with_bad_checksum_is_rejected(self):
        history, simulator = self.create()
        simulator.step_binary()
        path = self.directory / 'pending.bin'
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
        with self.assertRaises(HistoryCorruptionError):
            DurableHistory.open(self.directory)
        history._failed = True

    def test_legacy_atomic_journal_is_still_readable(self):
        history, simulator = self.create()
        simulator.step_binary()
        frames = history._buffer
        payload = CHUNK_HEADER.pack(CHUNK_MAGIC, 0, len(frames), 5, 5, 1)
        payload += b''.join(frame.data for frame in frames)
        _atomic_write(self.directory / 'pending.bin', payload + hashlib.sha256(payload).digest())
        reopened = DurableHistory.open(self.directory)
        self.assertEqual(len(reopened), 2)
        reopened.close()
        history._failed = True

    def test_failed_fsync_rolls_back_tail_and_close_does_not_confirm_it(self):
        history, simulator = self.create()
        original = (self.directory / 'pending.bin').read_bytes()
        with patch('cellab_ui.durable_history.os.fsync', side_effect=[OSError('disc'), None]):
            with self.assertRaises(OSError):
                simulator.step_binary()
        history.close()
        self.assertEqual((self.directory / 'pending.bin').read_bytes(), original)
        reopened = DurableHistory.open(self.directory)
        self.assertEqual(len(reopened), 1)
        reopened.close()


class BatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.lab = LabSession(Path(temporary.name))
        self.addCleanup(self.lab.close)
        self.exp = self.lab.select('game_of_life')

    def test_batch_keeps_every_generation_and_saves_progress_once(self):
        self.exp.set_speed(50)
        self.exp.set_display_fps(5)
        self.exp.start(now=0)
        with patch.object(self.lab.manager, 'save_run_file', wraps=self.lab.manager.save_run_file) as save:
            with patch('cellab_ui.controller.BATCH_SECONDS', 5):
                self.assertTrue(self.exp.tick(now=.2))
        self.assertEqual((self.exp.latest, self.exp.cursor, len(self.exp.history)), (10, 10, 11))
        self.assertEqual(save.call_count, 1)
        reference = Simulator(self.exp.definition, self.exp.initial)
        for index in range(1, 11):
            self.assertEqual(self.exp.history.get_binary_state(index), reference.step_binary())

    def test_batch_stops_on_empty_and_deadline_limits_work(self):
        self.exp.replace([['ALIVE']], 'o celulă')
        self.exp.set_speed(50)
        self.exp.start(now=0)
        self.exp.tick(now=.1)
        self.assertEqual(self.exp.latest, 1)
        self.assertFalse(self.exp.running)
        self.exp.reset()
        self.exp.replace(example_grid('game_of_life'), 'oscilator')
        self.exp.start(now=0)
        with patch('cellab_ui.controller.BATCH_SECONDS', 0):
            self.exp.tick(now=.1)
        self.assertEqual(self.exp.latest, 1)

    def test_display_rate_and_high_speed_survive_restart(self):
        self.exp.set_speed(50)
        self.exp.set_display_fps(20)
        self.exp.pause()
        root = self.lab.directory
        self.lab.close()
        self.lab = LabSession(root)
        self.addCleanup(self.lab.close)
        self.exp = self.lab.restore()
        self.assertEqual((self.exp.speed, self.exp.display_fps, self.exp.running), (50, 20, False))

    def test_legacy_saved_speed_is_clamped_on_restore(self):
        import json
        from cellab.history import _atomic_json
        self.lab.close()
        for path in (self.exp.directory / 'project.json', self.exp.history.directory / 'run.json'):
            data = json.loads(path.read_text(encoding='utf-8'))
            data['speed'] = 1000
            _atomic_json(path, data)
        self.lab = LabSession(self.lab.directory)
        self.addCleanup(self.lab.close)
        self.exp = self.lab.restore()
        self.assertEqual(self.exp.speed, 50)
        with self.assertRaises(ValueError):
            self.exp.set_speed(50.5)

    def test_fractional_batch_sizes_keep_requested_rate(self):
        self.exp.set_speed(25)
        self.exp.set_display_fps(10)
        self.exp.start(now=0)
        with patch('cellab_ui.controller.BATCH_SECONDS', 5):
            for frame in range(1, 11):
                self.exp.tick(now=frame / 10)
        self.assertEqual(self.exp.latest, 25)

    def test_batch_replays_past_before_computing_new_states(self):
        for _ in range(15):
            self.exp.forward()
        hashes = self.exp.history.hashes
        self.exp.seek(2)
        self.exp.set_speed(50)
        self.exp.set_display_fps(5)
        self.exp.start(now=0)
        with patch('cellab_ui.controller.BATCH_SECONDS', 5):
            self.exp.tick(now=.2)
            self.assertEqual((self.exp.cursor, self.exp.latest), (12, 15))
            self.exp.tick(now=.4)
        self.assertEqual((self.exp.cursor, self.exp.latest), (22, 22))
        self.assertEqual(self.exp.history.hashes[:len(hashes)], hashes)
