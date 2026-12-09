"""Măsurători reproductibile: motor, payload vizual și istoric durabil.

python -m benchmarks.performance --compare-revision HEAD
Nu include timpul de transport sau randarea efectivă în browser.
"""

import argparse
import json
import random
import subprocess
import tempfile
import time
from pathlib import Path

from cellab import BinaryState, Simulator, load_automaton
from cellab.simulator import _BinaryEngine
from cellab_ui.canvas import canvas_payload
from cellab_ui.durable_history import DurableHistory
from cellab_ui.presentation import matrix_html


def measure(engine, state, steps):
    engine.advance(state)  # Alocările inițiale sunt separate de rularea susținută.
    started = time.perf_counter()
    for _ in range(steps):
        state = engine.advance(state)
    return state, (time.perf_counter() - started) * 1000 / steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', nargs='+', type=int, default=[20, 100, 500])
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--compare-revision', help='Revizie Git cu motorul de referință, de exemplu HEAD')
    args = parser.parse_args()
    if args.steps < 1 or any(size < 1 for size in args.sizes):
        parser.error('Dimensiunile și numărul pașilor trebuie să fie pozitive.')
    root = Path(__file__).resolve().parents[1]
    definition = load_automaton(root / 'automata' / 'game_of_life.json')
    old_engine = None
    if args.compare_revision:
        source = subprocess.run(['git', 'show', f'{args.compare_revision}:cellab/simulator.py'],
                                cwd=root, check=True, capture_output=True, encoding='utf-8').stdout
        namespace = {'__name__': 'cellab.benchmark_reference', '__package__': 'cellab'}
        exec(compile(source, '<reference revision>', 'exec'), namespace)
        old_engine = namespace['_BinaryEngine']
    rng = random.Random(42)
    print('size,new_ms/step,reference_ms/step,speedup,canvas_KiB,SVG_HTML_KiB')
    for side in args.sizes:
        state = BinaryState(side, side, bytes(rng.randrange(2) for _ in range(side * side)))
        result, elapsed = measure(_BinaryEngine(definition), state, args.steps)
        previous = ratio = '-'
        if old_engine:
            reference, reference_time = measure(old_engine(definition), state, args.steps)
            assert result == reference, 'Rezultate diferite de referință!'
            previous, ratio = f'{reference_time:.3f}', f'{reference_time / elapsed:.1f}'
        payload = len(json.dumps(canvas_payload(state, definition, 0), ensure_ascii=False).encode()) / 1024
        svg = len(matrix_html(state, definition, 0).encode()) / 1024
        print(f'{side}x{side},{elapsed:.3f},{previous},{ratio},{payload:.1f},{svg:.1f}')
    state = BinaryState(100, 100, bytes(rng.randrange(2) for _ in range(10000)))
    with tempfile.TemporaryDirectory() as temporary:
        with DurableHistory(Path(temporary) / 'history', definition, buffer_size=32) as history:
            simulator = Simulator(definition, state, history)
            started = time.perf_counter()
            simulator.run_binary(args.steps)
            elapsed = (time.perf_counter() - started) * 1000 / args.steps
            print(f'100x100 with per-generation fsync: {elapsed:.3f} ms/step (no UI)')


if __name__ == '__main__':
    main()
