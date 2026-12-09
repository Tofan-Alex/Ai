"""Independent, cancellable trajectory analysis; no Streamlit calls in workers."""

import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cellab import SimulationHistory, Simulator
from cellab.history import _digest
from .common import to_array


class TrajectoryAnalysis:
    """Explore until the first proven cycle, independent of the visible horizon.

    Every predictor feeds itself. Snapshots spill to disk, not a list of grids.
    A cycle resolves arbitrarily large requested steps with modular indexing.
    """

    def __init__(self, definition, sources, predictors):
        self.definition = definition
        self.sources = sources
        self.predictors = predictors
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.disposed = threading.Event()
        self.finished = threading.Event()
        self.storage = TemporaryDirectory(prefix="cellab-analysis-")
        self.histories = dict(sources)
        self.errors = {}
        self.worker = threading.Thread(target=self._run, name="cellab-analysis", daemon=True)
        self.worker.start()

    def _run(self):
        owned = {}
        positions = {}
        try:
            for name, source in self.sources.items():
                if source.cycle is None:
                    owned[name] = SimulationHistory(Path(self.storage.name) / name, self.definition, buffer_size=32)
                    positions[name] = 0
            while positions and not self.cancelled.is_set():
                deadline = time.monotonic() + .03
                for name in tuple(positions):
                    if self.cancelled.is_set():
                        break
                    try:
                        history = owned[name]
                        position = positions[name]
                        source = self.sources[name]
                        if position < len(source):
                            following = source.get_binary_state(position)
                        else:
                            # The expensive prediction never holds the UI's read lock.
                            following = self.predictors[name](history.get_binary_state(len(history) - 1))
                        with self.lock:
                            history.append_binary(following)
                            positions[name] += 1
                            if positions[name] >= len(source) or history.cycle is not None:
                                self.histories[name] = history
                            if history.cycle is not None:
                                history.close()
                                del positions[name]
                    except Exception as error:
                        with self.lock:
                            self.errors[name] = str(error)
                        del positions[name]
                if time.monotonic() >= deadline:
                    self.cancelled.wait(.005)
                else:
                    # Cooperate with rendering/input even for tiny worlds.
                    self.cancelled.wait(.001)
        finally:
            for name, history in owned.items():
                try:
                    if not history.closed:
                        history.close()
                except Exception as error:
                    with self.lock:
                        self.errors[name] = str(error)
            self.finished.set()
            if self.disposed.is_set():
                self.storage.cleanup()

    def snapshot(self, step, cell_type, target=None):
        if type(step) is not int or step < 0 or cell_type not in self.definition.states:
            raise ValueError("Alege o stare și un pas nenegativ.")
        first = next(iter(self.sources.values())).get_binary_state(0)
        if target is not None and (target.height, target.width) != (first.height, first.width):
            raise ValueError("Configurația căutată trebuie să aibă aceleași dimensiuni ca matricea inițială.")
        result = {}
        with self.lock:
            for name, history in self.histories.items():
                cycle = history.cycle
                resolved = step
                if cycle is not None and step >= cycle.start_generation:
                    resolved = cycle.start_generation + (step - cycle.start_generation) % cycle.period
                state = history.get_binary_state(resolved) if resolved < len(history) else None
                occurrence = None
                if target is not None:
                    # Hash lookup plus byte comparison: no full-history scan per UI click.
                    for generation in history._hash_generations.get(_digest(target), ()):
                        if history.get_binary_state(generation) == target:
                            occurrence = generation
                            break
                result[name] = {
                    "steps": len(history) - 1, "requested_step": step, "state": state,
                    "count": (int(np.count_nonzero(to_array(state) == self.definition.states.index(cell_type)))
                              if state is not None else None),
                    "cycle": ({"start": cycle.start_generation, "period": cycle.period,
                               "detected_at": cycle.repeated_generation} if cycle is not None else None),
                    "stable_from": cycle.start_generation if cycle is not None and cycle.period == 1 else None,
                    "stable_impossible": cycle is not None and cycle.period > 1,
                    "occurrence": occurrence,
                    "occurrence_impossible": target is not None and occurrence is None and cycle is not None,
                    "error": self.errors.get(name),
                    "cancelled": self.cancelled.is_set(),
                }
        return result

    def stop(self):
        self.cancelled.set()

    def close(self):
        self.disposed.set()
        self.stop()
        # Do not freeze an input callback waiting for a long model operation.
        if threading.current_thread() is not self.worker:
            self.worker.join(timeout=.1)
        if self.finished.is_set():
            self.storage.cleanup()

    def __del__(self):
        self.close()


def analysis_for(comparison, model, bayes_model=None):
    from .model import predict_state

    simulator = Simulator(model.definition, comparison.exact.get_binary_state(0))

    def exact_next(state):
        # A separate engine; the visual simulator is never advanced by queries.
        return simulator._engine.advance(state)

    sources = {"Simulator exact": comparison.exact, "Predicție NN": comparison.predicted}
    predictors = {"Simulator exact": exact_next, "Predicție NN": lambda state: predict_state(model, state)}
    if bayes_model is not None:
        sources["Naive Bayes"] = comparison.bayes
        predictors["Naive Bayes"] = bayes_model.predict_state
    return TrajectoryAnalysis(model.definition, sources, predictors)
