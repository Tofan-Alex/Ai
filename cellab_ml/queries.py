"""Evoluții independente și răspunsuri limitate explicit la orizontul calculat."""

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cellab import SimulationHistory, Simulator
from cellab.history import CycleInfo
from .common import to_array, to_state


MAX_COMPARISON_STEPS = 10_000


@dataclass
class TrajectoryComparison:
    exact: SimulationHistory
    predicted: SimulationHistory
    rows: list
    _storage: TemporaryDirectory = field(repr=False)
    bayes: SimulationHistory | None = None
    analysis: object | None = field(default=None, repr=False)
    _predictors: tuple | None = field(default=None, repr=False)

    def ensure_analysis(self):
        if self.analysis is None and self._predictors is not None:
            from .analysis import analysis_for
            self.analysis = analysis_for(self, *self._predictors)
        return self.analysis

    def close(self):
        if self.analysis is not None:
            self.analysis.close()
        self._storage.cleanup()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def compare_trajectory(model, initial, steps, *, progress=None, bayes_model=None):
    """Păstrează ambele evoluții în loturi binare, într-un director temporar.

    `cell_accuracy` măsoară rollout-ul autonom. `one_step_accuracy` măsoară
    separat predicția alimentată cu generația exactă anterioară.
    """
    from .model import predict_state

    if type(steps) is not int or not 1 <= steps <= MAX_COMPARISON_STEPS:
        raise ValueError(f"Numărul de pași trebuie să fie între 1 și {MAX_COMPARISON_STEPS}.")
    initial = to_state(to_array(initial), model.definition)
    if bayes_model is not None and bayes_model.definition != model.definition:
        raise ValueError("Modelele trebuie să aparțină aceluiași automat.")
    storage = TemporaryDirectory(prefix="cellab-nn-")
    try:
        directory = Path(storage.name)
        exact = SimulationHistory(directory / "exact", model.definition, buffer_size=32)
        predicted = SimulationHistory(directory / "predicted", model.definition, buffer_size=32)
        simulator = Simulator(model.definition, initial, history=exact)
        predicted.append_binary(initial)
        bayes = None
        bayes_state = initial
        if bayes_model is not None:
            bayes = SimulationHistory(directory / "bayes", model.definition, buffer_size=32)
            bayes.append_binary(initial)
        autonomous = initial
        rows = []
        for step in range(1, steps + 1):
            previous_exact = simulator.current_binary_state
            one_step = predict_state(model, previous_exact)
            autonomous = one_step if previous_exact == autonomous else predict_state(model, autonomous)
            expected, estimate = to_array(simulator.step_binary()), to_array(autonomous)
            predicted.append_binary(autonomous)
            errors = int(np.count_nonzero(expected != estimate))
            rows.append({"step": step, "cell_accuracy": 1 - errors / expected.size,
                         "one_step_accuracy": float(np.mean(expected == to_array(one_step))),
                         "wrong_cells": errors, "exact_matrix": errors == 0})
            if bayes is not None:
                bayes_one_step = bayes_model.predict_state(previous_exact)
                bayes_state = (bayes_one_step if previous_exact == bayes_state
                               else bayes_model.predict_state(bayes_state))
                bayes.append_binary(bayes_state)
                bayes_errors = int(np.count_nonzero(expected != to_array(bayes_state)))
                rows[-1].update(bayes_cell_accuracy=1 - bayes_errors / expected.size,
                               bayes_one_step_accuracy=float(np.mean(expected == to_array(bayes_one_step))),
                               bayes_wrong_cells=bayes_errors, bayes_exact_matrix=bayes_errors == 0)
            if progress is not None:
                progress(step, steps)
        exact.close()
        predicted.close()
        if bayes is not None:
            bayes.close()
    except BaseException:
        storage.cleanup()
        raise
    return TrajectoryComparison(exact, predicted, rows, storage, bayes, _predictors=(model, bayes_model))


def summarize_trajectory(states, definition, *, cell_type, target=None):
    """Un răspuns negativ despre viitor este concludent numai după un ciclu.

    Pentru CNN, concluziile descriu exclusiv evoluția prezisă. Pașii sunt
    relativi la matricea inițială furnizată, care este inclusă în căutare.
    """
    if not states:
        raise ValueError("Evoluția trebuie să conțină cel puțin matricea inițială.")
    if cell_type not in definition.states:
        raise ValueError("Tip de celulă necunoscut.")
    history = isinstance(states, SimulationHistory)
    get_state = states.get_binary_state if history else states.__getitem__
    steps = len(states) - 1
    if target is not None:
        target = to_state(to_array(target), definition)
        initial = get_state(0)
        if (target.height, target.width) != (initial.height, initial.width):
            raise ValueError("Configurația căutată trebuie să aibă aceleași dimensiuni ca matricea inițială.")
    cycle = states.cycle if history else _find_cycle(states)
    occurrence = None
    if target is not None:
        stop = cycle.repeated_generation if cycle else len(states)
        occurrence = next((step for step in range(stop) if get_state(step) == target), None)
    final = get_state(steps)
    return {"steps": steps, "state": final,
            "count": int(np.count_nonzero(to_array(final) == definition.states.index(cell_type))),
            "cycle": {"start": cycle.start_generation, "period": cycle.period,
                      "detected_at": cycle.repeated_generation} if cycle is not None else None,
            "stable_from": cycle.start_generation if cycle is not None and cycle.period == 1 else None,
            "stable_impossible": cycle is not None and cycle.period > 1,
            "occurrence": occurrence,
            "occurrence_impossible": target is not None and occurrence is None and cycle is not None}


def _find_cycle(states):
    seen = {}
    for step, state in enumerate(states):
        if state in seen:
            return CycleInfo(seen[state], step)
        seen[state] = step
    return None
