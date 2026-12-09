"""Evoluții independente și răspunsuri limitate explicit la orizontul calculat."""

from dataclasses import dataclass

import numpy as np

from cellab import Simulator
from .common import to_array, to_state


@dataclass
class TrajectoryComparison:
    exact: list
    predicted: list
    rows: list


def compare_trajectory(model, initial, steps, *, progress=None):
    """Păstrează fiecare cadru, inclusiv g0, fără istoricul proiectului UI.

    `cell_accuracy` măsoară rollout-ul autonom. `one_step_accuracy` măsoară
    separat predicția alimentată cu generația exactă anterioară.
    """
    from .model import predict_state

    if type(steps) is not int or not 1 <= steps <= 1000:
        raise ValueError("Numărul de pași trebuie să fie între 1 și 1000.")
    initial = to_state(to_array(initial), model.definition)
    if (steps + 1) * initial.height * initial.width > 8_000_000:
        raise ValueError("Comparația păstrează prea multe celule; redu numărul pașilor sau dimensiunile.")
    simulator = Simulator(model.definition, initial)
    exact, predicted, rows = [initial], [initial], []
    for step in range(1, steps + 1):
        one_step = predict_state(model, exact[-1])
        exact.append(simulator.step_binary())
        predicted.append(one_step if step == 1 else predict_state(model, predicted[-1]))
        expected, estimate = to_array(exact[-1]), to_array(predicted[-1])
        errors = int(np.count_nonzero(expected != estimate))
        rows.append({"step": step, "cell_accuracy": 1 - errors / expected.size,
                     "one_step_accuracy": float(np.mean(expected == to_array(one_step))),
                     "wrong_cells": errors, "exact_matrix": errors == 0})
        if progress is not None:
            progress(step, steps)
    return TrajectoryComparison(exact, predicted, rows)


def summarize_trajectory(states, definition, *, cell_type, target=None):
    """Un răspuns negativ despre viitor este concludent numai după un ciclu.

    Pentru CNN, concluziile descriu exclusiv evoluția prezisă. Pașii sunt
    relativi la matricea inițială furnizată, care este inclusă în căutare.
    """
    if not states:
        raise ValueError("Evoluția trebuie să conțină cel puțin matricea inițială.")
    if cell_type not in definition.states:
        raise ValueError("Tip de celulă necunoscut.")
    if target is not None:
        target = to_state(to_array(target), definition)
        if (target.height, target.width) != (states[0].height, states[0].width):
            raise ValueError("Configurația căutată trebuie să aibă aceleași dimensiuni ca matricea inițială.")
    seen, cycle, occurrence = {}, None, None
    for step, state in enumerate(states):
        if target is not None and occurrence is None and state == target:
            occurrence = step
        if cycle is None and state in seen:
            cycle = {"start": seen[state], "period": step - seen[state], "detected_at": step}
        seen.setdefault(state, step)
    return {"steps": len(states) - 1, "state": states[-1],
            "count": int(np.count_nonzero(to_array(states[-1]) == definition.states.index(cell_type))),
            "cycle": cycle,
            "stable_from": cycle["start"] if cycle is not None and cycle["period"] == 1 else None,
            "stable_impossible": cycle is not None and cycle["period"] > 1,
            "occurrence": occurrence,
            "occurrence_impossible": target is not None and occurrence is None and cycle is not None}
