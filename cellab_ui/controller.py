"""Control independent de Streamlit, cu un cursor separat de simulator."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

from cellab import BinaryCodec, BinaryState, SimulationHistory, Simulator, load_automaton

ROOT = Path(__file__).resolve().parents[1]
AUTOMATA = {
    "game_of_life": "Game of Life",
    "brians_brain": "Brian’s Brain",
    "forest_fire": "Forest Fire",
}
MAX_SIDE = 100
EMPTY_STATES = {"game_of_life": "DEAD", "brians_brain": "OFF", "forest_fire": "EMPTY"}


def definition_for(slug):
    if slug not in AUTOMATA:
        raise ValueError("Automat necunoscut.")
    return load_automaton(ROOT / "automata" / f"{slug}.json")


def checked_state(definition, grid):
    """Validează înainte de a crea sau înlocui un experiment."""
    state = BinaryCodec(definition).encode(grid)
    if state.height > MAX_SIDE or state.width > MAX_SIDE:
        raise ValueError(f"Interfața acceptă cel mult {MAX_SIDE} × {MAX_SIDE} celule.")
    return state


def example_grid(slug, height=None, width=None):
    definition = definition_for(slug)
    grid = json.loads((ROOT / "examples" / f"{slug}_state.json").read_text(encoding="utf-8"))
    if height is None and width is None:
        return grid
    _check_shape(height, width)
    if height < len(grid) or width < len(grid[0]):
        raise ValueError("Matricea aleasă trebuie să încapă în dimensiunile noi.")
    result = [[definition.states[0]] * width for _ in range(height)]
    top, left = (height - len(grid)) // 2, (width - len(grid[0])) // 2
    for row, cells in enumerate(grid):
        result[top + row][left:left + len(cells)] = cells
    return result


def _check_shape(height, width):
    if any(type(side) is not int or not 1 <= side <= MAX_SIDE for side in (height, width)):
        raise ValueError(f"Dimensiunile trebuie să fie întregi între 1 și {MAX_SIDE}.")


def random_grid(slug, height, width, seed, density=0.25, fire_density=0.02):
    _check_shape(height, width)
    definition = definition_for(slug)
    if not 0 <= density <= 1 or not 0 <= fire_density <= 1:
        raise ValueError("Proporțiile trebuie să fie între 0 și 1.")
    if slug == "forest_fire":
        if density + fire_density > 1:
            raise ValueError("Proporția copacilor și a focului nu poate depăși 100%.")
        weights = (1 - density - fire_density, density, fire_density)
    elif slug == "brians_brain":
        weights = (1 - density, density, 0)
    else:
        weights = (1 - density, density)
    rng = random.Random(seed)
    cells = rng.choices(definition.states, weights=weights, k=height * width)
    # Un foc inițial observabil chiar și pe matrici mici, dacă proporția e pozitivă.
    if slug == "forest_fire" and fire_density > 0 and "FIRE" not in cells:
        cells[rng.randrange(len(cells))] = "FIRE"
    return [cells[start:start + width] for start in range(0, len(cells), width)]


class Experiment:
    """Un singur scriitor și cel mult buffer_size matrice istorice în RAM."""

    def __init__(self, slug, grid, directory, source="Exemplu inclus"):
        self.slug = slug
        self.definition = definition_for(slug)
        self.initial = checked_state(self.definition, grid)
        self.directory = Path(directory)
        self.source = source
        self.speed = 2.0
        self.running = False
        self.cursor = 0
        self.next_due = 0.0
        self.revision = 0
        self.simulator = self._new_simulator(self.initial)

    def _new_simulator(self, state):
        history = SimulationHistory(self.directory / uuid4().hex, self.definition, buffer_size=32)
        try:
            simulator = Simulator(self.definition, state, history)
            history.flush()  # Configurația inițială e salvată inclusiv fără primul pas.
            return simulator
        except Exception:
            history.close()
            raise

    @property
    def history(self):
        return self.simulator.history

    @property
    def latest(self):
        return self.simulator.generation

    @property
    def displayed(self):
        return self.history.get_binary_state(self.cursor)

    @property
    def counts(self):
        counts = Counter(self.displayed.iter_ids())
        return {state: counts[index] for index, state in enumerate(self.definition.states)}

    @property
    def is_empty(self):
        state = self.simulator.current_binary_state if self.cursor == self.latest else self.displayed
        empty_id = self.definition.states.index(EMPTY_STATES[self.slug])
        return all(code == empty_id for code in state.iter_ids())

    @property
    def can_forward(self):
        return not self.is_empty

    @property
    def status(self):
        if self.running:
            return "Rulează"
        return "Matrice goală" if self.is_empty else "În pauză"

    def pause(self):
        self.running = False
        self.history.flush()

    def start(self, now=None):
        self.running = self.can_forward
        self.next_due = (time.monotonic() if now is None else now) + 1 / self.speed

    def set_speed(self, speed, now=None):
        if not 0.5 <= speed <= 6:
            raise ValueError("Viteza trebuie să fie între 0,5 și 6 pași/s.")
        self.speed = float(speed)
        self.next_due = (time.monotonic() if now is None else now) + 1 / self.speed

    def _advance(self):
        if not self.can_forward:
            self.pause()
            return False
        if self.cursor == self.latest:
            self.simulator.step_binary()
        self.cursor += 1
        if not self.can_forward:
            self.pause()
        return True

    def forward(self):
        if self.running:
            return False
        return self._advance()

    def seek(self, generation):
        if type(generation) is not int or not 0 <= generation <= self.latest:
            raise ValueError("Generația nu există în istoric.")
        self.pause()
        self.cursor = generation

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        if not self.running or now < self.next_due:
            return False
        changed = self._advance()
        # Nu recupera în buclă tick-urile întârziate: cel mult un pas pe rerulare.
        self.next_due = now + 1 / self.speed
        return changed

    def replace(self, grid, source):
        state = checked_state(self.definition, grid)
        replacement = self._new_simulator(state)
        try:
            self.history.close()
        except Exception:
            replacement.history.close()
            raise
        self.simulator = replacement
        self.initial = state
        self.source = source
        self.running = False
        self.cursor = 0
        self.revision += 1

    def reset(self):
        self.replace(BinaryCodec(self.definition).decode(self.initial), self.source)


class LabSession:
    """Instanță per session_state; nu este stocată într-un cache global."""

    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else ROOT / "experiments" / "ui" / uuid4().hex
        self.experiments = {}
        self.active_slug = "game_of_life"

    def select(self, slug):
        if slug not in AUTOMATA:
            raise ValueError("Automat necunoscut.")
        if slug != self.active_slug and self.active_slug in self.experiments:
            self.experiments[self.active_slug].pause()
        if slug not in self.experiments:
            self.experiments[slug] = Experiment(
                slug, example_grid(slug, 20, 20), self.directory / slug,
                source="Exemplu centrat · 20 × 20",
            )
        self.active_slug = slug
        return self.experiments[slug]

    @property
    def active(self):
        return self.experiments[self.active_slug]

    def close(self):
        for experiment in self.experiments.values():
            experiment.history.close()
