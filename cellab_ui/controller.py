"""Control independent de Streamlit, cu un cursor separat de simulator."""

from __future__ import annotations

import json
import atexit
import random
import time
import math
from pathlib import Path
from uuid import uuid4

import numpy as np

from cellab import BinaryCodec, BinaryState, SimulationHistory, Simulator, load_automaton, automaton_to_dict

ROOT = Path(__file__).resolve().parents[1]
AUTOMATA = {
    "game_of_life": "Game of Life",
    "brians_brain": "Brian’s Brain",
    "forest_fire": "Forest Fire",
}
MAX_SIDE = 500
MAX_SPEED = 50.0
LEGACY_MAX_SPEED = 1000.0
MAX_DISPLAY_FPS = 30
BATCH_SECONDS = 0.04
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


def random_grid(slug, height, width, seed, density=0.25, fire_density=0.02, *, definition=None):
    _check_shape(height, width)
    definition = definition if definition is not None else definition_for(slug)
    if not 0 <= density <= 1 or not 0 <= fire_density <= 1:
        raise ValueError("Proporțiile trebuie să fie între 0 și 1.")
    if slug == "custom":
        weights = (1 - density,) + (density / (len(definition.states) - 1),) * (len(definition.states) - 1)
    elif slug == "forest_fire":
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
        self.display_fps = 10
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
        key = (self.history, self.cursor)
        if getattr(self, '_view_key', None) != key:
            self._view_key = key
            self._view_state = (self.simulator.current_binary_state if self.cursor == self.latest
                                else self.history.get_binary_state(self.cursor))
        return self._view_state

    @property
    def counts(self):
        state = self.displayed
        if getattr(self, '_counts_state', None) is not state:
            values = np.frombuffer(state.data, dtype=f'<u{state.cell_width}')
            codes, amounts = np.unique(values, return_counts=True)
            counts = dict(zip(codes.tolist(), amounts.tolist()))
            self._counts_value = {name: counts.get(index, 0) for index, name in enumerate(self.definition.states)}
            self._counts_state = state
        return dict(self._counts_value)

    @property
    def is_empty(self):
        # A custom state's name/order does not imply an absorbing empty world.
        if self.slug == "custom":
            return False
        state = self.simulator.current_binary_state if self.cursor == self.latest else self.displayed
        if getattr(self, '_empty_state', None) is state:
            return self._empty_value
        empty_id = self.definition.states.index(EMPTY_STATES[self.slug])
        values = np.frombuffer(state.data, dtype=f'<u{state.cell_width}')
        self._empty_value = not np.any(values != empty_id)
        self._empty_state = state
        return self._empty_value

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
        if type(speed) not in (int, float) or not 0.5 <= speed <= MAX_SPEED:
            raise ValueError(f"Viteza trebuie să fie între 0,5 și {MAX_SPEED:g} pași/s.")
        self.speed = float(speed)
        self.next_due = (time.monotonic() if now is None else now) + 1 / self.speed

    def set_display_fps(self, fps, now=None):
        if type(fps) is not int or not 1 <= fps <= MAX_DISPLAY_FPS:
            raise ValueError(f"Afișarea trebuie să fie între 1 și {MAX_DISPLAY_FPS} cadre/s.")
        self.display_fps = fps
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
        due = 1 + int(max(0, now - self.next_due) * self.speed + 1e-9)
        limit = max(1, math.ceil(self.speed / self.display_fps))
        deadline = time.monotonic() + BATCH_SECONDS
        changed = False
        completed = 0
        self._batching = True
        try:
            for _ in range(min(due, limit)):
                changed = self._advance() or changed
                completed += 1
                if not self.running or time.monotonic() >= deadline:
                    break
        finally:
            self._batching = False
        self.next_due += completed / self.speed
        # Nu acumula o datorie nelimitată dacă serverul sau discul întârzie.
        if due > limit or completed < min(due, limit):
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


class ProjectExperiment(Experiment):
    """Controlul unei rulări persistente; reluarea este întotdeauna în pauză."""

    def __init__(self, manager, project_id):
        from .durable_history import DurableHistory
        from cellab.history import _read_json
        self.manager = manager
        self.metadata = manager.get_project(project_id)
        self.project_id = project_id
        self.slug = self.metadata.automaton_slug
        self.directory = manager.project_path(project_id)
        run_path = manager.run_path(project_id, self.metadata.active_run)
        history = DurableHistory.open(run_path)
        try:
            self.simulator = Simulator.from_history(history)
            run = _read_json(run_path / "run.json")
            cursor = run.get("saved_cursor", 0)
            speed = run.get("speed", 2.0)
            if (run.get("id") != self.metadata.active_run or type(cursor) is not int or cursor < 0 or
                    type(speed) not in (int, float) or not .5 <= speed <= LEGACY_MAX_SPEED):
                raise ValueError("Metadatele rulării sunt invalide.")
            self.definition = history.automaton
            self.initial = history.get_binary_state(0)
            self.cursor = min(cursor, self.latest)
            self.speed = min(float(speed), MAX_SPEED)
            self.display_fps = run.get('display_fps', 10)
            if type(self.display_fps) is not int or not 1 <= self.display_fps <= MAX_DISPLAY_FPS:
                raise ValueError("Frecvență de afișare invalidă.")
            self.source = run.get("source_description", self.metadata.source_description)
            self.running = False
            self.next_due = 0.0
            self.revision = 0
            self.cleanup_warning = None
            self._save()
        except Exception:
            history.close()
            raise

    def _save(self, progress_only=False, *, editor_draft=None):
        from .project_manager import timestamp
        # Recitește pentru a nu suprascrie ciorna, preferințele sau numele noi.
        current = self.metadata if progress_only else self.manager.get_project(self.project_id)
        current.active_run = self.metadata.active_run
        current.automaton_name = self.definition.name
        if editor_draft is not None:
            current.editor_draft = editor_draft
        current.height, current.width = self.initial.height, self.initial.width
        current.speed = self.speed
        current.display_fps = self.display_fps
        current.saved_cursor = self.cursor
        current.latest = self.latest
        current.source_description = self.source
        current.status = "running" if self.running else "paused"
        current.last_accessed_at = timestamp()
        self.manager.save_run_file(self.history.directory, current)
        if not progress_only:
            self.manager.save(current)
        else:
            current.updated_at = current.last_accessed_at
        self.metadata = current

    def pause(self):
        super().pause()
        self._save()

    def start(self, now=None):
        super().start(now)
        self._save()

    def set_speed(self, speed, now=None):
        super().set_speed(speed, now)
        self._save()

    def set_display_fps(self, fps, now=None):
        super().set_display_fps(fps, now)
        self._save()

    def tick(self, now=None):
        changed = super().tick(now)
        if changed and self.running:
            self._save(progress_only=True)
        return changed

    def seek(self, generation):
        super().seek(generation)
        self._save()

    def _advance(self):
        try:
            changed = super()._advance()
        except OSError:
            # Un pas cu jurnal nepublicat nu este confirmat. Nu goli bufferul
            # eșuat pe disc; reconstruiește numai din datele deja confirmate.
            restored = type(self)(self.manager, self.project_id)
            self.__dict__.update(restored.__dict__)
            raise
        if not getattr(self, '_batching', False):
            self._save()
        return changed

    def replace(self, grid, source, *, definition=None):
        from .durable_history import DurableHistory
        definition = self.definition if definition is None else definition
        automaton_to_dict(definition)
        if self.slug != "custom" and definition != self.definition:
            raise ValueError("Regulile proprii necesită un proiect personalizat.")
        state = checked_state(definition, grid)
        self.pause()
        run_id = uuid4().hex
        history = DurableHistory(self.manager.run_path(self.project_id, run_id), definition, buffer_size=32)
        try:
            replacement = Simulator(definition, state, history)
            history.flush()
        except Exception:
            history.close()
            raise
        self.history.close()
        self.simulator = replacement
        definition_changed = self.definition != definition
        self.definition = definition
        self.initial = state
        self.source = source
        self.cursor = 0
        self.running = False
        self.revision += 1
        self.metadata.active_run = run_id
        draft = ({"grid": BinaryCodec(definition).decode(state), "revision": 0, "brush": definition.states[1]}
                 if definition_changed else None)
        try:
            self._save(editor_draft=draft)
        except OSError:
            history.close()
            restored = type(self)(self.manager, self.project_id)
            self.__dict__.update(restored.__dict__)
            raise
        self.cleanup_warning = None
        try:
            self.manager.discard_obsolete_histories(self.project_id)
        except (OSError, ValueError) as error:
            # Configurația nouă este deja confirmată. O eroare de curățare nu
            # trebuie să anuleze sau să raporteze drept eșuată aplicarea ei.
            self.cleanup_warning = f"Istoricul curent s-a salvat, dar istoricul înlocuit nu a putut fi eliminat: {error}"

    def save_settings(self, settings):
        metadata = self.manager.get_project(self.project_id)
        metadata.settings = dict(settings)
        self.manager.save(metadata)
        self.metadata = metadata

    def save_editor(self, draft):
        checked_state(self.definition, draft["grid"])
        metadata = self.manager.get_project(self.project_id)
        metadata.editor_draft = json.loads(json.dumps(draft))
        self.manager.save(metadata)
        self.metadata = metadata


class LabSession:
    """Un singur utilizator local; proiectele supraviețuiesc sesiunii UI."""

    def __init__(self, directory=None):
        from .project_manager import ProjectManager
        self.manager = ProjectManager(directory)
        self.directory = self.manager.root
        self.experiments = {}
        self.active_id = None
        self.startup_errors = []
        atexit.register(self.close)

    def restore(self):
        project_id = self.manager.get_active_project_id()
        projects = self.manager.list_projects()
        candidates = ([project_id] if project_id else []) + [item.id for item in projects if item.id != project_id]
        for candidate in candidates:
            try:
                return self.switch_project(candidate)
            except (OSError, ValueError, RuntimeError) as error:
                self.startup_errors.append(f"Proiectul {candidate}: {error}")
        if not candidates:
            if self.manager.errors:
                raise ValueError("Proiectele existente nu pot fi citite. " + "; ".join(self.manager.errors))
            return self.create_and_select("Primul proiect Game of Life", "game_of_life",
                                          example_grid("game_of_life", 20, 20), "Exemplu centrat · 20 × 20")
        raise ValueError("Niciun proiect nu a putut fi deschis. " + "; ".join(self.startup_errors))

    def switch_project(self, project_id):
        if project_id == self.active_id:
            return self.active
        self.manager.get_project(project_id)
        if self.active_id is not None:
            self.active.pause()
        if project_id not in self.experiments or self.experiments[project_id].history.closed:
            self.experiments[project_id] = ProjectExperiment(self.manager, project_id)
        self.active_id = project_id
        self.manager.set_active_project_id(project_id)
        return self.active

    def select(self, slug):
        """Scurtătură API compatibilă: selectează primul proiect al tipului dat."""
        if slug not in AUTOMATA:
            raise ValueError("Automat necunoscut.")
        for item in self.manager.list_projects():
            if item.automaton_slug == slug:
                return self.switch_project(item.id)
        return self.create_and_select(AUTOMATA[slug], slug, example_grid(slug, 20, 20), "Exemplu centrat · 20 × 20")

    def create_and_select(self, name, slug, grid, source="Exemplu inclus", speed=2.0, *, definition=None):
        metadata = self.manager.create_project(name, slug, grid, source, speed, definition=definition)
        return self.switch_project(metadata.id)

    def rename_current(self, name):
        self.active.metadata = self.manager.rename_project(self.active_id, name)

    def delete_current_project(self):
        project_id = self.active_id
        self.active.pause()
        self.active.history.close()
        target = self.manager.delete_project(project_id)
        self.experiments.pop(project_id, None)
        self.active_id = None
        self.restore()
        return target

    @property
    def active_slug(self):
        return self.active.slug

    @property
    def active(self):
        if self.active_id is None:
            return self.restore()
        return self.experiments[self.active_id]

    def close(self):
        try:
            for experiment in self.experiments.values():
                if not experiment.history.closed:
                    try:
                        if experiment.running:
                            experiment.pause()
                    finally:
                        experiment.history.close()
        finally:
            atexit.unregister(self.close)
