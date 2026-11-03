"""Motor generic care calculează generațiile direct pe coduri binare de stare."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from .binary import BinaryCodec, BinaryState, Grid, InvalidWorldState
from .models import AutomatonDefinition, NeighborCondition

if TYPE_CHECKING:
    from .history import SimulationHistory


def _matches_count(condition: NeighborCondition, count: int) -> bool:
    if condition.count is not None:
        return count == condition.count
    if condition.count_in is not None:
        return count in condition.count_in
    if condition.min is not None and count < condition.min:
        return False
    if condition.max is not None and count > condition.max:
        return False
    return True


class _BinaryEngine:
    """Traduce numele stărilor o singură dată; pașii folosesc numai coduri."""

    def __init__(self, automaton: AutomatonDefinition) -> None:
        self.codec = BinaryCodec(automaton)
        ids = self.codec.state_ids
        self.radius = automaton.neighborhood.radius
        self.wrap = automaton.boundary.type == "wrap"
        self.outside = ids.get(automaton.boundary.outside_state)
        self.default = None if automaton.default == "keep" else ids[automaton.default]
        self.rules = tuple(
            (ids[rule.current_state], ids[rule.next_state],
             None if rule.neighbors is None else ids[rule.neighbors.state], rule.neighbors)
            for rule in automaton.rules
        )

    def advance(self, current: BinaryState) -> BinaryState:
        height, width = current.height, current.width
        output = bytearray(len(current.data))
        read_cell = current.data.__getitem__ if current.cell_width == 1 else current.cell_id
        for row in range(height):
            for column in range(width):
                counts: Counter[int] = Counter()
                for dr in range(-self.radius, self.radius + 1):
                    for dc in range(-self.radius, self.radius + 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = row + dr, column + dc
                        if self.wrap:
                            neighbor = read_cell((nr % height) * width + nc % width)
                        elif 0 <= nr < height and 0 <= nc < width:
                            neighbor = read_cell(nr * width + nc)
                        else:
                            neighbor = self.outside
                        counts[neighbor] += 1

                index = row * width + column
                cell = read_cell(index)
                result = cell if self.default is None else self.default
                for source, target, neighbor, condition in self.rules:
                    if source != cell:
                        continue
                    if condition is not None and not _matches_count(condition, counts[neighbor]):
                        continue
                    result = target
                    break
                offset = index * current.cell_width
                if current.cell_width == 1:
                    output[offset] = result
                else:
                    output[offset:offset + current.cell_width] = result.to_bytes(current.cell_width, "little")
        return BinaryState(height, width, bytes(output), current.cell_width)


def step_binary(current_state: BinaryState, automaton: AutomatonDefinition) -> BinaryState:
    """Calculează o generație binară, fără conversie în matrice cu nume de stări."""
    engine = _BinaryEngine(automaton)
    engine.codec.validate(current_state)
    return engine.advance(current_state)


def step(current_state: Grid, automaton: AutomatonDefinition) -> Grid:
    """Interfață textuală compatibilă; calculul intermediar se face binar."""
    engine = _BinaryEngine(automaton)
    return engine.codec.decode(engine.advance(engine.codec.encode(current_state)))


class Simulator:
    """Păstrează numai BinaryState intern; matricele text sunt vederi pentru afișare."""

    def __init__(
        self,
        automaton: AutomatonDefinition,
        initial_state: Grid | BinaryState,
        history: SimulationHistory | None = None,
    ) -> None:
        self._engine = _BinaryEngine(automaton)
        if isinstance(initial_state, BinaryState):
            self._engine.codec.validate(initial_state)
            state = initial_state
        else:
            state = self._engine.codec.encode(initial_state)
        if history is not None:
            if history.automaton != automaton:
                raise ValueError("Istoricul aparține altei definiții de automat.")
            if len(history):
                raise ValueError("Istoricul nu este gol; folosește Simulator.from_history(history).")
            history.append_binary(state)
        self._automaton = automaton
        self._current_state = state
        self._generation = 0
        self._history = history

    @classmethod
    def from_history(cls, history: SimulationHistory) -> Simulator:
        """Reia ultima generație direct din bytes, fără reconstrucție textuală."""
        if history.closed:
            raise ValueError("Redeschide istoricul înainte de a continua simularea.")
        if not len(history):
            raise ValueError("Istoricul nu conține nicio generație.")
        simulator = cls(history.automaton, history.get_binary_state(len(history) - 1))
        simulator._generation = len(history) - 1
        simulator._history = history
        return simulator

    @classmethod
    def from_snapshot(
        cls, automaton: AutomatonDefinition, state: BinaryState, generation: int = 0,
    ) -> Simulator:
        """Pornește de la orice generație citită, fără a modifica istoricul sursă."""
        if type(generation) is not int or generation < 0:
            raise ValueError("generation: trebuie să fie un întreg nenegativ.")
        simulator = cls(automaton, state)
        simulator._generation = generation
        return simulator

    @property
    def automaton(self) -> AutomatonDefinition:
        return self._automaton

    @property
    def current_state(self) -> Grid:
        return self._engine.codec.decode(self._current_state)

    @property
    def current_binary_state(self) -> BinaryState:
        return self._current_state

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def history(self) -> SimulationHistory | None:
        return self._history

    def step_binary(self) -> BinaryState:
        """Avansează și înregistrează numai bytes; nu construiește matrice text."""
        next_state = self._engine.advance(self._current_state)
        if self._history is not None:
            if len(self._history) != self._generation + 1:
                raise RuntimeError("Istoricul a fost modificat în afara simulatorului.")
            self._history.append_binary(next_state)
        self._current_state = next_state
        self._generation += 1
        return next_state

    def step(self) -> Grid:
        """Avansează binar și întoarce o matrice textuală pentru compatibilitate."""
        self.step_binary()
        return self.current_state

    def run_binary(self, generations: int) -> BinaryState:
        if type(generations) is not int or generations < 0:
            raise ValueError("generations: trebuie să fie un întreg mai mare sau egal cu 0.")
        for _ in range(generations):
            self.step_binary()
        return self.current_binary_state

    def run(self, generations: int) -> Grid:
        """Calculează binar toți pașii și decodează numai rezultatul final."""
        self.run_binary(generations)
        return self.current_state
