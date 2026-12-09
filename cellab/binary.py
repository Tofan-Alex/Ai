"""Matrice compacte: coduri numerice little-endian, fără nume de stări în payload."""

from dataclasses import dataclass
from struct import iter_unpack

import numpy as np

from .models import AutomatonDefinition


Grid = list[list[str]]


class InvalidWorldState(ValueError):
    """O matrice textuală sau binară nu respectă definiția automatului."""


def validate_grid(grid: object, automaton: AutomatonDefinition) -> None:
    if not isinstance(grid, list) or not grid:
        raise InvalidWorldState("Matricea trebuie să fie o listă nevidă de linii.")
    width = None
    for row_index, row in enumerate(grid):
        if not isinstance(row, list) or not row:
            raise InvalidWorldState(f"grid[{row_index}]: linia trebuie să fie o listă nevidă.")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidWorldState(f"grid[{row_index}]: toate liniile trebuie să aibă {width} celule.")
        for column_index, state in enumerate(row):
            if not isinstance(state, str) or state not in automaton.states:
                raise InvalidWorldState(
                    f"grid[{row_index}][{column_index}]: stare invalidă {state!r}. "
                    f"Stări permise: {', '.join(automaton.states)}."
                )


@dataclass(frozen=True)
class BinaryState:
    """Generație imutabilă; codul unei stări este poziția ei în automaton.states.

    Datele sunt ordonate pe linii. Se folosesc 1, 2 sau 4 bytes/celulă,
    little-endian, în funcție de numărul stărilor permise.
    """

    height: int
    width: int
    data: bytes
    cell_width: int = 1

    def __post_init__(self) -> None:
        if (
            type(self.height) is not int or self.height < 1
            or type(self.width) is not int or self.width < 1
            or type(self.cell_width) is not int or self.cell_width not in (1, 2, 4)
        ):
            raise InvalidWorldState("Dimensiuni sau număr de bytes/celulă invalid.")
        if not isinstance(self.data, bytes):
            raise InvalidWorldState("Payload-ul unei BinaryState trebuie să fie bytes imutabili.")
        if len(self.data) != self.height * self.width * self.cell_width:
            raise InvalidWorldState("Lungimea payload-ului nu corespunde dimensiunilor matricei.")

    def cell_id(self, index: int) -> int:
        if not 0 <= index < self.height * self.width:
            raise IndexError(index)
        if self.cell_width == 1:
            return self.data[index]
        offset = index * self.cell_width
        return int.from_bytes(self.data[offset:offset + self.cell_width], "little")

    def iter_ids(self):
        if self.cell_width == 1:
            yield from self.data
        else:
            code = "<H" if self.cell_width == 2 else "<I"
            for (value,) in iter_unpack(code, self.data):
                yield value


class BinaryCodec:
    """Conversie la intrarea/ieșirea sistemului; nucleul simulării folosește bytes."""

    def __init__(self, automaton: AutomatonDefinition) -> None:
        self.automaton = automaton
        self.state_ids = {state: index for index, state in enumerate(automaton.states)}
        count = len(automaton.states)
        if count <= 256:
            self.cell_width = 1
        elif count <= 65536:
            self.cell_width = 2
        elif count <= 2 ** 32:
            self.cell_width = 4
        else:
            raise ValueError("Formatul binar suportă cel mult 2**32 stări distincte.")

    def encode(self, grid: Grid) -> BinaryState:
        validate_grid(grid, self.automaton)
        values = (self.state_ids[cell] for row in grid for cell in row)
        if self.cell_width == 1:
            data = bytes(values)
        else:
            data = b"".join(value.to_bytes(self.cell_width, "little") for value in values)
        return BinaryState(len(grid), len(grid[0]), data, self.cell_width)

    def validate(self, state: BinaryState) -> None:
        if not isinstance(state, BinaryState):
            raise InvalidWorldState("Se așteaptă o BinaryState.")
        if state.cell_width != self.cell_width:
            raise InvalidWorldState("Numărul de bytes/celulă nu corespunde definiției automatului.")
        values = np.frombuffer(state.data, dtype=f'<u{state.cell_width}')
        if np.any(values >= len(self.automaton.states)):
            raise InvalidWorldState("Payload-ul binar conține un cod de stare necunoscut.")

    def decode(self, state: BinaryState) -> Grid:
        self.validate(state)
        values = iter(state.iter_ids())
        names = self.automaton.states
        return [[names[next(values)] for _ in range(state.width)] for _ in range(state.height)]
