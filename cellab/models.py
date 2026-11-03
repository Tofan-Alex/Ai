"""Structuri imutabile pentru definițiile automatelor.

Aceste clase descriu datele. Loader-ul validează definițiile JSON înainte
de a construi modelele. Construirea manuală a unui model nu validează
automat valorile, iar calcularea generațiilor aparține motorului.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Neighborhood:
    """Vecinătate Moore: pătratul de rază ``radius``, fără celula centrală."""

    type: Literal["moore"] = "moore"
    radius: int = 1


@dataclass(frozen=True)
class Boundary:
    """Margini fixe cu o stare exterioară sau margini periodice (wrap)."""

    type: Literal["fixed", "wrap"]
    outside_state: str | None = None


@dataclass(frozen=True)
class NeighborCondition:
    """Condiție asupra numărului de vecini aflați într-o anumită stare.

    Se folosește una dintre variante: ``count``, ``count_in`` sau un
    interval definit prin ``min`` și/sau ``max``. Limitele sunt inclusive.
    """

    state: str
    count: int | None = None
    count_in: tuple[int, ...] | None = None
    min: int | None = None
    max: int | None = None


@dataclass(frozen=True)
class Rule:
    """Tranziție locală; fără ``neighbors``, depinde doar de starea curentă."""

    current_state: str
    next_state: str
    neighbors: NeighborCondition | None = None


@dataclass(frozen=True)
class AutomatonDefinition:
    """Definiție completă; prima regulă aplicabilă stabilește starea următoare.

    ``default`` este o stare declarată sau valoarea rezervată ``keep``,
    care păstrează starea curentă dacă nu se aplică nicio regulă.
    """

    schema_version: int
    name: str
    states: tuple[str, ...]
    neighborhood: Neighborhood
    boundary: Boundary
    rules: tuple[Rule, ...]
    default: str
