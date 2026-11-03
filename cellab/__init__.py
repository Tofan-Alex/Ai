"""Modele, încărcarea definițiilor și motorul de simulare CelLab."""

from .loader import automaton_from_dict, automaton_to_dict, load_automaton
from .binary import BinaryCodec, BinaryState
from .models import (
    AutomatonDefinition,
    Boundary,
    Neighborhood,
    NeighborCondition,
    Rule,
)
from .validation import InvalidAutomatonDefinition, validate_definition
from .simulator import Grid, InvalidWorldState, Simulator, step, step_binary
from .history import CycleInfo, HistoryCorruptionError, SimulationHistory
from .migration import convert_legacy_history

__all__ = [
    "AutomatonDefinition",
    "Boundary",
    "Neighborhood",
    "NeighborCondition",
    "Rule",
    "InvalidAutomatonDefinition",
    "load_automaton",
    "validate_definition",
    "Grid",
    "InvalidWorldState",
    "Simulator",
    "step",
    "automaton_from_dict",
    "automaton_to_dict",
    "CycleInfo",
    "HistoryCorruptionError",
    "SimulationHistory",
    "BinaryCodec",
    "BinaryState",
    "step_binary",
    "convert_legacy_history",
]
