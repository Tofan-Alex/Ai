"""Conversii și metadate comune datasetului și modelului."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from cellab import BinaryCodec, BinaryState, automaton_to_dict, load_automaton

ROOT = Path(__file__).resolve().parents[1]
AUTOMATA = ("game_of_life", "brians_brain", "forest_fire")
SPLITS = ("train", "validation", "test")
DEVICE_CHOICES = ("auto", "mps", "cuda", "cpu")


def configure_console():
    # PowerShell redirecționat poate porni Python cu cp1252.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def definition_for(slug):
    if slug not in AUTOMATA:
        raise ValueError(f"Automat necunoscut: {slug}.")
    return load_automaton(ROOT / "automata" / f"{slug}.json")


def fingerprint(definition):
    raw = json.dumps(automaton_to_dict(definition), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def to_array(state):
    return np.frombuffer(state.data, dtype=f"<u{state.cell_width}").reshape(state.height, state.width)


def to_state(array, definition):
    array = np.asarray(array)
    if array.ndim != 2 or not all(array.shape) or array.dtype.kind not in "ui":
        raise ValueError("Matricea trebuie să conțină coduri întregi, pe două dimensiuni.")
    if np.any(array < 0) or np.any(array >= len(definition.states)):
        raise ValueError("Matricea conține coduri de stare necunoscute.")
    width = BinaryCodec(definition).cell_width
    return BinaryState(*array.shape, array.astype(f"<u{width}").tobytes(), width)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fresh_directory(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Directorul {path} nu este gol. Alege alt director pentru a păstra experimentul existent.")
    path.mkdir(parents=True, exist_ok=True)
    return path
