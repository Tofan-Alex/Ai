"""Conversie explicită JSONL v1 → binar v2, fără modificarea istoricului sursă."""

import hashlib
import json
from pathlib import Path

from .history import HistoryCorruptionError, SimulationHistory, _read_json
from .loader import automaton_from_dict


def convert_legacy_history(
    source: str | Path, destination: str | Path, buffer_size: int | None = None,
) -> int:
    """Copiază stările în ordine, câte una; întoarce numărul generațiilor convertite."""
    source = Path(source)
    metadata = _read_json(source / "metadata.json")
    if type(metadata.get("format_version")) is not int or metadata["format_version"] != 1:
        raise ValueError("Conversia acceptă numai istorice JSONL v1.")
    automaton = automaton_from_dict(metadata.get("automaton"))
    if buffer_size is None:
        buffer_size = metadata.get("buffer_size")

    with SimulationHistory(destination, automaton, buffer_size) as history:
        for index_path in sorted(source.glob("chunk_*.index.json")):
            index = _read_json(index_path)
            start = index.get("start_generation")
            entries = index.get("states")
            if (
                type(start) is not int or start != len(history)
                or index_path.name != f"chunk_{start:012d}.index.json"
                or not isinstance(entries, list) or not entries
            ):
                raise HistoryCorruptionError(f"{index_path}: index JSONL invalid.")
            path = source / f"chunk_{start:012d}.jsonl"
            expected_offset = 0
            try:
                with path.open("rb") as file:
                    for entry in entries:
                        if not isinstance(entry, dict):
                            raise HistoryCorruptionError(f"{index_path}: intrare invalidă.")
                        offset, length = entry.get("offset"), entry.get("length")
                        if (
                            type(offset) is not int or offset != expected_offset
                            or type(length) is not int or length < 2
                        ):
                            raise HistoryCorruptionError(f"{index_path}: poziție invalidă.")
                        # Citirea unei singure linii evită încărcarea unui lot întreg.
                        raw = file.readline()
                        if (
                            len(raw) != length or not raw.endswith(b"\n")
                            or hashlib.sha256(raw[:-1]).hexdigest() != entry.get("hash")
                        ):
                            raise HistoryCorruptionError(f"{path}: hash sau lungime invalidă.")
                        try:
                            grid = json.loads(raw[:-1])
                        except (UnicodeError, json.JSONDecodeError) as error:
                            raise HistoryCorruptionError(f"{path}: matrice JSON invalidă.") from error
                        history.append(grid)
                        expected_offset += length
                    if file.read(1):
                        raise HistoryCorruptionError(f"{path}: date neindexate la sfârșitul lotului.")
            except FileNotFoundError as error:
                raise HistoryCorruptionError(f"{path}: lotul JSONL lipsește.") from error
        return len(history)
