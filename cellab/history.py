"""Istoric binar: buffer limitat, hash-uri și acces direct la orice generație."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .binary import BinaryCodec, BinaryState, Grid, InvalidWorldState
from .loader import automaton_from_dict, automaton_to_dict
from .models import AutomatonDefinition


# Fără padding nativ: același format little-endian pe orice calculator.
CHUNK_HEADER = struct.Struct("<8sQQQQB")
INDEX_HEADER = struct.Struct("<8sQQ")
CHUNK_MAGIC = b"CLBCHN02"
INDEX_MAGIC = b"CLBIDX02"
HASH_HEADER = struct.Struct("<QQB")


class HistoryCorruptionError(ValueError):
    """Un lot sau index nu corespunde formatului ori hash-ului salvat."""


@dataclass(frozen=True)
class CycleInfo:
    start_generation: int
    repeated_generation: int

    @property
    def period(self) -> int:
        return self.repeated_generation - self.start_generation


def _digest(state: BinaryState) -> bytes:
    digest = hashlib.sha256(HASH_HEADER.pack(state.height, state.width, state.cell_width))
    digest.update(state.data)
    return digest.digest()


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, data: dict) -> None:
    _atomic_write(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise HistoryCorruptionError(f"{path}: JSON invalid.") from error
    if not isinstance(data, dict):
        raise HistoryCorruptionError(f"{path}: se așteaptă un obiect JSON.")
    return data


class SimulationHistory:
    """Hash pentru fiecare generație și cel mult n BinaryState în buffer.

    Metadatele și definiția originală sunt JSON. Matricele și indexurile de
    rulare sunt binare. Un experiment are un singur scriitor; close() sau
    context manager-ul confirmă inclusiv ultimul lot incomplet.
    """

    def __init__(
        self, directory: str | Path, automaton: AutomatonDefinition, buffer_size: int = 100,
    ) -> None:
        if type(buffer_size) is not int or buffer_size < 1:
            raise ValueError("buffer_size: trebuie să fie un întreg pozitiv.")
        definition = automaton_to_dict(automaton)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        self._initialize(directory, automaton, buffer_size)
        _atomic_json(directory / "metadata.json", {
            "format_version": 2, "buffer_size": buffer_size, "automaton": definition,
        })

    def _initialize(self, directory: Path, automaton: AutomatonDefinition, buffer_size: int) -> None:
        self._directory = directory
        self._automaton = automaton
        self._codec = BinaryCodec(automaton)
        self._buffer_size = buffer_size
        self._hashes: list[bytes] = []
        self._hash_generations: dict[bytes, list[int]] = {}
        self._locations: list[tuple[Path, int, int]] = []
        self._buffer: list[BinaryState] = []
        self._shape: tuple[int, int] | None = None
        self._cycle: CycleInfo | None = None
        self._closed = False

    @classmethod
    def open(cls, directory: str | Path) -> SimulationHistory:
        """Reconstruiește hash-urile/indexul; nu decodează matrice în nume de stări."""
        directory = Path(directory)
        metadata = _read_json(directory / "metadata.json")
        version = metadata.get("format_version")
        if type(version) is int and version == 1:
            raise ValueError(
                "Istoric JSONL v1: convertește-l într-un director nou cu "
                "--convert-jsonl DIRECTOR_VECHI --output DIRECTOR_NOU."
            )
        if type(version) is not int or version != 2:
            raise HistoryCorruptionError("metadata.format_version: versiune nesuportată.")
        buffer_size = metadata.get("buffer_size")
        if type(buffer_size) is not int or buffer_size < 1:
            raise HistoryCorruptionError("metadata.buffer_size: valoare invalidă.")
        automaton = automaton_from_dict(metadata.get("automaton"))
        history = cls.__new__(cls)
        history._initialize(directory, automaton, buffer_size)
        for index_path in sorted(directory.glob("chunk_*.idx")):
            history._load_index(index_path)

        if len(history):
            history.get_binary_state(0)
            for generations in history._hash_generations.values():
                for position in range(1, len(generations)):
                    generation = generations[position]
                    if history._cycle is not None and generation >= history._cycle.repeated_generation:
                        break
                    state = history.get_binary_state(generation)
                    for previous in generations[:position]:
                        if history.get_binary_state(previous) == state:
                            history._cycle = CycleInfo(previous, generation)
                            break
        return history

    def _load_index(self, index_path: Path) -> None:
        raw = index_path.read_bytes()
        if len(raw) < INDEX_HEADER.size:
            raise HistoryCorruptionError(f"{index_path}: antet de index incomplet.")
        magic, start, count = INDEX_HEADER.unpack_from(raw)
        stem = f"chunk_{start:012d}"
        if (
            magic != INDEX_MAGIC or start != len(self)
            or not 1 <= count <= self.buffer_size
            or len(raw) != INDEX_HEADER.size + count * 32
            or index_path.name != f"{stem}.idx"
        ):
            raise HistoryCorruptionError(f"{index_path}: index invalid sau generații lipsă/suprapuse.")

        data_path = self.directory / f"{stem}.bin"
        try:
            with data_path.open("rb") as file:
                header = file.read(CHUNK_HEADER.size)
                size = os.fstat(file.fileno()).st_size
        except FileNotFoundError as error:
            raise HistoryCorruptionError(f"{data_path}: lotul lipsește.") from error
        if len(header) != CHUNK_HEADER.size:
            raise HistoryCorruptionError(f"{data_path}: antet incomplet.")
        marker, data_start, data_count, height, width, cell_width = CHUNK_HEADER.unpack(header)
        frame_size = height * width * cell_width
        if (
            marker != CHUNK_MAGIC or data_start != start or data_count != count
            or height < 1 or width < 1 or cell_width != self._codec.cell_width
            or size != CHUNK_HEADER.size + count * frame_size
            or (self._shape is not None and self._shape != (height, width))
        ):
            raise HistoryCorruptionError(f"{data_path}: antet, dimensiuni sau lungime invalidă.")
        self._shape = (height, width)
        for position in range(count):
            digest_start = INDEX_HEADER.size + position * 32
            digest = raw[digest_start:digest_start + 32]
            generation = len(self)
            self._hashes.append(digest)
            self._hash_generations.setdefault(digest, []).append(generation)
            self._locations.append((data_path, CHUNK_HEADER.size + position * frame_size, frame_size))

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def automaton(self) -> AutomatonDefinition:
        return self._automaton

    @property
    def buffer_size(self) -> int:
        return self._buffer_size

    @property
    def buffered_count(self) -> int:
        return len(self._buffer)

    @property
    def persisted_count(self) -> int:
        return len(self._locations)

    @property
    def hashes(self) -> tuple[str, ...]:
        """Formă hexazecimală pentru afișare; intern hash-urile au câte 32 bytes."""
        return tuple(digest.hex() for digest in self._hashes)

    @property
    def cycle(self) -> CycleInfo | None:
        return self._cycle

    @property
    def closed(self) -> bool:
        return self._closed

    def __len__(self) -> int:
        return len(self._hashes)

    def append(self, grid: Grid) -> int:
        """Compatibilitate pentru matrici cu nume de stări, convertite o singură dată."""
        return self.append_binary(self._codec.encode(grid))

    def append_binary(self, state: BinaryState) -> int:
        if self.closed:
            raise RuntimeError("Istoricul este închis.")
        self._codec.validate(state)
        shape = (state.height, state.width)
        if self._shape is not None and shape != self._shape:
            raise InvalidWorldState("Dimensiunile matricei nu se pot schimba în același experiment.")
        digest = _digest(state)
        generation = len(self)
        cycle = None
        if self._cycle is None:
            for previous in self._hash_generations.get(digest, ()):
                if self.get_binary_state(previous) == state:
                    cycle = CycleInfo(previous, generation)
                    break
        if len(self._buffer) == self.buffer_size:
            self.flush()
        self._buffer.append(state)  # Imutabil: poate fi partajat în siguranță cu simulatorul.
        self._hashes.append(digest)
        self._hash_generations.setdefault(digest, []).append(generation)
        self._shape = shape
        if cycle is not None:
            self._cycle = cycle
        return generation

    def get_binary_state(self, generation: int) -> BinaryState:
        """Un singur seek/read; nu parsează JSON și nu încarcă întregul lot."""
        if type(generation) is not int or not 0 <= generation < len(self):
            raise IndexError(f"Generație inexistentă: {generation!r}.")
        if generation >= self.persisted_count:
            return self._buffer[generation - self.persisted_count]
        path, offset, length = self._locations[generation]
        try:
            with path.open("rb") as file:
                file.seek(offset)
                raw = file.read(length)
        except FileNotFoundError as error:
            raise HistoryCorruptionError(f"{path}: lotul lipsește.") from error
        try:
            state = BinaryState(*self._shape, raw, self._codec.cell_width)
            self._codec.validate(state)
        except InvalidWorldState as error:
            raise HistoryCorruptionError(f"{path}: matrice invalidă la generația {generation}.") from error
        if _digest(state) != self._hashes[generation]:
            raise HistoryCorruptionError(f"{path}: hash invalid la generația {generation}.")
        return state

    def get_state(self, generation: int) -> Grid:
        """Vedere pentru afișare; decodifică numai generația cerută."""
        return self._codec.decode(self.get_binary_state(generation))

    def _range(self, start: int, stop: int | None) -> range:
        if stop is None:
            stop = len(self)
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(self):
            raise ValueError("Interval de generații invalid.")
        return range(start, stop)

    def iter_binary_states(self, start: int = 0, stop: int | None = None) -> Iterator[BinaryState]:
        for generation in self._range(start, stop):
            yield self.get_binary_state(generation)

    def iter_states(self, start: int = 0, stop: int | None = None) -> Iterator[Grid]:
        for generation in self._range(start, stop):
            yield self.get_state(generation)

    def flush(self) -> None:
        if self.closed:
            raise RuntimeError("Istoricul este închis.")
        if not self._buffer:
            return
        start, count = self.persisted_count, len(self._buffer)
        stem = f"chunk_{start:012d}"
        data_path = self.directory / f"{stem}.bin"
        index_path = self.directory / f"{stem}.idx"
        if index_path.exists():
            raise FileExistsError(f"{index_path}: lot deja confirmat; folosește un singur scriitor.")
        first = self._buffer[0]
        header = CHUNK_HEADER.pack(
            CHUNK_MAGIC, start, count, first.height, first.width, first.cell_width,
        )
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
                file.write(header)
                for state in self._buffer:
                    file.write(state.data)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(data_path)
            index = INDEX_HEADER.pack(INDEX_MAGIC, start, count)
            index += b"".join(self._hashes[start:start + count])
            _atomic_write(index_path, index)  # Publicat ultimul: marcaj de confirmare.
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        frame_size = len(first.data)
        self._locations.extend(
            (data_path, CHUNK_HEADER.size + position * frame_size, frame_size)
            for position in range(count)
        )
        self._buffer.clear()

    def close(self) -> None:
        if not self.closed:
            self.flush()
            self._closed = True

    def __enter__(self) -> SimulationHistory:
        if self.closed:
            raise RuntimeError("Istoricul este închis.")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
