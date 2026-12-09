"""Loturi v2 și jurnal incremental, cu câte un checksum și fsync/generație."""

import hashlib
import os

from cellab import BinaryState, InvalidWorldState, SimulationHistory
from cellab.history import CHUNK_HEADER, CHUNK_MAGIC, HistoryCorruptionError, _atomic_write

JOURNAL_MAGIC = b"CLBWAL03"


def _append_record(path, record):
    """Nu rescrie prefixul confirmat; o scriere eșuată își retrage coada."""
    with path.open('r+b') as file:
        file.seek(0, os.SEEK_END)
        offset = file.tell()
        try:
            file.write(record)
            file.flush()
            os.fsync(file.fileno())
        except OSError:
            file.seek(offset)
            file.truncate()
            file.flush()
            os.fsync(file.fileno())
            raise


class DurableHistory(SimulationHistory):
    def append_binary(self, state):
        if getattr(self, '_failed', False):
            raise RuntimeError("Redeschide istoricul după o scriere eșuată.")
        try:
            generation = super().append_binary(state)
            header = CHUNK_HEADER.pack(CHUNK_MAGIC, generation, 1,
                                       state.height, state.width, state.cell_width)
            payload = header + state.data
            record = payload + hashlib.sha256(payload).digest()
            path = self.directory / 'pending.bin'
            if len(self._buffer) == 1:
                _atomic_write(path, JOURNAL_MAGIC + record)
            else:
                _append_record(path, record)
            return generation
        except OSError:
            self._failed = True  # close() nu poate publica pasul neconfirmat.
            raise

    def flush(self):
        if getattr(self, '_failed', False):
            raise RuntimeError("Redeschide istoricul după o scriere eșuată.")
        super().flush()
        (self.directory / 'pending.bin').unlink(missing_ok=True)

    def close(self):
        if getattr(self, '_failed', False):
            self._closed = True
        else:
            super().close()

    @classmethod
    def open(cls, directory):
        history = super().open(directory)
        path = history.directory / 'pending.bin'
        if not path.exists():
            return history
        records = history._read_records(path.read_bytes(), path)
        for generation, state in records:
            if generation > len(history):
                raise HistoryCorruptionError(f"{path}: generații lipsă.")
            if generation < len(history):
                if history.get_binary_state(generation) != state:
                    raise HistoryCorruptionError(f"{path}: jurnalul diferă de lotul confirmat.")
            else:
                SimulationHistory.append_binary(history, state)
        history.flush()
        return history

    def _read_records(self, raw, path):
        if not raw.startswith(JOURNAL_MAGIC):
            # Jurnalul atomic anterior: un lot întreg și un singur checksum.
            if len(raw) < CHUNK_HEADER.size + 32 or hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
                raise HistoryCorruptionError(f"{path}: jurnal incomplet sau checksum invalid.")
            return self._decode_record(raw[:-32], path, legacy=True)
        offset = len(JOURNAL_MAGIC)
        records = []
        while offset < len(raw):
            remaining = len(raw) - offset
            if remaining < CHUNK_HEADER.size:
                break  # Numai coada ultimei scrieri poate fi incompletă.
            header = raw[offset:offset + CHUNK_HEADER.size]
            marker, generation, count, height, width, cell_width = CHUNK_HEADER.unpack(header)
            if marker != CHUNK_MAGIC or count != 1 or not height or not width or cell_width != self._codec.cell_width:
                raise HistoryCorruptionError(f"{path}: antet de jurnal invalid.")
            shape = (height, width)
            expected = (records[0][1].height, records[0][1].width) if records else self._shape
            if expected is not None and shape != expected:
                raise HistoryCorruptionError(f"{path}: dimensiuni neconsecutive în jurnal.")
            size = CHUNK_HEADER.size + height * width * cell_width
            if remaining < size + 32:
                break
            payload = raw[offset:offset + size]
            if hashlib.sha256(payload).digest() != raw[offset + size:offset + size + 32]:
                raise HistoryCorruptionError(f"{path}: checksum invalid.")
            if records and generation != records[-1][0] + 1:
                raise HistoryCorruptionError(f"{path}: generații neconsecutive.")
            records.extend(self._decode_record(payload, path))
            if len(records) > self.buffer_size:
                raise HistoryCorruptionError(f"{path}: jurnal mai mare decât bufferul.")
            offset += size + 32
        if not records:
            raise HistoryCorruptionError(f"{path}: jurnal fără generații complete.")
        return records

    def _decode_record(self, payload, path, legacy=False):
        marker, start, count, height, width, cell_width = CHUNK_HEADER.unpack_from(payload)
        frame_size = height * width * cell_width
        if (marker != CHUNK_MAGIC or not 1 <= count <= self.buffer_size or
                not height or not width or cell_width != self._codec.cell_width or
                len(payload) != CHUNK_HEADER.size + count * frame_size or
                not legacy and count != 1):
            raise HistoryCorruptionError(f"{path}: jurnal invalid.")
        records = []
        for offset in range(count):
            pos = CHUNK_HEADER.size + offset * frame_size
            state = BinaryState(height, width, payload[pos:pos + frame_size], cell_width)
            try:
                self._codec.validate(state)
            except InvalidWorldState as error:
                raise HistoryCorruptionError(f"{path}: cod de stare invalid.") from error
            if self._shape is not None and (height, width) != self._shape:
                raise HistoryCorruptionError(f"{path}: dimensiuni diferite de loturile confirmate.")
            records.append((start + offset, state))
        return records
