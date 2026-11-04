"""Istoric v2 cu jurnal atomic pentru lotul încă neconfirmat în index.

Un pas este confirmat numai după publicarea jurnalului. Loturile rămân v2;
jurnalul are cel mult buffer_size matrice și un checksum pentru recuperare.
"""

import hashlib
import struct

from cellab import BinaryState, SimulationHistory
from cellab.history import CHUNK_HEADER, CHUNK_MAGIC, HistoryCorruptionError, _atomic_write


class DurableHistory(SimulationHistory):
    def append_binary(self, state):
        generation = super().append_binary(state)
        first = self._buffer[0]
        header = CHUNK_HEADER.pack(CHUNK_MAGIC, self.persisted_count, len(self._buffer),
                                   first.height, first.width, first.cell_width)
        payload = header + b"".join(frame.data for frame in self._buffer)
        _atomic_write(self.directory / "pending.bin", payload + hashlib.sha256(payload).digest())
        return generation

    def flush(self):
        super().flush()
        (self.directory / "pending.bin").unlink(missing_ok=True)

    @classmethod
    def open(cls, directory):
        history = super().open(directory)
        path = history.directory / "pending.bin"
        if not path.exists():
            return history
        raw = path.read_bytes()
        if len(raw) < CHUNK_HEADER.size + 32 or hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
            raise HistoryCorruptionError(f"{path}: jurnal incomplet sau checksum invalid.")
        payload = raw[:-32]
        try:
            marker, start, count, height, width, cell_width = CHUNK_HEADER.unpack_from(payload)
        except struct.error as error:
            raise HistoryCorruptionError(f"{path}: antet invalid.") from error
        frame_size = height * width * cell_width
        if (marker != CHUNK_MAGIC or not 1 <= count <= history.buffer_size or
                not height or not width or cell_width != history._codec.cell_width or
                len(payload) != CHUNK_HEADER.size + count * frame_size or start > len(history)):
            raise HistoryCorruptionError(f"{path}: jurnal invalid sau generații lipsă.")
        for offset in range(count):
            pos = CHUNK_HEADER.size + offset * frame_size
            state = BinaryState(height, width, payload[pos:pos + frame_size], cell_width)
            generation = start + offset
            if generation < len(history):
                if history.get_binary_state(generation) != state:
                    raise HistoryCorruptionError(f"{path}: jurnalul diferă de lotul confirmat.")
            else:
                # Recuperarea nu rescrie jurnalul până când toate datele sunt citite.
                SimulationHistory.append_binary(history, state)
        history.flush()
        return history
