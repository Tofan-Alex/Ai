"""Playback timing and relative navigation independent of stale widget renders."""

import time
from dataclasses import dataclass

PLAYBACK_RATES = {"Lentă": 1., "Medie": 6., "Foarte rapidă": 24.}


@dataclass
class FramePlayback:
    frame: int = 0
    running: bool = False
    rate: float = 6.
    next_due: float = 0.

    def seek(self, frame, maximum):
        self.frame = max(0, min(int(frame), maximum))
        self.running = False

    def move(self, delta, maximum):
        self.seek(self.frame + delta, maximum)

    def toggle(self, maximum, now=None):
        if self.running:
            self.running = False
        else:
            if self.frame >= maximum:
                self.frame = 0
            self.running = self.frame < maximum
            self.next_due = (time.monotonic() if now is None else now) + 1 / self.rate

    def set_rate(self, rate, now=None):
        self.rate = rate
        self.next_due = (time.monotonic() if now is None else now) + 1 / self.rate

    def tick(self, maximum, now=None):
        now = time.monotonic() if now is None else now
        if not self.running or now < self.next_due:
            return False
        self.frame = min(maximum, self.frame + 1)
        self.running = self.frame < maximum
        # Never jump over unseen frames or accumulate an unbounded catch-up loop.
        self.next_due = max(self.next_due + 1 / self.rate, now)
        return True
