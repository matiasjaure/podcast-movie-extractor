"""How far a job is and how long it still needs, for the progress panel of the page.

The pipeline calls `progress(message, stage, done, **facts)`. `done` (0..1) is only given by the
stages that can measure it; the others are timed against a guess.
"""
from __future__ import annotations

import os
import threading
import time

STAGES = {
    "download": "Descargar el episodio",
    "transcribe": "Transcribir el audio",
    "voices": "Distinguir las voces",
    "names": "Reconocer quién habla",
    "extract": "Buscar las películas",
    "tmdb": "Completar las fichas",
    "relate": "Relacionar las películas",
}
TEXT_ONLY = ("extract", "tmdb", "relate")
FIXED = {"download": 15, "names": 15, "tmdb": 25, "relate": 25}  # seconds, first guesses
# First guesses, x length of the audio on 8 cores, 5 of which transcribe while the other 3 tell the voices apart.
WHISPER = {"tiny": 0.02, "base": 0.03, "small": 0.06, "medium": 0.14, "large-v3-turbo": 0.14, "large-v3": 0.3}
WHISPER["cloudflare"] = 0.02
VOICES = {"cloudflare": 0.05}  # what is left of it by then: almost nothing (0.02), unless the cloud transcribes
CORES = os.cpu_count() or 1
PART_SECONDS = 25  # one LLM call, which covers about 26 minutes of audio; 4 at once
PART_AUDIO = 26 * 60

# What the audio stages really took on this machine, x length of the audio: later jobs start with a better guess.
measured: dict[tuple[str, str], float] = {}


class Progress:
    def __init__(self, stages, whisper: str = "large-v3-turbo", audio_seconds: float = 0, clock=time.monotonic):
        self.stages = list(stages)
        self.whisper = whisper
        self.facts: dict = {"audio_seconds": audio_seconds} if audio_seconds > 0 else {}
        self.clock = clock
        self.lock = threading.Lock()
        self.created = clock()
        self.started = self.ended = None  # None while waiting in the queue / running
        self.current = -1
        self.begun = 0.0  # when the current stage began
        self.done: float | None = None
        self.done_at = 0.0  # seconds into the stage when `done` was last reported
        self.took: dict[str, float] = {}
        self.percent = 0

    def start(self) -> None:
        """The job left the queue."""
        with self.lock:
            self.started = self.clock()

    def __call__(self, message: str, stage: str | None = None, done: float | None = None, **facts) -> None:
        with self.lock:
            now = self.clock()
            if self.started is None:
                self.started = now
            self.whisper = facts.pop("whisper", self.whisper)  # it had to use another one
            self.facts.update({k: v for k, v in facts.items() if v})
            if stage in self.stages and self.stages.index(stage) > self.current:
                self._close(now)
                self.current, self.begun, self.done = self.stages.index(stage), now, None
            if done is not None:
                self.done, self.done_at = min(max(done, 0), 1), now - self.begun

    def finish(self) -> None:
        with self.lock:
            now = self.clock()
            self._close(now)
            self.ended = now

    def _close(self, now: float) -> None:
        if self.current < 0:
            return
        stage, took = self.stages[self.current], now - self.begun
        self.took[stage] = took
        # Without `done` it came from the cache, which says nothing about the machine's speed.
        if stage in ("transcribe", "voices") and self.done and self.facts.get("audio_seconds"):
            measured[stage, self.whisper] = took / self.facts["audio_seconds"]

    def _guess(self, stage: str) -> float:
        audio = self.facts.get("audio_seconds", 3600)
        if stage == "extract":
            return PART_SECONDS * -(-self.facts.get("parts", max(1, -(-audio // PART_AUDIO))) // 4)
        if stage in ("transcribe", "voices"):
            rate = WHISPER.get(self.whisper, 0.14) if stage == "transcribe" else VOICES.get(self.whisper, 0.02)
            slower = 1 if (stage, self.whisper) == ("transcribe", "cloudflare") else 8 / CORES
            return audio * measured.get((stage, self.whisper), rate * slower)
        return FIXED[stage]

    def _remaining(self, now: float) -> float:
        left = sum(self._guess(s) for s in self.stages[self.current + 1:])
        if self.current >= 0:
            total, spent = self._guess(self.stages[self.current]), now - self.begun
            if self.done:  # trust the measured pace more and more; fully from 15% on
                trust = min(1, self.done / 0.15)
                total = (1 - trust) * total + trust * self.done_at / self.done
            left += max(total - spent, total * 0.05)  # late is still not finished
        return left

    def snapshot(self) -> dict:
        with self.lock:
            now = self.ended or self.clock()
            eta = None
            if self.ended:
                self.percent = 100
            elif self.started is not None:
                eta = self._remaining(now)
                spent = now - self.started
                self.percent = max(self.percent, min(99, int(100 * spent / (spent + eta))))  # never goes back
            stages = []
            for i, s in enumerate(self.stages):
                active = i == self.current and not self.ended
                seconds = now - self.begun if active else self.took.get(s)
                stages.append({"id": s, "name": STAGES[s], "seconds": seconds,
                               "state": "active" if active else "done" if s in self.took else "skipped" if i < self.current else "pending",
                               "done": self.done if active else None})
            return {"elapsed": now - self.created, "eta": eta, "percent": self.percent,
                    "stages": stages, "facts": dict(self.facts)}
