"""Lightweight, privacy-safe RMS-only microphone tracker (never records or saves audio).

Computes scalar RMS amplitude in memory over short chunks and tracks cumulative
speech/sound vs. silence durations for exploratory multimodal telemetry.
"""
from dataclasses import asdict, dataclass
import threading
import time

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

try:
    import sounddevice as sd  # type: ignore
except ImportError:  # pragma: no cover
    sd = None


@dataclass
class AudioSnapshot:
    mic_ok: bool = False
    is_speaking: bool | None = None
    rms_level: float | None = None
    speech_time_sec: float | None = None
    silence_time_sec: float | None = None
    updated_at: float = 0.0
    error: str = ""

    @property
    def status_label(self) -> str:
        if not self.mic_ok:
            return "Mic Offline"
        return "Sound Detected" if self.is_speaking else "Quiet"

    def to_dict(self) -> dict:
        return asdict(self)


class AudioTracker:
    """Opt-in background RMS-only microphone sampler (zero audio recording)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        block_duration_sec: float = 0.20,
        rms_speech_threshold: float = 0.015,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_duration_sec = block_duration_sec
        self.rms_speech_threshold = rms_speech_threshold

        self._lock = threading.Lock()
        self._stream = None
        self._running = False
        self._snapshot = AudioSnapshot()
        self._speech_sec: float = 0.0
        self._silence_sec: float = 0.0
        self._last_chunk_ts: float | None = None

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        if sd is None or np is None:
            with self._lock:
                self._snapshot = AudioSnapshot(
                    mic_ok=False, updated_at=time.monotonic(), error="sounddevice not installed"
                )
            return

        blocksize = max(256, int(self.sample_rate * self.block_duration_sec))
        self._last_chunk_ts = time.monotonic()

        def callback(indata, frames, _time_info, status) -> None:
            now = time.monotonic()
            rms = float(np.sqrt(np.mean(np.square(indata)))) if frames > 0 else 0.0
            speaking = rms >= self.rms_speech_threshold
            with self._lock:
                dt = max(0.0, now - (self._last_chunk_ts or now))
                dt = min(dt, 1.0)
                self._last_chunk_ts = now
                if speaking:
                    self._speech_sec = round(self._speech_sec + dt, 2)
                else:
                    self._silence_sec = round(self._silence_sec + dt, 2)
                self._snapshot = AudioSnapshot(
                    mic_ok=True,
                    is_speaking=speaking,
                    rms_level=round(rms, 4),
                    speech_time_sec=self._speech_sec,
                    silence_time_sec=self._silence_sec,
                    updated_at=now,
                    error="" if not status else str(status),
                )

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                callback=callback,
            )
            self._stream.start()
            self._running = True
            with self._lock:
                self._snapshot = AudioSnapshot(
                    mic_ok=True,
                    is_speaking=False,
                    rms_level=0.0,
                    speech_time_sec=self._speech_sec,
                    silence_time_sec=self._silence_sec,
                    updated_at=time.monotonic(),
                )
        except Exception as exc:
            self._stream = None
            self._running = False
            with self._lock:
                self._snapshot = AudioSnapshot(
                    mic_ok=False, updated_at=time.monotonic(), error=f"Mic unavailable: {exc}"
                )

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        with self._lock:
            self._snapshot = AudioSnapshot()

    def reset(self) -> None:
        with self._lock:
            self._speech_sec = 0.0
            self._silence_sec = 0.0
            self._last_chunk_ts = time.monotonic()
            if self._snapshot.mic_ok:
                self._snapshot.speech_time_sec = 0.0
                self._snapshot.silence_time_sec = 0.0

    def get_snapshot(self) -> AudioSnapshot:
        with self._lock:
            s = self._snapshot
            if not s.mic_ok:
                return AudioSnapshot(mic_ok=False, updated_at=s.updated_at, error=s.error)
            return AudioSnapshot(
                mic_ok=s.mic_ok,
                is_speaking=s.is_speaking,
                rms_level=s.rms_level,
                speech_time_sec=s.speech_time_sec,
                silence_time_sec=s.silence_time_sec,
                updated_at=s.updated_at,
                error=s.error,
            )
