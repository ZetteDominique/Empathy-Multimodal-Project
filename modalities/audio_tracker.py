from dataclasses import dataclass, asdict
import math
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
    speaking: bool = False
    rms_level: float = 0.0
    speech_sec: float = 0.0
    silence_sec: float = 0.0
    updated_at: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class AudioTracker:
    """Background microphone RMS / voice-activity sampler for telemetry."""

    def __init__(
        self,
        device: int | str | None = None,
        sample_rate: int = 16000,
        block_duration_sec: float = 0.2,
        speech_rms_threshold: float = 0.02,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.block_duration_sec = block_duration_sec
        self.speech_rms_threshold = speech_rms_threshold

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot = AudioSnapshot()
        self._segment_since: float | None = None
        self._segment_is_speaking: bool | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="audio-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _accumulate_locked(self, speaking: bool | None, now: float) -> tuple[float, float]:
        if self._segment_since is not None and self._segment_is_speaking is not None:
            elapsed = max(0.0, now - self._segment_since)
            if self._segment_is_speaking:
                self._snapshot.speech_sec = round(self._snapshot.speech_sec + elapsed, 2)
            else:
                self._snapshot.silence_sec = round(self._snapshot.silence_sec + elapsed, 2)

        if speaking is None:
            self._segment_since = None
            self._segment_is_speaking = None
        else:
            self._segment_since = now
            self._segment_is_speaking = speaking

        return self._snapshot.speech_sec, self._snapshot.silence_sec

    def get_snapshot(self) -> AudioSnapshot:
        with self._lock:
            now = time.monotonic()
            speech_sec = self._snapshot.speech_sec
            silence_sec = self._snapshot.silence_sec

            if self._segment_since is not None and self._segment_is_speaking is not None:
                live_delta = max(0.0, now - self._segment_since)
                if self._segment_is_speaking:
                    speech_sec = round(speech_sec + live_delta, 2)
                else:
                    silence_sec = round(silence_sec + live_delta, 2)

            return AudioSnapshot(
                mic_ok=self._snapshot.mic_ok,
                speaking=self._snapshot.speaking,
                rms_level=self._snapshot.rms_level,
                speech_sec=speech_sec,
                silence_sec=silence_sec,
                updated_at=self._snapshot.updated_at,
                error=self._snapshot.error,
            )

    @staticmethod
    def _compute_rms(samples) -> float:
        if samples is None:
            return 0.0
        if np is not None:
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                return 0.0
            rms = float(np.sqrt(np.mean(np.square(arr))))
        else:
            flat = list(samples)
            if not flat:
                return 0.0
            rms = math.sqrt(sum(float(x) * float(x) for x in flat) / len(flat))
        return round(rms, 5)

    def _run_loop(self) -> None:
        if sd is None:
            with self._lock:
                speech_sec, silence_sec = self._accumulate_locked(None, time.monotonic())
                self._snapshot = AudioSnapshot(
                    mic_ok=False,
                    speaking=False,
                    rms_level=0.0,
                    speech_sec=speech_sec,
                    silence_sec=silence_sec,
                    updated_at=time.monotonic(),
                    error="sounddevice not installed",
                )
            return

        blocksize = max(1, int(self.sample_rate * self.block_duration_sec))
        stream_kwargs: dict = {
            "samplerate": self.sample_rate,
            "blocksize": blocksize,
            "channels": 1,
            "dtype": "float32",
        }
        if self.device is not None:
            stream_kwargs["device"] = self.device

        try:
            stream = sd.InputStream(**stream_kwargs)
            stream.start()
        except Exception as exc:  # pragma: no cover
            with self._lock:
                speech_sec, silence_sec = self._accumulate_locked(None, time.monotonic())
                self._snapshot = AudioSnapshot(
                    mic_ok=False,
                    speaking=False,
                    rms_level=0.0,
                    speech_sec=speech_sec,
                    silence_sec=silence_sec,
                    updated_at=time.monotonic(),
                    error=str(exc) or "Unable to open audio input device",
                )
            return

        try:
            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                try:
                    data, overflowed = stream.read(blocksize)
                    now = time.monotonic()
                    rms = self._compute_rms(data)
                    speaking = rms >= self.speech_rms_threshold
                    err_msg = "Input buffer overflowed" if overflowed else ""

                    with self._lock:
                        speech_sec, silence_sec = self._accumulate_locked(speaking, now)
                        self._snapshot = AudioSnapshot(
                            mic_ok=True,
                            speaking=speaking,
                            rms_level=rms,
                            speech_sec=speech_sec,
                            silence_sec=silence_sec,
                            updated_at=now,
                            error=err_msg,
                        )
                except Exception as exc:  # pragma: no cover
                    now = time.monotonic()
                    with self._lock:
                        speech_sec, silence_sec = self._accumulate_locked(None, now)
                        self._snapshot = AudioSnapshot(
                            mic_ok=False,
                            speaking=False,
                            rms_level=0.0,
                            speech_sec=speech_sec,
                            silence_sec=silence_sec,
                            updated_at=now,
                            error=str(exc) or "Failed to read audio block",
                        )
                    self._stop_event.wait(min(0.5, self.block_duration_sec))
                    continue

                elapsed = time.monotonic() - loop_start
                sleep_for = max(0.01, self.block_duration_sec - elapsed)
                self._stop_event.wait(sleep_for)
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:  # pragma: no cover
                pass