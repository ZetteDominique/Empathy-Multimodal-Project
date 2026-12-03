"""Privacy-safe RMS/ZCR microphone tracker with adaptive noise floor & vocal frustration burst cues.

Never records, saves, or buffers audio clips (RA 10173 compliant) — computes scalar RMS
amplitude and zero-crossing rate in RAM over short chunks.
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
    speaking: bool = False
    rms_level: float = 0.0
    noise_floor_rms: float = 0.005
    zcr: float = 0.0
    speech_sec: float = 0.0
    silence_sec: float = 0.0
    vocal_frustration_burst: bool = False
    vocal_burst_count: int = 0
    updated_at: float = 0.0
    error: str = ""

    @property
    def is_speaking(self) -> bool | None:
        return self.speaking if self.mic_ok else None

    @property
    def speech_time_sec(self) -> float | None:
        return self.speech_sec if self.mic_ok else None

    @property
    def silence_time_sec(self) -> float | None:
        return self.silence_sec if self.mic_ok else None

    @property
    def status_label(self) -> str:
        if not self.mic_ok:
            return "Mic Offline"
        if self.vocal_frustration_burst:
            return "Vocal Burst (Sigh/Stress)"
        return "Speaking" if self.speaking else "Quiet"

    def to_dict(self) -> dict:
        return asdict(self)


def compute_chunk_features(samples) -> tuple[float, float]:
    """Return (rms, zero_crossing_rate) for a 1D float32 audio chunk."""
    if np is None or len(samples) < 2:
        return 0.0, 0.0
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(np.square(arr))))
    signs = np.signbit(arr)
    zcr = float(np.mean(signs[:-1] != signs[1:]))
    return round(rms, 5), round(zcr, 4)


class AudioTracker:
    """Opt-in background RMS/VAD & adaptive-baseline vocal-burst sampler (zero audio recording)."""

    def __init__(
        self,
        device: int | str | None = None,
        sample_rate: int = 16000,
        block_duration_sec: float = 0.20,
        speech_rms_threshold: float = 0.02,
        burst_ratio: float = 3.2,
        burst_min_sec: float = 0.35,
        burst_max_sec: float = 3.0,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.block_duration_sec = block_duration_sec
        self.speech_rms_threshold = speech_rms_threshold
        self.burst_ratio = burst_ratio
        self.burst_min_sec = burst_min_sec
        self.burst_max_sec = burst_max_sec

        self._lock = threading.Lock()
        self._stream = None
        self._running = False
        self._snapshot = AudioSnapshot()

        self._speech_sec: float = 0.0
        self._silence_sec: float = 0.0
        self._last_chunk_ts: float | None = None

        self._noise_floor: float = 0.005
        self._burst_since: float | None = None
        self._burst_counted: bool = False
        self._vocal_burst_count: int = 0
        self._last_burst_ts: float = -1e9

    @property
    def running(self) -> bool:
        return self._running

    def _process_chunk(self, rms: float, zcr: float, now: float) -> AudioSnapshot:
        """Pure state update from one audio chunk (unit-testable without mic hardware)."""
        with self._lock:
            dt = max(0.0, min(1.0, now - (self._last_chunk_ts or now)))
            self._last_chunk_ts = now

            # Slowly adapt room noise floor during quiet chunks so steady aircon hum is ignored
            if rms < max(self.speech_rms_threshold, self._noise_floor * 2.0):
                self._noise_floor = round(0.95 * self._noise_floor + 0.05 * max(0.001, rms), 5)

            eff_speech_th = max(self.speech_rms_threshold, self._noise_floor * 2.2)
            speaking = rms >= eff_speech_th
            if speaking:
                self._speech_sec = round(self._speech_sec + dt, 2)
            else:
                self._silence_sec = round(self._silence_sec + dt, 2)

            # Vocal frustration heuristic: sharp outburst (RMS >> floor) OR broadband heavy sigh (high ZCR)
            burst_th = max(self.speech_rms_threshold * 1.4, self._noise_floor * self.burst_ratio)
            sigh_like = (rms >= max(self.speech_rms_threshold * 0.9, self._noise_floor * 2.4)) and (zcr >= 0.14)
            is_elevated = (rms >= burst_th) or sigh_like

            if is_elevated:
                if self._burst_since is None:
                    self._burst_since = now
                    self._burst_counted = False
                dur = now - self._burst_since
                if not self._burst_counted and self.burst_min_sec <= dur <= self.burst_max_sec:
                    self._burst_counted = True
                    self._vocal_burst_count += 1
                    self._last_burst_ts = now
            else:
                self._burst_since = None
                self._burst_counted = False

            recent_burst = (now - self._last_burst_ts) <= 2.5
            self._snapshot = AudioSnapshot(
                mic_ok=True,
                speaking=speaking,
                rms_level=round(rms, 4),
                noise_floor_rms=round(self._noise_floor, 4),
                zcr=round(zcr, 3),
                speech_sec=self._speech_sec,
                silence_sec=self._silence_sec,
                vocal_frustration_burst=recent_burst,
                vocal_burst_count=self._vocal_burst_count,
                updated_at=now,
                error="",
            )
            return self._snapshot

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
            rms, zcr = compute_chunk_features(indata) if frames > 0 else (0.0, 0.0)
            snap = self._process_chunk(rms, zcr, now)
            if status:
                with self._lock:
                    snap.error = str(status)

        try:
            self._stream = sd.InputStream(
                device=self.device,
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
                    speaking=False,
                    rms_level=0.0,
                    noise_floor_rms=round(self._noise_floor, 4),
                    speech_sec=self._speech_sec,
                    silence_sec=self._silence_sec,
                    vocal_burst_count=self._vocal_burst_count,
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
            self._burst_since = None
            self._burst_counted = False
            self._vocal_burst_count = 0
            self._last_burst_ts = -1e9
            if self._snapshot.mic_ok:
                self._snapshot.speech_sec = 0.0
                self._snapshot.silence_sec = 0.0
                self._snapshot.vocal_frustration_burst = False
                self._snapshot.vocal_burst_count = 0

    def get_snapshot(self) -> AudioSnapshot:
        with self._lock:
            s = self._snapshot
            if not s.mic_ok:
                return AudioSnapshot(mic_ok=False, updated_at=s.updated_at, error=s.error)
            return AudioSnapshot(
                mic_ok=s.mic_ok,
                speaking=s.speaking,
                rms_level=s.rms_level,
                noise_floor_rms=s.noise_floor_rms,
                zcr=s.zcr,
                speech_sec=s.speech_sec,
                silence_sec=s.silence_sec,
                vocal_frustration_burst=s.vocal_frustration_burst,
                vocal_burst_count=s.vocal_burst_count,
                updated_at=s.updated_at,
                error=s.error,
            )
