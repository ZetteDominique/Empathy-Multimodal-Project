"""Privacy-safe RMS/ZCR microphone tracker with adaptive noise floor & sigh/exclamation detection.

Never records, saves, or buffers audio clips (RA 10173 compliant) — computes scalar RMS,
peak amplitude, and zero-crossing rate in RAM over short 120ms chunks.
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
    peak_level: float = 0.0
    noise_floor_rms: float = 0.002
    zcr: float = 0.0
    speech_sec: float = 0.0
    silence_sec: float = 0.0
    vocal_frustration_burst: bool = False
    last_burst_kind: str = ""          # 'sigh', 'exclamation', or ''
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
            tag = self.last_burst_kind.title() if self.last_burst_kind else "Stress"
            return f"Vocal Burst ({tag})"
        return "Speaking" if self.speaking else "Quiet"

    def to_dict(self) -> dict:
        return asdict(self)


def compute_chunk_features(samples) -> tuple[float, float, float]:
    """Return (rms, peak, zero_crossing_rate) for a 1D float32 audio chunk."""
    if np is None or len(samples) < 2:
        return 0.0, 0.0, 0.0
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(np.square(arr))))
    peak = float(np.max(np.abs(arr)))
    signs = np.signbit(arr)
    zcr = float(np.mean(signs[:-1] != signs[1:]))
    return round(rms, 5), round(peak, 5), round(zcr, 4)


class AudioTracker:
    """Opt-in background RMS/ZCR & adaptive-baseline sigh/exclamation sampler (zero recording)."""

    def __init__(
        self,
        device: int | str | None = None,
        sample_rate: int = 16000,
        block_duration_sec: float = 0.12,
        speech_rms_threshold: float = 0.006,
        burst_ratio: float = 8.0,
        exclamation_rms_min: float = 0.032,
        sigh_rms_min: float = 0.0045,
        sigh_rms_max: float = 0.025,
        sigh_zcr_min: float = 0.14,
        exclamation_min_sec: float = 0.18,
        sigh_min_sec: float = 0.35,
        burst_max_sec: float = 2.5,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.block_duration_sec = block_duration_sec
        self.speech_rms_threshold = speech_rms_threshold
        self.burst_ratio = burst_ratio
        self.exclamation_rms_min = exclamation_rms_min
        self.sigh_rms_min = sigh_rms_min
        self.sigh_rms_max = sigh_rms_max
        self.sigh_zcr_min = sigh_zcr_min
        self.exclamation_min_sec = exclamation_min_sec
        self.sigh_min_sec = sigh_min_sec
        self.burst_max_sec = burst_max_sec

        self._lock = threading.Lock()
        self._stream = None
        self._running = False
        self._snapshot = AudioSnapshot()

        self._speech_sec: float = 0.0
        self._silence_sec: float = 0.0
        self._last_chunk_ts: float | None = None

        self._noise_floor: float = 0.0015
        self._speech_baseline: float = 0.015
        self._floor_initialized: bool = False

        self._exclaim_since: float | None = None
        self._exclaim_miss: int = 0
        self._exclaim_counted: bool = False

        self._sigh_since: float | None = None
        self._sigh_miss: int = 0
        self._sigh_counted: bool = False

        self._vocal_burst_count: int = 0
        self._last_burst_ts: float = -1e9
        self._last_burst_kind: str = ""

    @property
    def running(self) -> bool:
        return self._running

    def _process_chunk(
        self, rms: float, zcr: float, now: float, peak: float | None = None
    ) -> AudioSnapshot:
        """Pure state update from one audio chunk (unit-testable without mic hardware)."""
        if peak is None:
            peak = rms * 2.2
        crest = (peak / rms) if rms > 1e-6 else 0.0

        with self._lock:
            dt = max(0.0, min(1.0, now - (self._last_chunk_ts or now)))
            self._last_chunk_ts = now

            # Fast initial noise-floor lock, then smooth adaptation during quiet room chunks
            if not self._floor_initialized:
                self._noise_floor = round(max(0.0008, min(0.02, rms if rms > 0 else 0.002)), 5)
                self._floor_initialized = True
            elif rms < max(self.sigh_rms_min, self._noise_floor * 2.0):
                self._noise_floor = round(
                    max(0.0008, min(0.05, 0.92 * self._noise_floor + 0.08 * max(0.0005, rms))),
                    5,
                )

            eff_speech_th = max(self.speech_rms_threshold, self._noise_floor * 2.5)
            speaking = rms >= eff_speech_th
            if speaking:
                self._speech_sec = round(self._speech_sec + dt, 2)
                # Track normal conversational speaking level (ignoring shout spikes)
                if rms < self.exclamation_rms_min:
                    self._speech_baseline = round(0.90 * self._speech_baseline + 0.10 * rms, 5)
            else:
                self._silence_sec = round(self._silence_sec + dt, 2)

            # Reject razor-sharp impulsive pops/coughs/desk taps on a single chunk (very high crest factor)
            is_sharp_impulse = crest >= 6.8

            # Cue 1: Loud frustrated exclamation ("WHAATT!", raised voice) — clearly louder than normal speech
            exclaim_th = max(
                self.exclamation_rms_min,
                self._speech_baseline * 1.8,
                self._noise_floor * self.burst_ratio,
            )
            is_exclaim = (rms >= exclaim_th) and not is_sharp_impulse

            if is_exclaim:
                self._exclaim_miss = 0
                if self._exclaim_since is None:
                    self._exclaim_since = now
                    self._exclaim_counted = False
                dur = now - self._exclaim_since
                if not self._exclaim_counted and self.exclamation_min_sec <= dur <= self.burst_max_sec:
                    self._exclaim_counted = True
                    self._vocal_burst_count += 1
                    self._last_burst_ts = now
                    self._last_burst_kind = "exclamation"
            else:
                self._exclaim_miss += 1
                if self._exclaim_miss > 1:
                    self._exclaim_since = None
                    self._exclaim_counted = False

            # Cue 2: Sustained breathy sigh — moderate RMS + high unvoiced ZCR (>= 0.14) for >= 0.35s
            sigh_th = max(self.sigh_rms_min, self._noise_floor * 2.5)
            is_sigh = (
                (sigh_th <= rms <= self.sigh_rms_max)
                and (zcr >= self.sigh_zcr_min)
                and not is_sharp_impulse
            )

            if is_sigh:
                self._sigh_miss = 0
                if self._sigh_since is None:
                    self._sigh_since = now
                    self._sigh_counted = False
                dur = now - self._sigh_since
                if (
                    not self._sigh_counted
                    and not self._exclaim_counted
                    and self.sigh_min_sec <= dur <= self.burst_max_sec
                    and (now - self._last_burst_ts) >= 1.5
                ):
                    self._sigh_counted = True
                    self._vocal_burst_count += 1
                    self._last_burst_ts = now
                    self._last_burst_kind = "sigh"
            else:
                self._sigh_miss += 1
                if self._sigh_miss > 1:
                    self._sigh_since = None
                    self._sigh_counted = False

            recent_burst = (now - self._last_burst_ts) <= 2.5
            self._snapshot = AudioSnapshot(
                mic_ok=True,
                speaking=speaking,
                rms_level=round(rms, 4),
                peak_level=round(peak, 4),
                noise_floor_rms=round(self._noise_floor, 4),
                zcr=round(zcr, 3),
                speech_sec=self._speech_sec,
                silence_sec=self._silence_sec,
                vocal_frustration_burst=recent_burst,
                last_burst_kind=self._last_burst_kind if recent_burst else "",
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
        self._floor_initialized = False

        def callback(indata, frames, _time_info, status) -> None:
            now = time.monotonic()
            rms, peak, zcr = compute_chunk_features(indata) if frames > 0 else (0.0, 0.0, 0.0)
            snap = self._process_chunk(rms, zcr, now, peak=peak)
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
                    peak_level=0.0,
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
            self._floor_initialized = False
            self._speech_baseline = 0.015
            self._exclaim_since = None
            self._exclaim_miss = 0
            self._exclaim_counted = False
            self._sigh_since = None
            self._sigh_miss = 0
            self._sigh_counted = False
            self._vocal_burst_count = 0
            self._last_burst_ts = -1e9
            self._last_burst_kind = ""
            if self._snapshot.mic_ok:
                self._snapshot.speech_sec = 0.0
                self._snapshot.silence_sec = 0.0
                self._snapshot.vocal_frustration_burst = False
                self._snapshot.last_burst_kind = ""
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
                peak_level=s.peak_level,
                noise_floor_rms=s.noise_floor_rms,
                zcr=s.zcr,
                speech_sec=s.speech_sec,
                silence_sec=s.silence_sec,
                vocal_frustration_burst=s.vocal_frustration_burst,
                last_burst_kind=s.last_burst_kind,
                vocal_burst_count=s.vocal_burst_count,
                updated_at=s.updated_at,
                error=s.error,
            )
