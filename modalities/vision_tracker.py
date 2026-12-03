"""Opt-in background webcam + MediaPipe FaceLandmarker tracker.

Unifies head pose (yaw/pitch), gaze-away streak tracking (min_away_streak_sec),
per-user gaze calibration, and AU4 brow-lowering facial frustration detection.

Privacy guarantees (RA 10173):
  - Camera is never opened until explicitly started.
  - No raw frames or video are ever written to disk or transmitted.
  - Only derived scalar indicators are exposed via VisionSnapshot.
  - When camera/model is unavailable, face/gaze fields report None (never fabricated True).
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import statistics
import threading
import time

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import mediapipe as mp  # type: ignore
    from mediapipe.tasks import python as mp_python  # type: ignore
    from mediapipe.tasks.python import vision as mp_vision  # type: ignore
except ImportError:  # pragma: no cover
    mp = None
    mp_python = None
    mp_vision = None


@dataclass
class VisionSnapshot:
    camera_ok: bool = False
    model_loaded: bool = False
    face_detected: bool | None = None
    looking_at_screen: bool | None = None
    head_yaw: float | None = None
    head_pitch: float | None = None
    gaze_away_sec: float | None = None
    current_gaze_away_sec: float | None = None
    longest_gaze_away_sec: float | None = None
    gaze_away_streak_count: int | None = None
    brow_down_score: float | None = None
    mouth_press_score: float | None = None
    facial_frustration_sec: float = 0.0
    facial_frustrated: bool = False
    calibrated: bool = False
    updated_at: float = 0.0
    error: str = ""

    # Convenience aliases for backward compatibility
    @property
    def away_streak_sec(self) -> float | None:
        return self.current_gaze_away_sec

    @property
    def longest_streak_sec(self) -> float | None:
        return self.longest_gaze_away_sec

    @property
    def streak_count(self) -> int | None:
        return self.gaze_away_streak_count

    @property
    def yaw_offset(self) -> float | None:
        return self.head_yaw

    @property
    def pitch_offset(self) -> float | None:
        return self.head_pitch

    def to_dict(self) -> dict:
        return asdict(self)


def compute_head_pose_ratios(landmarks) -> tuple[float, float] | None:
    """Return signed (head_yaw, head_pitch) from MediaPipe 478 face landmarks."""
    if len(landmarks) <= 263:
        return None
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose = landmarks[1]
    forehead = landmarks[10]
    chin = landmarks[152]

    eye_span = abs(right_eye.x - left_eye.x)
    face_h = abs(chin.y - forehead.y)
    if eye_span < 1e-4 or face_h < 1e-4:
        return None

    eye_mid_x = (left_eye.x + right_eye.x) * 0.5
    eye_mid_y = (left_eye.y + right_eye.y) * 0.5
    yaw = (nose.x - eye_mid_x) / eye_span
    pitch = (nose.y - eye_mid_y) / face_h
    return round(yaw, 4), round(pitch, 4)


def is_looking_at_screen(
    yaw: float,
    pitch: float,
    yaw_center: float = 0.0,
    pitch_center: float = 0.22,
    yaw_tol: float = 0.30,
    pitch_tol: float = 0.18,
) -> bool:
    return abs(yaw - yaw_center) < yaw_tol and abs(pitch - pitch_center) < pitch_tol


def extract_exploratory_blendshapes(detection) -> tuple[float | None, float | None]:
    """Extract AU4 brow-lowering and mouth-press scores from MediaPipe face blendshapes."""
    bs_list = getattr(detection, "face_blendshapes", None)
    if not bs_list:
        return None, None
    scores = {cat.category_name: cat.score for cat in bs_list[0]}
    brow_vals = [scores[k] for k in ("browDownLeft", "browDownRight") if k in scores]
    mouth_vals = [scores[k] for k in ("mouthPressLeft", "mouthPressRight") if k in scores]
    brow = round(sum(brow_vals) / len(brow_vals), 3) if brow_vals else None
    mouth = round(sum(mouth_vals) / len(mouth_vals), 3) if mouth_vals else None
    return brow, mouth


class VisionTracker:
    """Opt-in background webcam + MediaPipe face/head-pose/gaze-streak/AU4 sampler."""

    def __init__(
        self,
        camera_index: int = 0,
        poll_interval_sec: float = 0.25,
        model_path: Path | None = None,
        enable_blendshapes: bool = True,
        min_away_streak_sec: float = 1.5,
        brow_frustration_threshold: float = 0.42,
        brow_frustration_sec: float = 2.5,
    ) -> None:
        self.camera_index = camera_index
        self.poll_interval_sec = poll_interval_sec
        self.model_path = model_path
        self.enable_blendshapes = enable_blendshapes
        self.min_away_streak_sec = min_away_streak_sec
        self.brow_frustration_threshold = brow_frustration_threshold
        self.brow_frustration_sec = brow_frustration_sec

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot = VisionSnapshot()

        self._cum_away_sec: float = 0.0
        self._away_since: float | None = None
        self._current_streak_counted: bool = False
        self._longest_streak_sec: float = 0.0
        self._streak_count: int = 0

        self._frust_since: float | None = None

        self._yaw_center: float = 0.0
        self._pitch_center: float = 0.22
        self._calibrated: bool = False
        self._calibrating: bool = False
        self._calib_yaws: list[float] = []
        self._calib_pitches: list[float] = []

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="vision-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        with self._lock:
            self._snapshot = VisionSnapshot()

    def reset(self, reset_calibration: bool = False) -> None:
        with self._lock:
            self._cum_away_sec = 0.0
            self._away_since = None
            self._current_streak_counted = False
            self._longest_streak_sec = 0.0
            self._streak_count = 0
            self._frust_since = None
            if reset_calibration:
                self._yaw_center = 0.0
                self._pitch_center = 0.22
                self._calibrated = False
                self._calibrating = False
                self._calib_yaws.clear()
                self._calib_pitches.clear()
            if self._snapshot.model_loaded and self._snapshot.camera_ok:
                self._snapshot.gaze_away_sec = 0.0
                self._snapshot.current_gaze_away_sec = 0.0
                self._snapshot.longest_gaze_away_sec = 0.0
                self._snapshot.gaze_away_streak_count = 0
                self._snapshot.facial_frustration_sec = 0.0
                self._snapshot.facial_frustrated = False

    def begin_calibration(self) -> None:
        with self._lock:
            self._calibrating = True
            self._calib_yaws.clear()
            self._calib_pitches.clear()

    def finish_calibration(self) -> bool:
        with self._lock:
            self._calibrating = False
            if len(self._calib_yaws) >= 3:
                self._yaw_center = round(statistics.median(self._calib_yaws), 4)
                self._pitch_center = round(statistics.median(self._calib_pitches), 4)
                self._calibrated = True
                return True
            return False

    def get_snapshot(self) -> VisionSnapshot:
        with self._lock:
            snap = self._snapshot
            if not (snap.camera_ok and snap.model_loaded):
                return VisionSnapshot(
                    camera_ok=snap.camera_ok,
                    model_loaded=snap.model_loaded,
                    calibrated=self._calibrated,
                    updated_at=snap.updated_at,
                    error=snap.error,
                )
            now = time.monotonic()
            streak = round(max(0.0, now - self._away_since), 2) if self._away_since is not None else 0.0
            total = round(self._cum_away_sec + streak, 2)
            longest = round(max(self._longest_streak_sec, streak), 2)
            count = self._streak_count
            if self._away_since is not None and not self._current_streak_counted and streak >= self.min_away_streak_sec:
                count += 1
            frust_sec = round(max(0.0, now - self._frust_since), 2) if self._frust_since is not None else 0.0
            return VisionSnapshot(
                camera_ok=snap.camera_ok,
                model_loaded=snap.model_loaded,
                face_detected=snap.face_detected,
                looking_at_screen=snap.looking_at_screen,
                head_yaw=snap.head_yaw,
                head_pitch=snap.head_pitch,
                gaze_away_sec=total,
                current_gaze_away_sec=streak,
                longest_gaze_away_sec=longest,
                gaze_away_streak_count=count,
                brow_down_score=snap.brow_down_score,
                mouth_press_score=snap.mouth_press_score,
                facial_frustration_sec=frust_sec,
                facial_frustrated=frust_sec >= self.brow_frustration_sec,
                calibrated=self._calibrated,
                updated_at=snap.updated_at,
                error=snap.error,
            )

    def _update_away_locked(self, looking: bool, now: float) -> tuple[float, float, float, int]:
        if looking:
            if self._away_since is not None:
                dur = max(0.0, now - self._away_since)
                self._cum_away_sec = round(self._cum_away_sec + dur, 2)
                self._longest_streak_sec = round(max(self._longest_streak_sec, dur), 2)
                self._away_since = None
                self._current_streak_counted = False
            return self._cum_away_sec, 0.0, self._longest_streak_sec, self._streak_count
        if self._away_since is None:
            self._away_since = now
            self._current_streak_counted = False
        streak = round(max(0.0, now - self._away_since), 2)
        if not self._current_streak_counted and streak >= self.min_away_streak_sec:
            self._streak_count += 1
            self._current_streak_counted = True
        longest = round(max(self._longest_streak_sec, streak), 2)
        return round(self._cum_away_sec + streak, 2), streak, longest, self._streak_count

    def _update_frustration_locked(
        self, looking: bool, brow: float | None, mouth: float | None, now: float
    ) -> tuple[float, bool]:
        # AU4 brow lowering (+ optional mouth press) while looking at screen
        cue = False
        if looking and brow is not None:
            cue = (brow >= self.brow_frustration_threshold) or (
                brow >= (self.brow_frustration_threshold * 0.8) and (mouth or 0.0) >= 0.40
            )
        if cue:
            if self._frust_since is None:
                self._frust_since = now
            dur = round(max(0.0, now - self._frust_since), 2)
            return dur, dur >= self.brow_frustration_sec
        self._frust_since = None
        return 0.0, False

    def _create_landmarker(self):
        if not (mp and mp_python and mp_vision and self.model_path and self.model_path.exists()):
            return None
        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=self.enable_blendshapes,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)

    def _run_loop(self) -> None:
        if cv2 is None:
            with self._lock:
                self._snapshot = VisionSnapshot(updated_at=time.monotonic(), error="opencv-python not installed")
            return
        try:
            landmarker = self._create_landmarker()
        except Exception as exc:
            with self._lock:
                self._snapshot = VisionSnapshot(updated_at=time.monotonic(), error=f"Model load failed: {exc}")
            return
        if landmarker is None:
            with self._lock:
                self._snapshot = VisionSnapshot(updated_at=time.monotonic(), error="face_landmarker model not configured")
            return

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            landmarker.close()
            with self._lock:
                self._snapshot = VisionSnapshot(
                    camera_ok=False, model_loaded=True,
                    updated_at=time.monotonic(), error=f"Unable to open camera index {self.camera_index}",
                )
            return

        start_mono = time.monotonic()
        last_ts_ms = 0
        try:
            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                ok, frame = cap.read()
                now = time.monotonic()
                if not ok or frame is None:
                    with self._lock:
                        self._snapshot = VisionSnapshot(
                            camera_ok=False, model_loaded=True, updated_at=now, error="Failed to read frame",
                        )
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    ts_ms = max(last_ts_ms + 1, int((now - start_mono) * 1000))
                    last_ts_ms = ts_ms
                    detection = landmarker.detect_for_video(mp_image, ts_ms)

                    face_detected = False
                    looking = False
                    yaw = pitch = brow = mouth = None

                    if detection.face_landmarks:
                        face_detected = True
                        ratios = compute_head_pose_ratios(detection.face_landmarks[0])
                        if ratios is not None:
                            raw_yaw, raw_pitch = ratios
                            with self._lock:
                                if self._calibrating:
                                    self._calib_yaws.append(raw_yaw)
                                    self._calib_pitches.append(raw_pitch)
                                yc, pc = self._yaw_center, self._pitch_center
                            looking = is_looking_at_screen(raw_yaw, raw_pitch, yaw_center=yc, pitch_center=pc)
                            yaw = round(raw_yaw - yc, 4)
                            pitch = round(raw_pitch - pc, 4)
                        brow, mouth = extract_exploratory_blendshapes(detection)

                    with self._lock:
                        total, streak, longest, count = self._update_away_locked(looking, now)
                        frust_sec, frust_now = self._update_frustration_locked(looking, brow, mouth, now)
                        self._snapshot = VisionSnapshot(
                            camera_ok=True,
                            model_loaded=True,
                            face_detected=face_detected,
                            looking_at_screen=looking,
                            head_yaw=yaw,
                            head_pitch=pitch,
                            gaze_away_sec=total,
                            current_gaze_away_sec=streak,
                            longest_gaze_away_sec=longest,
                            gaze_away_streak_count=count,
                            brow_down_score=brow,
                            mouth_press_score=mouth,
                            facial_frustration_sec=frust_sec,
                            facial_frustrated=frust_now,
                            calibrated=self._calibrated,
                            updated_at=now,
                            error="",
                        )

                elapsed = time.monotonic() - loop_start
                self._stop_event.wait(max(0.02, self.poll_interval_sec - elapsed))
        finally:
            landmarker.close()
            cap.release()
