"""Opt-in background webcam + MediaPipe FaceLandmarker tracker.

Privacy guarantees (RA 10173):
  - Camera is never opened until explicitly started after participant opt-in.
  - No raw frames or video are ever written to disk or transmitted.
  - Only derived scalar indicators (gaze on/off screen, away duration, optional
    exploratory blendshape scores) are exposed via VisionSnapshot.
  - When the model or camera is unavailable, face/gaze fields report None (unknown)
    rather than fabricated True values.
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
    gaze_away_sec: float | None = None
    away_streak_sec: float | None = None
    brow_down_score: float | None = None
    mouth_press_score: float | None = None
    yaw_offset: float | None = None
    pitch_offset: float | None = None
    calibrated: bool = False
    updated_at: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def compute_head_pose_ratios(landmarks) -> tuple[float, float] | None:
    """Return signed (yaw_ratio, pitch_ratio) from MediaPipe 478 face landmarks.

    Landmarks: 33 left eye outer, 263 right eye outer, 1 nose tip, 10 forehead, 152 chin.
    """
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
    """Extract coarse brow-lowering and mouth-press scores for exploratory logging only."""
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
    """Opt-in background webcam + MediaPipe face/gaze sampler."""

    def __init__(
        self,
        camera_index: int = 0,
        poll_interval_sec: float = 0.25,
        model_path: Path | None = None,
        enable_blendshapes: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.poll_interval_sec = poll_interval_sec
        self.model_path = model_path
        self.enable_blendshapes = enable_blendshapes

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot = VisionSnapshot()

        self._cum_away_sec: float = 0.0
        self._away_since: float | None = None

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

    def reset(self, reset_calibration: bool = False) -> None:
        """Reset per-task / per-session away timers (optionally also baseline calibration)."""
        with self._lock:
            self._cum_away_sec = 0.0
            self._away_since = None
            if reset_calibration:
                self._yaw_center = 0.0
                self._pitch_center = 0.22
                self._calibrated = False
                self._calibrating = False
                self._calib_yaws.clear()
                self._calib_pitches.clear()
            if self._snapshot.model_loaded and self._snapshot.camera_ok:
                self._snapshot.gaze_away_sec = 0.0
                self._snapshot.away_streak_sec = 0.0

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
                    face_detected=None,
                    looking_at_screen=None,
                    gaze_away_sec=None,
                    away_streak_sec=None,
                    brow_down_score=None,
                    mouth_press_score=None,
                    yaw_offset=None,
                    pitch_offset=None,
                    calibrated=self._calibrated,
                    updated_at=snap.updated_at,
                    error=snap.error,
                )
            now = time.monotonic()
            streak = round(max(0.0, now - self._away_since), 2) if self._away_since is not None else 0.0
            total = round(self._cum_away_sec + streak, 2)
            return VisionSnapshot(
                camera_ok=snap.camera_ok,
                model_loaded=snap.model_loaded,
                face_detected=snap.face_detected,
                looking_at_screen=snap.looking_at_screen,
                gaze_away_sec=total,
                away_streak_sec=streak,
                brow_down_score=snap.brow_down_score,
                mouth_press_score=snap.mouth_press_score,
                yaw_offset=snap.yaw_offset,
                pitch_offset=snap.pitch_offset,
                calibrated=self._calibrated,
                updated_at=snap.updated_at,
                error=snap.error,
            )

    def _update_away_locked(self, looking: bool, now: float) -> tuple[float, float]:
        if looking:
            if self._away_since is not None:
                self._cum_away_sec = round(self._cum_away_sec + max(0.0, now - self._away_since), 2)
                self._away_since = None
            return self._cum_away_sec, 0.0
        if self._away_since is None:
            self._away_since = now
        streak = round(max(0.0, now - self._away_since), 2)
        return round(self._cum_away_sec + streak, 2), streak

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
                self._snapshot = VisionSnapshot(
                    camera_ok=False, model_loaded=False,
                    updated_at=time.monotonic(), error="opencv-python not installed",
                )
            return

        landmarker = None
        try:
            landmarker = self._create_landmarker()
        except Exception as exc:
            with self._lock:
                self._snapshot = VisionSnapshot(
                    camera_ok=False, model_loaded=False,
                    updated_at=time.monotonic(), error=f"Model load failed: {exc}",
                )
            return

        if landmarker is None:
            with self._lock:
                self._snapshot = VisionSnapshot(
                    camera_ok=False, model_loaded=False,
                    updated_at=time.monotonic(), error="face_landmarker model not configured",
                )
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
                            camera_ok=False, model_loaded=True,
                            updated_at=now, error="Failed to read frame",
                        )
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    ts_ms = max(last_ts_ms + 1, int((now - start_mono) * 1000))
                    last_ts_ms = ts_ms
                    detection = landmarker.detect_for_video(mp_image, ts_ms)

                    face_detected = False
                    looking = False
                    yaw = pitch = None
                    brow = mouth = None

                    if detection.face_landmarks:
                        face_detected = True
                        ratios = compute_head_pose_ratios(detection.face_landmarks[0])
                        if ratios is not None:
                            yaw, pitch = ratios
                            with self._lock:
                                if self._calibrating:
                                    self._calib_yaws.append(yaw)
                                    self._calib_pitches.append(pitch)
                                yc, pc = self._yaw_center, self._pitch_center
                            looking = is_looking_at_screen(yaw, pitch, yaw_center=yc, pitch_center=pc)
                        else:
                            looking = False
                        brow, mouth = extract_exploratory_blendshapes(detection)

                    with self._lock:
                        total_away, streak_away = self._update_away_locked(looking, now)
                        self._snapshot = VisionSnapshot(
                            camera_ok=True,
                            model_loaded=True,
                            face_detected=face_detected,
                            looking_at_screen=looking,
                            gaze_away_sec=total_away,
                            away_streak_sec=streak_away,
                            brow_down_score=brow,
                            mouth_press_score=mouth,
                            yaw_offset=yaw,
                            pitch_offset=pitch,
                            calibrated=self._calibrated,
                            updated_at=now,
                            error="",
                        )

                elapsed = time.monotonic() - loop_start
                self._stop_event.wait(max(0.02, self.poll_interval_sec - elapsed))
        finally:
            landmarker.close()
            cap.release()
