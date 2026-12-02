from dataclasses import dataclass, asdict
import threading
import time
from pathlib import Path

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
    face_detected: bool = False
    looking_at_screen: bool = False
    gaze_away_sec: float = 0.0
    updated_at: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class VisionTracker:
    """Background webcam + MediaPipe face/gaze sampler for telemetry."""

    def __init__(
        self,
        camera_index: int = 0,
        poll_interval_sec: float = 0.25,
        model_path: Path | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.poll_interval_sec = poll_interval_sec
        self.model_path = model_path
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot = VisionSnapshot()
        self._away_since: float | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="vision-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def get_snapshot(self) -> VisionSnapshot:
        with self._lock:
            now = time.monotonic()
            away_sec = self._snapshot.gaze_away_sec
            if self._away_since is not None:
                away_sec = round(away_sec + (now - self._away_since), 2)
            return VisionSnapshot(
                camera_ok=self._snapshot.camera_ok,
                face_detected=self._snapshot.face_detected,
                looking_at_screen=self._snapshot.looking_at_screen,
                gaze_away_sec=away_sec,
                updated_at=self._snapshot.updated_at,
                error=self._snapshot.error,
            )

    def _update_away_timer(self, looking_at_screen: bool, now: float) -> float:
        if looking_at_screen:
            if self._away_since is not None:
                self._snapshot.gaze_away_sec = round(
                    self._snapshot.gaze_away_sec + (now - self._away_since), 2
                )
                self._away_since = None
            return self._snapshot.gaze_away_sec
        if self._away_since is None:
            self._away_since = now
        return round(self._snapshot.gaze_away_sec + (now - self._away_since), 2)

    @staticmethod
    def _estimate_looking_at_screen(landmarks) -> bool:
        # Landmark 33: left eye outer corner, Landmark 263: right eye outer corner, Landmark 1: nose tip
        if len(landmarks) <= 263:
            return True
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        nose = landmarks[1]
        eye_span = abs(right_eye.x - left_eye.x)
        if eye_span < 1e-4:
            return False
        eye_center_x = (left_eye.x + right_eye.x) * 0.5
        horizontal_offset = abs(nose.x - eye_center_x) / eye_span
        return horizontal_offset < 0.35

    def _create_landmarker(self):
        if not (mp and mp_python and mp_vision and self.model_path and self.model_path.exists()):
            return None
        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)

    def _run_loop(self) -> None:
        if cv2 is None:
            with self._lock:
                self._snapshot = VisionSnapshot(
                    camera_ok=False,
                    updated_at=time.monotonic(),
                    error="opencv-python not installed",
                )
            return

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self._lock:
                self._snapshot = VisionSnapshot(
                    camera_ok=False,
                    updated_at=time.monotonic(),
                    error=f"Unable to open camera index {self.camera_index}",
                )
            return

        landmarker = self._create_landmarker()
        start_mono = time.monotonic()

        try:
            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                ok, frame = cap.read()
                now = time.monotonic()

                if not ok or frame is None:
                    with self._lock:
                        away_sec = self._update_away_timer(False, now)
                        self._snapshot = VisionSnapshot(
                            camera_ok=False,
                            face_detected=False,
                            looking_at_screen=False,
                            gaze_away_sec=away_sec,
                            updated_at=now,
                            error="Failed to read frame",
                        )
                else:
                    face_detected = False
                    looking_at_screen = False

                    if landmarker is not None and mp is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        timestamp_ms = max(1, int((now - start_mono) * 1000))
                        detection = landmarker.detect_for_video(mp_image, timestamp_ms)
                        if detection.face_landmarks:
                            face_detected = True
                            looking_at_screen = self._estimate_looking_at_screen(
                                detection.face_landmarks[0]
                            )
                    else:
                        # Camera works even before a .task model file is placed on disk
                        face_detected = True
                        looking_at_screen = True

                    with self._lock:
                        away_sec = self._update_away_timer(looking_at_screen, now)
                        self._snapshot = VisionSnapshot(
                            camera_ok=True,
                            face_detected=face_detected,
                            looking_at_screen=looking_at_screen,
                            gaze_away_sec=away_sec,
                            updated_at=now,
                            error="" if landmarker is not None else "face_landmarker model not configured",
                        )

                elapsed = time.monotonic() - loop_start
                sleep_for = max(0.02, self.poll_interval_sec - elapsed)
                self._stop_event.wait(sleep_for)
        finally:
            if landmarker is not None:
                landmarker.close()
            cap.release()