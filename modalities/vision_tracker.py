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
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    gaze_away_sec: float = 0.0
    current_gaze_away_sec: float = 0.0
    longest_gaze_away_sec: float = 0.0
    gaze_away_streak_count: int = 0
    updated_at: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class VisionTracker:
    """Background webcam + MediaPipe face/head-pose/gaze-streak sampler for telemetry."""

    def __init__(
        self,
        camera_index: int = 0,
        poll_interval_sec: float = 0.25,
        model_path: Path | None = None,
        yaw_threshold: float = 0.35,
        pitch_up_threshold: float = -0.35,
        pitch_down_threshold: float = 0.45,
        min_away_streak_sec: float = 1.5,
    ) -> None:
        self.camera_index = camera_index
        self.poll_interval_sec = poll_interval_sec
        self.model_path = model_path
        self.yaw_threshold = yaw_threshold
        self.pitch_up_threshold = pitch_up_threshold
        self.pitch_down_threshold = pitch_down_threshold
        self.min_away_streak_sec = min_away_streak_sec

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot = VisionSnapshot()

        self._away_since: float | None = None
        self._current_streak_counted: bool = False
        self._longest_streak_sec: float = 0.0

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

    def _compute_away_metrics_locked(self, now: float) -> tuple[float, float, float, int]:
        total_away = self._snapshot.gaze_away_sec
        current_streak = 0.0
        streak_count = self._snapshot.gaze_away_streak_count
        longest_streak = self._longest_streak_sec

        if self._away_since is not None:
            active_delta = max(0.0, now - self._away_since)
            total_away = round(total_away + active_delta, 2)
            current_streak = round(active_delta, 2)
            if current_streak > longest_streak:
                longest_streak = current_streak
            if not self._current_streak_counted and current_streak >= self.min_away_streak_sec:
                streak_count += 1
                self._current_streak_counted = True

        longest_streak = round(longest_streak, 2)
        return total_away, current_streak, longest_streak, streak_count

    def get_snapshot(self) -> VisionSnapshot:
        with self._lock:
            now = time.monotonic()
            total_away, current_streak, longest_streak, streak_count = (
                self._compute_away_metrics_locked(now)
            )
            return VisionSnapshot(
                camera_ok=self._snapshot.camera_ok,
                face_detected=self._snapshot.face_detected,
                looking_at_screen=self._snapshot.looking_at_screen,
                head_yaw=self._snapshot.head_yaw,
                head_pitch=self._snapshot.head_pitch,
                gaze_away_sec=total_away,
                current_gaze_away_sec=current_streak,
                longest_gaze_away_sec=longest_streak,
                gaze_away_streak_count=streak_count,
                updated_at=self._snapshot.updated_at,
                error=self._snapshot.error,
            )

    def _update_away_state_locked(
        self,
        looking_at_screen: bool,
        now: float,
    ) -> tuple[float, float, float, int]:
        if looking_at_screen:
            if self._away_since is not None:
                active_delta = max(0.0, now - self._away_since)
                self._snapshot.gaze_away_sec = round(
                    self._snapshot.gaze_away_sec + active_delta, 2
                )
                if active_delta > self._longest_streak_sec:
                    self._longest_streak_sec = round(active_delta, 2)
                self._away_since = None
                self._current_streak_counted = False
        else:
            if self._away_since is None:
                self._away_since = now
                self._current_streak_counted = False

        total_away, current_streak, longest_streak, streak_count = (
            self._compute_away_metrics_locked(now)
        )
        self._snapshot.gaze_away_sec = total_away
        self._snapshot.gaze_away_streak_count = streak_count
        self._longest_streak_sec = longest_streak
        return total_away, current_streak, longest_streak, streak_count

    @staticmethod
    def _estimate_head_pose(landmarks) -> tuple[float, float]:
        """Return normalized (yaw, pitch) offsets from face landmarks.

        Yaw: horizontal offset of nose tip (1) from eye midpoint (33, 263),
             normalized by inter-eye horizontal span.
        Pitch: vertical offset of nose tip (1) from eye-chin midpoint (33/263 to 152),
               normalized by vertical eye-to-chin distance.
        """
        if len(landmarks) <= 263:
            return 0.0, 0.0

        left_eye = landmarks[33]
        right_eye = landmarks[263]
        nose = landmarks[1]

        eye_span = abs(right_eye.x - left_eye.x)
        if eye_span < 1e-4:
            yaw = 0.0
        else:
            eye_center_x = (left_eye.x + right_eye.x) * 0.5
            yaw = (nose.x - eye_center_x) / eye_span

        if len(landmarks) <= 152:
            return round(yaw, 3), 0.0

        chin = landmarks[152]
        eye_center_y = (left_eye.y + right_eye.y) * 0.5
        vertical_span = chin.y - eye_center_y
        if abs(vertical_span) < 1e-4:
            pitch = 0.0
        else:
            # Neutral nose sits roughly ~45-55% down from eye line toward chin
            neutral_nose_y = eye_center_y + 0.50 * vertical_span
            pitch = (nose.y - neutral_nose_y) / abs(vertical_span)

        return round(yaw, 3), round(pitch, 3)

    def _is_looking_at_screen(self, yaw: float, pitch: float) -> bool:
        if abs(yaw) >= self.yaw_threshold:
            return False
        if pitch <= self.pitch_up_threshold or pitch >= self.pitch_down_threshold:
            return False
        return True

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
                now = time.monotonic()
                total_away, current_streak, longest_streak, streak_count = (
                    self._update_away_state_locked(False, now)
                )
                self._snapshot = VisionSnapshot(
                    camera_ok=False,
                    face_detected=False,
                    looking_at_screen=False,
                    head_yaw=0.0,
                    head_pitch=0.0,
                    gaze_away_sec=total_away,
                    current_gaze_away_sec=current_streak,
                    longest_gaze_away_sec=longest_streak,
                    gaze_away_streak_count=streak_count,
                    updated_at=now,
                    error="opencv-python not installed",
                )
            return

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self._lock:
                now = time.monotonic()
                total_away, current_streak, longest_streak, streak_count = (
                    self._update_away_state_locked(False, now)
                )
                self._snapshot = VisionSnapshot(
                    camera_ok=False,
                    face_detected=False,
                    looking_at_screen=False,
                    head_yaw=0.0,
                    head_pitch=0.0,
                    gaze_away_sec=total_away,
                    current_gaze_away_sec=current_streak,
                    longest_gaze_away_sec=longest_streak,
                    gaze_away_streak_count=streak_count,
                    updated_at=now,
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
                        total_away, current_streak, longest_streak, streak_count = (
                            self._update_away_state_locked(False, now)
                        )
                        self._snapshot = VisionSnapshot(
                            camera_ok=False,
                            face_detected=False,
                            looking_at_screen=False,
                            head_yaw=0.0,
                            head_pitch=0.0,
                            gaze_away_sec=total_away,
                            current_gaze_away_sec=current_streak,
                            longest_gaze_away_sec=longest_streak,
                            gaze_away_streak_count=streak_count,
                            updated_at=now,
                            error="Failed to read frame",
                        )
                else:
                    face_detected = False
                    looking_at_screen = False
                    head_yaw = 0.0
                    head_pitch = 0.0

                    if landmarker is not None and mp is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        timestamp_ms = max(1, int((now - start_mono) * 1000))
                        detection = landmarker.detect_for_video(mp_image, timestamp_ms)
                        if detection.face_landmarks:
                            face_detected = True
                            head_yaw, head_pitch = self._estimate_head_pose(
                                detection.face_landmarks[0]
                            )
                            looking_at_screen = self._is_looking_at_screen(head_yaw, head_pitch)
                    else:
                        # Camera works even before a .task model file is placed on disk
                        face_detected = True
                        looking_at_screen = True

                    with self._lock:
                        total_away, current_streak, longest_streak, streak_count = (
                            self._update_away_state_locked(looking_at_screen, now)
                        )
                        self._snapshot = VisionSnapshot(
                            camera_ok=True,
                            face_detected=face_detected,
                            looking_at_screen=looking_at_screen,
                            head_yaw=head_yaw,
                            head_pitch=head_pitch,
                            gaze_away_sec=total_away,
                            current_gaze_away_sec=current_streak,
                            longest_gaze_away_sec=longest_streak,
                            gaze_away_streak_count=streak_count,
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