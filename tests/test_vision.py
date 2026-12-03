"""Manual hardware webcam test for VisionTracker (run directly: python tests/test_vision.py)."""
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modalities.vision_tracker import VisionTracker


def run_manual_camera_check() -> None:
    model_path = PROJECT_ROOT / "assets" / "face_landmarker.task"
    tracker = VisionTracker(
        camera_index=0,
        poll_interval_sec=0.25,
        model_path=model_path if model_path.exists() else None,
        enable_blendshapes=True,
    )

    tracker.start()
    try:
        for _ in range(20):  # ~5 seconds
            snap = tracker.get_snapshot()
            away = f"{snap.gaze_away_sec:.2f}" if snap.gaze_away_sec is not None else "unknown"
            print(
                f"camera_ok={snap.camera_ok} | model={snap.model_loaded} | "
                f"face={snap.face_detected} | looking={snap.looking_at_screen} | "
                f"away_sec={away} | brow={snap.brow_down_score} | err={snap.error or 'none'}"
            )
            time.sleep(0.25)
    finally:
        tracker.stop()


if __name__ == "__main__":
    print("Starting manual VisionTracker webcam check... Press Ctrl+C to stop early.\n")
    try:
        run_manual_camera_check()
    except KeyboardInterrupt:
        print("\nStopped early by user.")
    print("\nVisionTracker check finished.")
