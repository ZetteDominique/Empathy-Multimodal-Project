from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modalities.vision_tracker import VisionTracker


def test_vision_tracker_lifecycle() -> None:
    model_path = PROJECT_ROOT / "assets" / "face_landmarker.task"
    tracker = VisionTracker(
        camera_index=0,
        poll_interval_sec=0.25,
        model_path=model_path if model_path.exists() else None,
    )

    tracker.start()
    try:
        for _ in range(20):  # ~5 seconds
            snap = tracker.get_snapshot()
            print(
                f"camera_ok={snap.camera_ok} | "
                f"face={snap.face_detected} | "
                f"looking={snap.looking_at_screen} | "
                f"away_sec={snap.gaze_away_sec:.2f} | "
                f"err={snap.error or 'none'}"
            )
            assert isinstance(snap.gaze_away_sec, float)
            time.sleep(0.25)
    finally:
        tracker.stop()


if __name__ == "__main__":
    print("Starting VisionTracker test... Press Ctrl+C to stop early.\n")
    try:
        test_vision_tracker_lifecycle()
    except KeyboardInterrupt:
        print("\nStopped early by user.")
    print("\nVisionTracker test finished.")