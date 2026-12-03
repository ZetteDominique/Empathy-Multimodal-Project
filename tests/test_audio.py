from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modalities.audio_tracker import AudioTracker


def test_audio_tracker_lifecycle() -> None:
    tracker = AudioTracker(block_duration_sec=0.25, speech_rms_threshold=0.02)
    tracker.start()
    try:
        for _ in range(20):  # ~5 seconds
            snap = tracker.get_snapshot()
            print(
                f"mic_ok={snap.mic_ok} | "
                f"speaking={snap.speaking} | "
                f"rms={snap.rms_level:.4f} | "
                f"speech_sec={snap.speech_sec:.2f} | "
                f"silence_sec={snap.silence_sec:.2f} | "
                f"err={snap.error or 'none'}"
            )
            assert isinstance(snap.rms_level, float)
            assert isinstance(snap.speech_sec, float)
            assert isinstance(snap.silence_sec, float)
            time.sleep(0.25)
    finally:
        tracker.stop()


if __name__ == "__main__":
    print("Starting AudioTracker test... Press Ctrl+C to stop early.\n")
    try:
        test_audio_tracker_lifecycle()
    except KeyboardInterrupt:
        print("\nStopped early by user.")
    print("\nAudioTracker test finished.")