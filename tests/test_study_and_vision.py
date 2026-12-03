"""Tests for counterbalancing, study flow, vision safety, and the analysis pipeline."""
from dataclasses import dataclass
import json
from pathlib import Path

from analysis.analyze import analyze, generate_synthetic_dataset
from modalities.vision_tracker import VisionTracker, compute_head_pose_ratios, is_looking_at_screen
from study.questionnaires import PRETEST_ITEMS, classify_expertise, score_pretest
from study.session import AssignmentCounter, SessionState, compute_schedule, load_config


def test_counterbalancing_covers_all_18_pairs_per_group() -> None:
    cfg, _ = load_config()
    seen = set()
    for n in range(18):
        cond_order, set_order = compute_schedule(cfg, n)
        assert sorted(cond_order) == ["control", "implicit", "verbal"]
        assert sorted(set_order) == ["A", "B", "C"]
        seen.add((tuple(cond_order), tuple(set_order)))
    assert len(seen) == 18


def test_pretest_scoring_and_expertise_classification() -> None:
    perfect = {item["id"]: item["answer"] for item in PRETEST_ITEMS}
    assert score_pretest(perfect) == 6
    assert classify_expertise(6, "ccprog2_done") == "intermediate"
    assert classify_expertise(6, "ccprog1_current") == "novice"
    assert classify_expertise(2, "ccprog2_done") == "novice"


def test_session_isolation_and_message_non_repetition(tmp_path: Path) -> None:
    cfg, cfg_hash = load_config()
    counter = AssignmentCounter(tmp_path / "assignments.json")
    s1 = SessionState("sid1", "P001", cfg, cfg_hash, "abc123", expertise_group="novice", expertise_override=True)
    s2 = SessionState("sid2", "P002", cfg, cfg_hash, "abc123", expertise_group="intermediate", expertise_override=True)
    s1.log_path = tmp_path / "p1.jsonl"
    s2.log_path = tmp_path / "p2.jsonl"

    s1.condition_order, s1.task_set_order = counter.next_schedule(cfg, "P001", "novice")
    s2.condition_order, s2.task_set_order = counter.next_schedule(cfg, "P002", "intermediate")

    # Mutating s1 does not affect s2
    s1.block_idx = 0
    s1.start_current_task(force=True)
    s1.behavior.set_muted(True)
    assert s2.behavior.muted is False
    assert s2.block_idx == -1

    # Message selection never repeats the exact same variant twice in a row
    prev_id = None
    for _ in range(12):
        mid, text = s1.pick_message("verbal", "fail_streak", "Compile error.", 6)
        assert mid != prev_id
        assert "line 6" in text
        prev_id = mid

    # Telemetry log has required schema v2 fields
    s1.log("test_event", extra=42)
    rec = json.loads(s1.log_path.read_text(encoding="utf-8").splitlines()[-1])
    for key in ("ts_utc", "t_session_ms", "participant_id", "session_id", "expertise_group", "condition", "event"):
        assert key in rec
    assert rec["vision_available"] is False
    assert rec["face_detected"] is None  # never fabricated True


def test_vision_no_model_returns_unknown_and_pitch_gaze_works() -> None:
    vt = VisionTracker(model_path=None)
    snap = vt.get_snapshot()
    assert snap.camera_ok is False
    assert snap.model_loaded is False
    assert snap.face_detected is None
    assert snap.looking_at_screen is None
    assert snap.gaze_away_sec is None

    @dataclass
    class Pt:
        x: float
        y: float

    # Build synthetic 300-point landmark list (center looking at screen)
    pts = [Pt(0.5, 0.5) for _ in range(300)]
    pts[33] = Pt(0.40, 0.40)   # left eye
    pts[263] = Pt(0.60, 0.40)  # right eye
    pts[10] = Pt(0.50, 0.25)   # forehead
    pts[152] = Pt(0.50, 0.75)  # chin (face_h = 0.50)
    pts[1] = Pt(0.50, 0.51)    # nose centered: yaw=0.0, pitch=0.22
    yaw, pitch = compute_head_pose_ratios(pts)
    assert is_looking_at_screen(yaw, pitch) is True

    # Head pitched sharply downward (looking at keyboard) -> False
    pts[1] = Pt(0.50, 0.68)
    yaw_d, pitch_d = compute_head_pose_ratios(pts)
    assert is_looking_at_screen(yaw_d, pitch_d) is False

    # Head turned sideways (yaw) -> False
    pts[1] = Pt(0.60, 0.51)
    yaw_s, pitch_s = compute_head_pose_ratios(pts)
    assert is_looking_at_screen(yaw_s, pitch_s) is False


def test_analysis_pipeline_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    generate_synthetic_dataset(raw_dir, n_participants=18, seed=7)
    res = analyze(raw_dir, out_dir)

    assert (out_dir / "trials.csv").exists()
    assert (out_dir / "blocks.csv").exists()
    assert (out_dir / "interventions.csv").exists()
    assert (out_dir / "summary_report.txt").exists()
    assert len(res["plots"]) == 3
    for p in res["plots"]:
        assert p.exists() and p.stat().st_size > 1000
    assert len(res["blocks"]) == 18 * 3
    assert len(res["trials"]) == 18 * 6
    assert "Linear Mixed-Effects Models" in res["report"]
    assert "RQ3: Struggle Detector" in res["report"]
