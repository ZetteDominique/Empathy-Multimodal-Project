"""Tests for counterbalancing, streamlined Google Forms study flow, vision/audio safety, and analysis."""
from dataclasses import dataclass
import json
from pathlib import Path

from analysis.analyze import analyze, generate_synthetic_dataset, merge_google_forms_csv
from modalities.audio_tracker import AudioTracker
from modalities.tts_engine import FEMALE_VOICES, cache_path_for
from modalities.vision_tracker import VisionTracker, compute_head_pose_ratios, is_looking_at_screen
from study.session import (
    AssignmentCounter,
    SessionManager,
    SessionState,
    compute_schedule,
    format_google_form_url,
    load_config,
)


def test_counterbalancing_covers_all_18_pairs_per_group() -> None:
    cfg, _ = load_config()
    seen = set()
    for n in range(18):
        cond_order, set_order = compute_schedule(cfg, n)
        assert sorted(cond_order) == ["control", "implicit", "verbal"]
        assert sorted(set_order) == ["A", "B", "C"]
        seen.add((tuple(cond_order), tuple(set_order)))
    assert len(seen) == 18


def test_google_form_url_formatting() -> None:
    cfg = {"google_forms": {"post_block_url": "https://docs.google.com/forms/d/e/x/viewform?entry.1={participant_id}&entry.2={block}"}}
    url = format_google_form_url(cfg, "post_block_url", "P001", block=2)
    assert "entry.1=P001" in url and "entry.2=2" in url


def test_session_isolation_flow_and_non_repeating_messages(tmp_path: Path) -> None:
    cfg, cfg_hash = load_config()
    counter = AssignmentCounter(tmp_path / "assignments.json")
    s1 = SessionState("sid1", "P001", cfg, cfg_hash, "abc123", expertise_group="novice")
    s2 = SessionState("sid2", "P002", cfg, cfg_hash, "abc123", expertise_group="intermediate")
    s1.log_path = tmp_path / "p1.jsonl"
    s2.log_path = tmp_path / "p2.jsonl"

    s1.condition_order, s1.task_set_order = counter.next_schedule(cfg, "P001", "novice")
    s2.condition_order, s2.task_set_order = counter.next_schedule(cfg, "P002", "intermediate")

    # Practice -> Block 1 Task 1 -> Task 2 -> block_break -> Block 2 ... -> debrief
    s1.start_current_task(force=True)
    assert s1.stage == "practice" and s1.active_condition == "none"
    s1.finish_current_task("solved")
    assert s1.stage == "task" and s1.block_idx == 0 and s1.task_in_block == 0
    s1.finish_current_task("solved")
    assert s1.stage == "task" and s1.block_idx == 0 and s1.task_in_block == 1
    s1.finish_current_task("solved")
    assert s1.stage == "block_break"
    s1.continue_after_block_break()
    assert s1.stage == "task" and s1.block_idx == 1

    # Session isolation: mutating s1 does not affect s2
    s1.behavior.set_muted(True)
    assert s2.behavior.muted is False
    assert s2.stage == "practice"

    # Non-repeating message selection
    prev_id = None
    for _ in range(12):
        mid, text = s1.pick_message("verbal", "fail_streak", "Compile error.", 6)
        assert mid != prev_id
        assert "line 6" in text
        prev_id = mid

    # Telemetry v2 includes both vision and audio fields cleanly as None when off
    s1.log("test_event", extra=42)
    rec = json.loads(s1.log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["vision_available"] is False and rec["face_detected"] is None
    assert rec["audio_available"] is False and rec["audio_rms_level"] is None


def test_vision_and_audio_trackers_unknown_when_stopped() -> None:
    vt = VisionTracker(model_path=None)
    snap = vt.get_snapshot()
    assert snap.camera_ok is False and snap.face_detected is None and snap.looking_at_screen is None
    assert snap.longest_streak_sec is None and snap.streak_count is None

    at = AudioTracker()
    asnap = at.get_snapshot()
    assert asnap.mic_ok is False and asnap.is_speaking is None and asnap.rms_level == 0.0
    assert asnap.status_label == "Mic Offline"

    # Adaptive noise floor + normal speech rejection + sigh & loud "WHAATT" detection
    at._process_chunk(0.0014, 0.04, now=1.0)
    at._process_chunk(0.0014, 0.04, now=1.12)

    # 0. Normal speaking voice (~0.015–0.022 RMS, ZCR ~0.07) -> Speaking, NOT a burst!
    for t in (1.5, 1.62, 1.74, 1.86):
        snap_norm = at._process_chunk(0.018, 0.07, now=t)
    assert snap_norm.speaking is True and snap_norm.vocal_burst_count == 0

    # Quiet gap
    at._process_chunk(0.0014, 0.04, now=2.1)
    at._process_chunk(0.0014, 0.04, now=2.22)

    # 1. Sustained breathy sigh (~0.008 RMS, high unvoiced ZCR ~0.16, lasting >= 0.35s)
    for t in (3.0, 3.12, 3.24, 3.38):
        snap_sigh = at._process_chunk(0.008, 0.16, now=t)
    assert snap_sigh.vocal_burst_count == 1 and snap_sigh.last_burst_kind == "sigh"

    # Quiet gap
    at._process_chunk(0.0014, 0.04, now=4.0)
    at._process_chunk(0.0014, 0.04, now=4.12)

    # 2. Loud raised "WHAATT!" (~0.045 RMS, vowel ZCR ~0.06, lasting >= 0.18s)
    at._process_chunk(0.042, 0.06, now=5.0)
    snap_exclaim = at._process_chunk(0.046, 0.06, now=5.20)
    assert snap_exclaim.vocal_burst_count == 2 and snap_exclaim.last_burst_kind == "exclamation"

    # 3. Single razor-sharp desk tap / cough impulse (crest factor > 7) is rejected
    at._process_chunk(0.0014, 0.04, now=6.0)
    at._process_chunk(0.0014, 0.04, now=6.12)
    snap_tap = at._process_chunk(0.05, 0.25, now=7.0, peak=0.40)
    assert snap_tap.vocal_burst_count == 2

    # Female neural TTS voices configured & deterministic cache path
    assert "en-US-AvaNeural" in FEMALE_VOICES and "en-PH-RosaNeural" in FEMALE_VOICES
    assert cache_path_for("hello", "en-US-AvaNeural").suffix == ".mp3"

    @dataclass
    class Pt:
        x: float
        y: float

    pts = [Pt(0.5, 0.5) for _ in range(300)]
    pts[33], pts[263] = Pt(0.40, 0.40), Pt(0.60, 0.40)
    pts[10], pts[152] = Pt(0.50, 0.25), Pt(0.50, 0.75)
    pts[1] = Pt(0.50, 0.51)
    yaw, pitch = compute_head_pose_ratios(pts)
    assert is_looking_at_screen(yaw, pitch) is True

    pts[1] = Pt(0.50, 0.68)  # pitched down at keyboard
    assert is_looking_at_screen(*compute_head_pose_ratios(pts)) is False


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
    for col in (
        "time_to_first_compile_pass_sec", "n_compile_errors", "n_logic_mismatches",
        "max_fail_streak", "max_clue_level_reached", "voice_turned_off",
        "n_voice_replays", "n_vocal_sighs", "n_vocal_exclamations",
        "mean_brow_delta", "post_interv_gaze_away_rate",
    ):
        assert col in res["trials"].columns, f"Missing trial column {col}"
    for col in ("clue_level", "next_run_passed", "pre_brow_down", "post_brow_down", "brow_delta"):
        assert col in res["interventions"].columns, f"Missing intervention column {col}"


def test_wide_google_forms_csv_auto_unpivot(tmp_path: Path) -> None:
    import pandas as pd

    blocks_df = pd.DataFrame([
        {"participant_id": "P001", "block": 1, "condition": "control", "expertise_group": "novice"},
        {"participant_id": "P001", "block": 2, "condition": "verbal", "expertise_group": "novice"},
        {"participant_id": "P001", "block": 3, "condition": "implicit", "expertise_group": "novice"},
    ])
    csv_path = tmp_path / "form_responses.csv"
    pd.DataFrame([{
        "Timestamp": "2026/12/03 11:00:00 PM GMT+8",
        "Participant ID (given by the researcher, e.g., P001)": "P001",
        "Programming Experience Group (CCPROG Series Status)": "Intermediate — Finished the full CCPROG series (completed CCPROG1, CCPROG2, and CCPROG3)",
        "Highest CCPROG course completed so far": "Completed CCPROG3",
        "C Debugging Confidence: I feel confident finding and fixing compiler and logic bugs in C on my own.": 6,
        "[Block 1] The assistant seemed supportive and understanding while I was debugging.": 3,
        "[Block 1] Overall, the assistant in this block felt empathetic.": 3,
        "[Block 1] The assistant's feedback felt intrusive or distracting.": 2,
        "[Block 1] The assistant's behavior annoyed me.": 2,
        "[Block 1] The assistant made it harder to focus on reading and fixing the C code.": 2,
        "[Block 1] How frustrated, irritated, or stressed did you feel during this block?": 3,
        "[Block 1] I would want to use this block's assistant in my next C programming session.": 4,
        "[Block 1] Manipulation Check: How did the system respond in this block?": "Brief neutral text hints only (no emotional encouragement, no visual code highlighting/dimming)",
        "[Block 2] The assistant seemed supportive and understanding while I was debugging.": 4,
        "[Block 2] Overall, the assistant in this block felt empathetic.": 4,
        "[Block 2] The assistant's feedback felt intrusive or distracting.": 6,
        "[Block 2] The assistant's behavior annoyed me.": 7,
        "[Block 2] The assistant made it harder to focus on reading and fixing the C code.": 6,
        "[Block 2] How frustrated, irritated, or stressed did you feel during this block?": 5,
        "[Block 2] I would want to use this block's assistant in my next C programming session.": 2,
        "[Block 2] Manipulation Check: How did the system respond in this block?": "Spoken and written emotional encouragement / sympathy",
        "[Block 3] The assistant seemed supportive and understanding while I was debugging.": 5,
        "[Block 3] Overall, the assistant in this block felt empathetic.": 5,
        "[Block 3] The assistant's feedback felt intrusive or distracting.": 1,
        "[Block 3] The assistant's behavior annoyed me.": 1,
        "[Block 3] The assistant made it harder to focus on reading and fixing the C code.": 1,
        "[Block 3] How frustrated, irritated, or stressed did you feel during this block?": 2,
        "[Block 3] I would want to use this block's assistant in my next C programming session.": 7,
        "[Block 3] Manipulation Check: How did the system respond in this block?": "Silent visual code adaptations (line highlighting, simplified error/diff, or focus dimming without chat)",
        "Which block's assistant did you prefer the MOST overall?": "Block 3 Assistant",
        "Which block's assistant annoyed you or got in your way the MOST?": "Block 2 Assistant",
        "When did the assistant's response feel genuinely helpful versus annoying, distracting, or patronizing? Please explain briefly.": "Line highlight helped; voice interrupted me.",
        "How did spoken/written emotional encouragement compare to silent visual code adaptations (highlighting broken lines & simplifying errors) for your workflow?": "Preferred silent adaptations.",
    }]).to_csv(csv_path, index=False)

    merged = merge_google_forms_csv(blocks_df, csv_path)
    assert len(merged) == 3
    assert all(merged["expertise_group"] == "intermediate")
    b2 = merged[merged["block"] == 2].iloc[0]
    b3 = merged[merged["block"] == 3].iloc[0]
    assert b2["intrusiveness_mean"] == 6.5 and b2["mc_verbal"] == 7.0 and b2["preference_rank"] == 3
    assert b3["intrusiveness_mean"] == 1.0 and b3["mc_implicit"] == 7.0 and b3["preference_rank"] == 1


def test_session_manager_delete_session(tmp_path: Path) -> None:
    cfg, cfg_hash = load_config()
    mgr = SessionManager(cfg, cfg_hash, "abc")
    mgr.counter = AssignmentCounter(tmp_path / "assignments.json")

    s_keep = mgr.create_session("P_KEEP", expertise_group="novice")
    assert sorted(s_keep.condition_order) == ["control", "implicit", "verbal"]
    s_keep.log_path = tmp_path / "keep.jsonl"
    s_keep.log("ping")
    assert mgr.delete_session(s_keep.session_id, delete_log=False) is True
    assert mgr.get(s_keep.session_id) is None
    assert s_keep.log_path.exists()

    s_all_v = mgr.create_session("P_VERBAL", expertise_group="novice", condition_order_override=["verbal", "verbal", "verbal"])
    assert s_all_v.condition_order == ["verbal", "verbal", "verbal"]
    mgr.delete_session(s_all_v.session_id, delete_log=True)

    s_wipe = mgr.create_session("P_WIPE", expertise_group="novice")
    s_wipe.log_path = tmp_path / "wipe.jsonl"
    s_wipe.log("ping")
    assert mgr.delete_session(s_wipe.session_id, delete_log=True) is True
    assert mgr.get(s_wipe.session_id) is None
    assert not s_wipe.log_path.exists()

    # Clear all results wipes raw dir, processed dir, assignments.json, and active sessions
    raw_dir = tmp_path / "raw_clear"
    proc_dir = tmp_path / "proc_clear"
    raw_dir.mkdir()
    proc_dir.mkdir()
    (raw_dir / "P001.jsonl").write_text("{}\n", encoding="utf-8")
    (proc_dir / "trials.csv").write_text("a,b\n", encoding="utf-8")
    mgr.create_session("P_ACTIVE", expertise_group="intermediate")
    summary = mgr.clear_all_results(clear_active_sessions=True, raw_dir=raw_dir, processed_dir=proc_dir)
    assert summary["raw_files"] == 1 and summary["processed_items"] == 1 and summary["sessions"] == 1
    assert not list(raw_dir.glob("*.jsonl"))
    assert not list(proc_dir.iterdir())
    assert not mgr.counter.path.exists()
    assert len(mgr.sessions) == 0
