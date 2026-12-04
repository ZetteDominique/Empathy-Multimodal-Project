"""Tests for behavioral struggle detection, Jadud Error Quotient, and unified scheduler."""
from dataclasses import dataclass
import pytest

from modalities.behavior import BehaviorMonitor, CompileRecord, compute_error_quotient


@dataclass
class FakeVision:
    camera_ok: bool = True
    looking_at_screen: bool | None = True
    away_streak_sec: float = 0.0
    current_gaze_away_sec: float = 0.0
    facial_frustrated: bool = False


@dataclass
class FakeAudio:
    mic_ok: bool = True
    vocal_burst_count: int = 0
    last_burst_kind: str = ""


def test_jadud_error_quotient_exact_weights() -> None:
    # Fewer than 2 events -> 0.0
    assert compute_error_quotient([CompileRecord(0, False, "compile_error", "missing_semicolon")]) == 0.0

    # Two consecutive compile errors of the SAME type -> 11/11 = 1.0
    same = [
        CompileRecord(1, False, "compile_error", "missing_semicolon"),
        CompileRecord(2, False, "compile_error", "missing_semicolon"),
    ]
    assert compute_error_quotient(same) == 1.0

    # Two consecutive compile errors of DIFFERENT types -> 8/11
    diff = [
        CompileRecord(1, False, "compile_error", "missing_semicolon"),
        CompileRecord(2, False, "compile_error", "undeclared_identifier"),
    ]
    assert compute_error_quotient(diff) == pytest.approx(8 / 11, abs=0.002)

    # Error followed by success -> 0.0
    fixed = [
        CompileRecord(1, False, "compile_error", "missing_semicolon"),
        CompileRecord(2, True, "pass", None),
    ]
    assert compute_error_quotient(fixed) == 0.0


def test_per_error_severity_escalation_and_short_cooldown() -> None:
    bm = BehaviorMonitor()  # default: fail_streak_threshold=1, cooldown=3s
    bm.reset_task(now=0.0, focus_line=9)

    d1 = bm.record_run(now=10.0, outcome="compile_error", compiled=False, error_type="missing_semicolon", target_line=6)
    assert d1.should_intervene and d1.severity == 1

    # Spam click 1s later -> suppressed by 3s anti-spam cooldown
    d_spam = bm.record_run(now=11.0, outcome="compile_error", compiled=False, error_type="missing_semicolon", target_line=6)
    assert d_spam.detected and not d_spam.should_intervene and d_spam.suppressed_reason == "cooldown"

    # Next error 5s later -> fires at Severity 2 or 3
    d2 = bm.record_run(now=16.0, outcome="compile_error", compiled=False, error_type="missing_semicolon", target_line=6)
    assert d2.should_intervene and d2.severity == 3


def test_guaranteed_first_failure_cooldown_and_cap() -> None:
    bm = BehaviorMonitor({"fail_streak_threshold": 2, "scheduler": {"cooldown_sec": 45.0, "max_interventions_per_task": 2, "guaranteed_first_failure": True}})
    bm.reset_task(now=0.0, focus_line=9)

    # First failure triggers guaranteed_first_error at severity 1
    d1 = bm.record_run(now=10.0, outcome="compile_error", compiled=False, error_type="missing_semicolon", target_line=6)
    assert d1.detected and d1.should_intervene
    assert d1.trigger == "guaranteed_first_error" and d1.severity == 1 and d1.target_line == 6

    # Second failure within 45s cooldown -> detected but suppressed by cooldown
    d2 = bm.record_run(now=20.0, outcome="compile_error", compiled=False, error_type="missing_semicolon", target_line=6)
    assert d2.detected and not d2.should_intervene and d2.suppressed_reason == "cooldown"

    # Third failure after cooldown -> fires heavy_fail_streak at severity 3 (unlocks clue)
    d3 = bm.record_run(now=70.0, outcome="compile_error", compiled=False, error_type="missing_semicolon", target_line=6)
    assert d3.detected and d3.should_intervene and d3.trigger == "heavy_fail_streak" and d3.severity == 3

    # Fourth failure even after cooldown -> suppressed by per-task cap (max=2)
    d4 = bm.record_run(now=150.0, outcome="compile_error", compiled=False, error_type="missing_semicolon", target_line=6)
    assert d4.detected and not d4.should_intervene and d4.suppressed_reason == "cap_reached"


def test_mute_and_practice_mode_suppress_interventions() -> None:
    bm = BehaviorMonitor()
    bm.reset_task(now=0.0, focus_line=8, practice_mode=True)
    d = bm.record_run(now=5.0, outcome="compile_error", compiled=False, error_type="missing_semicolon")
    assert not d.should_intervene  # guaranteed_first_failure doesn't fire in practice
    d2 = bm.record_run(now=10.0, outcome="compile_error", compiled=False, error_type="missing_semicolon")
    assert d2.detected and not d2.should_intervene and d2.suppressed_reason == "practice_mode"

    bm.reset_task(now=0.0, focus_line=8, practice_mode=False)
    bm.set_muted(True)
    dm = bm.record_run(now=5.0, outcome="compile_error", compiled=False, error_type="missing_semicolon")
    assert dm.detected and not dm.should_intervene and dm.suppressed_reason == "muted"


def test_rapid_undo_and_deletion_burst() -> None:
    bm = BehaviorMonitor({"undo_window_sec": 5.0, "undo_burst_threshold": 3, "delete_block_chars": 40})
    bm.reset_task(now=0.0, focus_line=10)

    assert not bm.record_undo(1.0).detected
    assert not bm.record_undo(2.5).detected
    d = bm.record_undo(4.0)
    assert d.detected and d.should_intervene and d.trigger == "rapid_undo"

    bm.reset_task(now=0.0, focus_line=10)
    dd = bm.record_edit(now=5.0, chars_inserted=0, chars_deleted=55, cursor_line=7)
    assert dd.detected and dd.should_intervene and dd.trigger == "deletion_burst" and dd.target_line == 10


def test_idle_grace_periods_and_gaze_gating() -> None:
    bm = BehaviorMonitor({"idle_threshold_sec": 40.0, "idle_start_grace_sec": 60.0, "idle_post_run_grace_sec": 20.0, "gaze_away_trigger_sec": 5.0})
    bm.reset_task(now=0.0, focus_line=5)

    # Inside start grace (50s < 60s) -> does not fire even though idle > 40s
    assert not bm.check_idle(50.0).detected

    # Past start grace, looking AT screen -> treated as thinking (not interrupted)
    d_think = bm.check_idle(65.0, vision_snapshot=FakeVision(camera_ok=True, looking_at_screen=True, away_streak_sec=0.0))
    assert not d_think.detected and d_think.suppressed_reason == "gaze_thinking"

    # Looking AWAY for 2s (< 5s threshold) -> wait
    assert not bm.check_idle(67.0, vision_snapshot=FakeVision(camera_ok=True, looking_at_screen=False, away_streak_sec=2.0)).detected

    # Looking AWAY for 6s (>= 5s) -> triggers idle!
    d_away = bm.check_idle(72.0, vision_snapshot=FakeVision(camera_ok=True, looking_at_screen=False, away_streak_sec=6.0))
    assert d_away.detected and d_away.should_intervene and d_away.trigger == "idle"

    # Without camera (None), pure behavioral idle works after grace period
    bm.reset_task(now=0.0, focus_line=5)
    d_nocam = bm.check_idle(65.0, vision_snapshot=None)
    assert d_nocam.detected and d_nocam.should_intervene and d_nocam.trigger == "idle"


def test_relax_adaptation_after_productive_edits() -> None:
    bm = BehaviorMonitor({"scheduler": {"productive_edit_reset_sec": 20.0}})
    bm.reset_task(now=0.0, focus_line=5)
    bm.record_run(now=10.0, outcome="compile_error", compiled=False, error_type="missing_semicolon")
    assert bm.active_severity == 1
    for t in (15.0, 22.0, 32.0):
        bm.record_edit(now=t, chars_inserted=5, chars_deleted=0)
    assert bm.should_relax_adaptation(32.0) is True


def test_multimodal_facial_and_vocal_frustration_triggers() -> None:
    bm = BehaviorMonitor({
        "facial_cooldown_sec": 15.0,
        "vocal_cooldown_sec": 12.0,
        "gaze_distracted_sec": 6.0,
        "gaze_cooldown_sec": 20.0,
        "scheduler": {"cooldown_sec": 3.0},
    })
    bm.reset_task(now=0.0, focus_line=6)

    # 1. Sustained facial frustration (AU4) fires facial_frustration
    df = bm.check_multimodal_frustration(now=10.0, vision_snapshot=FakeVision(facial_frustrated=True))
    assert df.detected and df.should_intervene and df.trigger == "facial_frustration"

    # Second facial check within 15s facial cooldown does not re-fire
    assert not bm.check_multimodal_frustration(now=15.0, vision_snapshot=FakeVision(facial_frustrated=True)).detected

    # 2. Breathy sigh fires vocal_sigh
    ds = bm.check_multimodal_frustration(now=16.0, audio_snapshot=FakeAudio(vocal_burst_count=1, last_burst_kind="sigh"))
    assert ds.detected and ds.should_intervene and ds.trigger == "vocal_sigh"

    # 3. Loud exclamation ("WHAATT!") after vocal cooldown fires vocal_exclamation at severity 2
    de = bm.check_multimodal_frustration(now=30.0, audio_snapshot=FakeAudio(vocal_burst_count=2, last_burst_kind="exclamation"))
    assert de.detected and de.should_intervene and de.trigger == "vocal_exclamation" and de.severity == 2

    # 4. Extended gaze away (>= 6s) fires gaze_distracted
    dg = bm.check_multimodal_frustration(
        now=36.0,
        vision_snapshot=FakeVision(looking_at_screen=False, current_gaze_away_sec=7.2),
    )
    assert dg.detected and dg.should_intervene and dg.trigger == "gaze_distracted"


def test_same_error_stuck_and_heavy_fail_streak_progression() -> None:
    bm = BehaviorMonitor()
    bm.reset_task(now=0.0, focus_line=15)

    d1 = bm.record_run(now=10.0, outcome="compile_error", compiled=False, error_type="missing_paren", target_line=15)
    assert d1.trigger == "guaranteed_first_error" and d1.severity == 1

    d2 = bm.record_run(now=15.0, outcome="compile_error", compiled=False, error_type="missing_paren", target_line=15)
    assert d2.trigger == "same_error_stuck" and d2.severity == 2

    d3 = bm.record_run(now=20.0, outcome="compile_error", compiled=False, error_type="missing_paren", target_line=15)
    assert d3.trigger == "heavy_fail_streak" and d3.severity == 3

    d4 = bm.record_run(now=25.0, outcome="compile_error", compiled=False, error_type="missing_paren", target_line=15)
    assert d4.trigger == "deep_stuck_clues" and d4.severity == 3
