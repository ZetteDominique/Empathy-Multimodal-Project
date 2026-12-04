"""Behavioral struggle detection and unified intervention scheduler.

Pure, deterministic, timestamp-injected logic so it can be unit-tested without sleeps
and replayed over recorded telemetry logs to calibrate thresholds.
"""
from collections import deque
from dataclasses import dataclass, field


DEFAULT_BEHAVIOR_CONFIG = {
    "fail_streak_threshold": 1,
    "eq_window": 6,
    "eq_high_threshold": 0.50,
    "undo_window_sec": 5.0,
    "undo_burst_threshold": 3,
    "delete_window_sec": 10.0,
    "delete_min_chars": 25,
    "delete_ratio_threshold": 0.40,
    "delete_block_chars": 40,
    "idle_threshold_sec": 30.0,
    "idle_start_grace_sec": 40.0,
    "idle_post_run_grace_sec": 15.0,
    "gaze_away_trigger_sec": 5.0,
    "enable_facial_trigger": True,
    "facial_cooldown_sec": 12.0,
    "enable_vocal_trigger": True,
    "vocal_cooldown_sec": 6.0,
    "enable_gaze_trigger": True,
    "gaze_distracted_sec": 6.0,
    "gaze_cooldown_sec": 20.0,
    "scheduler": {
        "cooldown_sec": 3.0,
        "max_interventions_per_task": 99,
        "guaranteed_first_failure": True,
        "productive_edit_reset_sec": 25.0,
    },
}


@dataclass(frozen=True)
class CompileRecord:
    ts: float
    compiled: bool
    outcome: str
    error_type: str | None = None
    error_line: int | None = None


@dataclass
class StruggleDecision:
    detected: bool = False
    should_intervene: bool = False
    trigger: str = ""
    severity: int = 0
    target_line: int | None = None
    suppressed_reason: str | None = None
    signals: dict = field(default_factory=dict)


def compute_error_quotient(records: list[CompileRecord]) -> float:
    """Jadud (2006) Error Quotient over consecutive compilation pairs in [0.0, 1.0].

    Pair weights:
      0  if at least one event compiled cleanly
      8  if both events failed to compile with different error types
      11 if both events failed to compile with the same error type
    Each pair score is normalized by 11 and averaged over all consecutive pairs.
    """
    if len(records) < 2:
        return 0.0
    total = 0.0
    pairs = len(records) - 1
    for prev, curr in zip(records, records[1:]):
        if not prev.compiled and not curr.compiled:
            if prev.error_type and prev.error_type == curr.error_type:
                total += 11.0 / 11.0
            else:
                total += 8.0 / 11.0
    return round(total / pairs, 3)


def _merge_config(override: dict | None) -> dict:
    cfg = {**DEFAULT_BEHAVIOR_CONFIG, "scheduler": {**DEFAULT_BEHAVIOR_CONFIG["scheduler"]}}
    if not override:
        return cfg
    for k, v in override.items():
        if k == "scheduler" and isinstance(v, dict):
            cfg["scheduler"].update(v)
        else:
            cfg[k] = v
    return cfg


class BehaviorMonitor:
    """Tracks behavioral signals for one participant and schedules interventions uniformly."""

    def __init__(self, config: dict | None = None) -> None:
        self.cfg = _merge_config(config)
        self.sched = self.cfg["scheduler"]
        self.muted: bool = False
        self.reset_task(now=0.0)

    def reset_block(self) -> None:
        """Called when entering a new experimental condition block."""
        self.muted = False

    def reset_task(
        self,
        now: float,
        focus_line: int | None = None,
        practice_mode: bool = False,
        reset_mute: bool = False,
    ) -> None:
        if reset_mute:
            self.muted = False
        self.focus_line: int | None = focus_line
        self.last_target_line: int | None = focus_line
        self.practice_mode: bool = practice_mode

        self.task_started_at: float = now
        self.last_activity: float = now
        self.last_run_at: float | None = None
        self.last_failure_at: float | None = None
        self.idle_announced: bool = False

        self.fail_streak: int = 0
        self.same_error_streak: int = 0
        self.last_error_type: str | None = None
        self.compile_history: list[CompileRecord] = []

        self.undo_times: deque[float] = deque()
        self.edit_window: deque[tuple[float, int, int]] = deque()  # (ts, inserted, deleted)
        self.productive_edits_since_failure: int = 0
        self.paste_count: int = 0
        self.blur_count: int = 0

        self.first_failure_triggered: bool = False
        self.interventions_shown: int = 0
        self.last_intervention_at: float = -1e9
        self.active_severity: int = 0
        self._last_facial_at: float = -1e9
        self._last_vocal_at: float = -1e9
        self._last_gaze_at: float = -1e9
        self._seen_vocal_bursts: int = 0

    def set_muted(self, muted: bool) -> None:
        self.muted = muted

    @property
    def rolling_eq(self) -> float:
        w = int(self.cfg["eq_window"])
        return compute_error_quotient(self.compile_history[-w:])

    @property
    def task_eq(self) -> float:
        return compute_error_quotient(self.compile_history)

    def _prune(self, now: float) -> None:
        u_win = float(self.cfg["undo_window_sec"])
        while self.undo_times and (now - self.undo_times[0]) > u_win:
            self.undo_times.popleft()
        d_win = float(self.cfg["delete_window_sec"])
        while self.edit_window and (now - self.edit_window[0][0]) > d_win:
            self.edit_window.popleft()

    def _signals(self, now: float, vision_snapshot=None) -> dict:
        self._prune(now)
        ins = sum(x[1] for x in self.edit_window)
        dels = sum(x[2] for x in self.edit_window)
        ratio = round(dels / max(1, ins + dels), 3) if (ins + dels) > 0 else 0.0
        sig = {
            "fail_streak": self.fail_streak,
            "same_error_streak": self.same_error_streak,
            "error_quotient": self.rolling_eq,
            "undos_in_window": len(self.undo_times),
            "deleted_chars_in_window": dels,
            "delete_ratio": ratio,
            "idle_sec": round(max(0.0, now - self.last_activity), 1),
            "interventions_shown": self.interventions_shown,
            "muted": self.muted,
        }
        if vision_snapshot is not None:
            sig["looking_at_screen"] = vision_snapshot.looking_at_screen
            sig["away_streak_sec"] = getattr(vision_snapshot, "away_streak_sec", None)
        return sig

    def _schedule(
        self,
        trigger: str,
        severity: int,
        target_line: int | None,
        now: float,
        vision_snapshot=None,
        bypass_cooldown: bool = False,
    ) -> StruggleDecision:
        signals = self._signals(now, vision_snapshot)
        line = target_line if target_line is not None else self.last_target_line

        if self.practice_mode:
            return StruggleDecision(True, False, trigger, severity, line, "practice_mode", signals)
        if self.muted:
            return StruggleDecision(True, False, trigger, severity, line, "muted", signals)
        if self.interventions_shown >= int(self.sched["max_interventions_per_task"]):
            return StruggleDecision(True, False, trigger, severity, line, "cap_reached", signals)
        if not bypass_cooldown and (now - self.last_intervention_at) < float(self.sched["cooldown_sec"]):
            return StruggleDecision(True, False, trigger, severity, line, "cooldown", signals)

        self.interventions_shown += 1
        self.last_intervention_at = now
        self.active_severity = max(self.active_severity, severity)
        signals["interventions_shown"] = self.interventions_shown
        return StruggleDecision(True, True, trigger, severity, line, None, signals)

    def record_edit(
        self,
        now: float,
        chars_inserted: int,
        chars_deleted: int,
        cursor_line: int | None = None,
    ) -> StruggleDecision:
        self.last_activity = now
        self.idle_announced = False
        self.edit_window.append((now, max(0, chars_inserted), max(0, chars_deleted)))
        self._prune(now)

        if chars_inserted > 0 and chars_deleted < int(self.cfg["delete_block_chars"]):
            self.productive_edits_since_failure += 1

        total_ins = sum(x[1] for x in self.edit_window)
        total_del = sum(x[2] for x in self.edit_window)
        ratio = total_del / max(1, total_ins + total_del)

        burst = (
            chars_deleted >= int(self.cfg["delete_block_chars"])
            or (
                total_del >= int(self.cfg["delete_min_chars"])
                and ratio > float(self.cfg["delete_ratio_threshold"])
            )
        )
        if burst:
            severity = 2 if (self.fail_streak >= 1 or self.rolling_eq >= float(self.cfg["eq_high_threshold"])) else 1
            return self._schedule("deletion_burst", severity, self.last_target_line or cursor_line, now)
        return StruggleDecision(detected=False, signals=self._signals(now))

    def record_undo(self, now: float, cursor_line: int | None = None) -> StruggleDecision:
        self.last_activity = now
        self.idle_announced = False
        self.undo_times.append(now)
        self._prune(now)

        if len(self.undo_times) >= int(self.cfg["undo_burst_threshold"]):
            severity = 2 if (self.fail_streak >= 1 or self.rolling_eq >= float(self.cfg["eq_high_threshold"])) else 1
            return self._schedule("rapid_undo", severity, self.last_target_line or cursor_line, now)
        return StruggleDecision(detected=False, signals=self._signals(now))

    def record_paste(self, now: float, length: int = 0) -> None:
        self.last_activity = now
        self.idle_announced = False
        self.paste_count += 1

    def record_blur(self, now: float) -> None:
        self.blur_count += 1

    def record_run(
        self,
        now: float,
        outcome: str,
        compiled: bool,
        error_type: str | None = None,
        target_line: int | None = None,
    ) -> StruggleDecision:
        self.last_activity = now
        self.last_run_at = now
        self.idle_announced = False
        self.compile_history.append(
            CompileRecord(ts=now, compiled=compiled, outcome=outcome, error_type=error_type, error_line=target_line)
        )

        if outcome == "pass":
            self.fail_streak = 0
            self.same_error_streak = 0
            self.last_error_type = None
            self.active_severity = 0
            self.productive_edits_since_failure = 0
            return StruggleDecision(detected=False, signals=self._signals(now))

        # Failed run (compile_error, runtime_error, timeout, or mismatch)
        self.fail_streak += 1
        self.last_failure_at = now
        self.productive_edits_since_failure = 0
        if error_type and error_type == self.last_error_type:
            self.same_error_streak += 1
        else:
            self.same_error_streak = 1
            self.last_error_type = error_type

        if target_line is not None:
            self.last_target_line = target_line
        elif self.last_target_line is None:
            self.last_target_line = self.focus_line

        if (
            self.sched.get("guaranteed_first_failure", True)
            and not self.first_failure_triggered
            and not self.practice_mode
        ):
            self.first_failure_triggered = True
            return self._schedule(
                "guaranteed_first_error",
                severity=1,
                target_line=self.last_target_line,
                now=now,
                bypass_cooldown=True,
            )

        streak_th = int(self.cfg["fail_streak_threshold"])
        if self.fail_streak >= streak_th:
            if self.fail_streak >= 4:
                return self._schedule("deep_stuck_clues", 3, self.last_target_line, now)
            if self.fail_streak >= 3 or self.same_error_streak >= 3 or (
                self.rolling_eq >= float(self.cfg["eq_high_threshold"]) and self.fail_streak >= 3
            ):
                return self._schedule("heavy_fail_streak", 3, self.last_target_line, now)
            if self.same_error_streak == 2 and self.fail_streak >= 2:
                return self._schedule("same_error_stuck", 2, self.last_target_line, now)
            severity = 2 if self.fail_streak >= 2 else 1
            return self._schedule("fail_streak", severity, self.last_target_line, now)

        return StruggleDecision(detected=False, signals=self._signals(now))

    def check_idle(self, now: float, vision_snapshot=None) -> StruggleDecision:
        if self.idle_announced:
            return StruggleDecision(detected=False, signals=self._signals(now, vision_snapshot))
        if (now - self.task_started_at) < float(self.cfg["idle_start_grace_sec"]):
            return StruggleDecision(detected=False, signals=self._signals(now, vision_snapshot))
        if self.last_run_at is not None and (now - self.last_run_at) < float(self.cfg["idle_post_run_grace_sec"]):
            return StruggleDecision(detected=False, signals=self._signals(now, vision_snapshot))
        if (now - self.last_activity) < float(self.cfg["idle_threshold_sec"]):
            return StruggleDecision(detected=False, signals=self._signals(now, vision_snapshot))

        # Optional gaze gating: if camera is active and participant is looking at screen,
        # treat idle as productive reading/thinking rather than disengagement.
        if (
            vision_snapshot is not None
            and getattr(vision_snapshot, "camera_ok", False)
            and getattr(vision_snapshot, "looking_at_screen", None) is not None
        ):
            if vision_snapshot.looking_at_screen is True:
                return StruggleDecision(
                    detected=False,
                    suppressed_reason="gaze_thinking",
                    signals=self._signals(now, vision_snapshot),
                )
            away_streak = getattr(vision_snapshot, "away_streak_sec", 0.0) or 0.0
            if away_streak < float(self.cfg["gaze_away_trigger_sec"]):
                return StruggleDecision(detected=False, signals=self._signals(now, vision_snapshot))

        self.idle_announced = True
        severity = 2 if (self.fail_streak >= 1 or self.rolling_eq >= float(self.cfg["eq_high_threshold"])) else 1
        return self._schedule("idle", severity, self.last_target_line, now, vision_snapshot=vision_snapshot)

    def check_multimodal_frustration(
        self, now: float, vision_snapshot=None, audio_snapshot=None
    ) -> StruggleDecision:
        """Detect sustained facial frustration (AU4), vocal sighs/exclamations, or extended gaze-away."""
        # 1. Facial frustration (sustained brow furrowing while looking at screen)
        if (
            self.cfg.get("enable_facial_trigger", True)
            and vision_snapshot is not None
            and getattr(vision_snapshot, "camera_ok", False)
            and getattr(vision_snapshot, "facial_frustrated", False)
            and (now - self._last_facial_at) >= float(self.cfg.get("facial_cooldown_sec", 15.0))
        ):
            self._last_facial_at = now
            severity = 2 if (self.fail_streak >= 1 or self.rolling_eq >= float(self.cfg["eq_high_threshold"])) else 1
            return self._schedule("facial_frustration", severity, self.last_target_line, now, vision_snapshot=vision_snapshot)

        # 2. Vocal frustration (separate breathy sigh vs. loud exclamation)
        if (
            self.cfg.get("enable_vocal_trigger", True)
            and audio_snapshot is not None
            and getattr(audio_snapshot, "mic_ok", False)
        ):
            bursts = int(getattr(audio_snapshot, "vocal_burst_count", 0) or 0)
            if bursts > self._seen_vocal_bursts:
                self._seen_vocal_bursts = bursts
                if (now - self._last_vocal_at) >= float(self.cfg.get("vocal_cooldown_sec", 12.0)):
                    self._last_vocal_at = now
                    kind = str(getattr(audio_snapshot, "last_burst_kind", "") or "").lower()
                    if kind == "sigh":
                        trig = "vocal_sigh"
                    elif kind == "exclamation":
                        trig = "vocal_exclamation"
                    else:
                        trig = "vocal_frustration"
                    severity = 2 if (self.fail_streak >= 1 or kind == "exclamation") else 1
                    return self._schedule(trig, severity, self.last_target_line, now, vision_snapshot=vision_snapshot)

        # 3. Extended gaze away from screen (>= 6s continuous)
        if (
            self.cfg.get("enable_gaze_trigger", True)
            and vision_snapshot is not None
            and getattr(vision_snapshot, "camera_ok", False)
            and getattr(vision_snapshot, "looking_at_screen", None) is False
        ):
            away = float(getattr(vision_snapshot, "current_gaze_away_sec", 0.0) or 0.0)
            if (
                away >= float(self.cfg.get("gaze_distracted_sec", 6.0))
                and (now - self._last_gaze_at) >= float(self.cfg.get("gaze_cooldown_sec", 22.0))
            ):
                self._last_gaze_at = now
                severity = 2 if self.fail_streak >= 2 else 1
                return self._schedule("gaze_distracted", severity, self.last_target_line, now, vision_snapshot=vision_snapshot)

        return StruggleDecision(detected=False, signals=self._signals(now, vision_snapshot))

    def should_relax_adaptation(self, now: float) -> bool:
        """True once the participant has been editing smoothly after a previous failure."""
        if self.active_severity <= 0 or self.last_failure_at is None:
            return False
        reset_sec = float(self.sched.get("productive_edit_reset_sec", 25.0))
        return (
            self.productive_edits_since_failure >= 3
            and (now - self.last_failure_at) >= reset_sec
        )
