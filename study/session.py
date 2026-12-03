"""Per-participant study session state, counterbalancing, message selection, and JSONL telemetry."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
import uuid
import yaml

from c_core.tasks import TASKS, CTask
from modalities.behavior import BehaviorMonitor
from study.questionnaires import classify_expertise, score_pretest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ASSIGNMENTS_PATH = DATA_DIR / "assignments.json"


def load_config(path: Path = CONFIG_PATH) -> tuple[dict, str]:
    raw_bytes = path.read_bytes()
    cfg_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
    cfg = yaml.safe_load(raw_bytes.decode("utf-8"))
    return cfg, cfg_hash


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True, timeout=2.0,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def get_admin_key(cfg: dict) -> str:
    env_name = cfg.get("app", {}).get("admin_key_env", "EMPATHY_ADMIN_KEY")
    default = cfg.get("app", {}).get("default_admin_key", "empathy-admin")
    return os.environ.get(env_name, default)


def compute_schedule(cfg: dict, group_count: int) -> tuple[list[str], list[str]]:
    """Assign counterbalanced condition order & Latin-square task set order.

    Rotates cleanly across all 6 * 3 = 18 (condition_order, task_set_order) pairings
    within each expertise group before repeating.
    """
    study_cfg = cfg["study"]
    cond_orders = study_cfg["condition_orders"]
    set_orders = study_cfg["task_set_orders"]
    c_idx = group_count % len(cond_orders)
    s_idx = (group_count + (group_count // len(cond_orders))) % len(set_orders)
    return list(cond_orders[c_idx]), list(set_orders[s_idx])


class AssignmentCounter:
    """Persists counterbalanced assignment counts per expertise group across restarts."""

    def __init__(self, path: Path = ASSIGNMENTS_PATH) -> None:
        self.path = path

    def _read(self) -> dict:
        if not self.path.exists():
            return {"counts": {"novice": 0, "intermediate": 0}, "history": []}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {"counts": {"novice": 0, "intermediate": 0}, "history": []}

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def next_schedule(
        self, cfg: dict, participant_id: str, expertise_group: str
    ) -> tuple[list[str], list[str]]:
        data = self._read()
        key = "intermediate" if expertise_group == "intermediate" else "novice"
        n = int(data["counts"].get(key, 0))
        cond_order, set_order = compute_schedule(cfg, n)
        data["counts"][key] = n + 1
        data["history"].append({
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "participant_id": participant_id,
            "expertise_group": key,
            "group_index": n,
            "condition_order": cond_order,
            "task_set_order": set_order,
        })
        self._write(data)
        return cond_order, set_order


@dataclass
class SessionState:
    """Isolated state for one participant session (never shared globally across tabs)."""

    session_id: str
    participant_id: str
    cfg: dict
    config_hash: str
    git_commit: str
    expertise_group: str = "pending"          # 'novice', 'intermediate', or 'pending' (auto after pretest)
    expertise_override: bool = False          # True if researcher explicitly set expertise on /admin
    condition_order: list[str] = field(default_factory=list)
    task_set_order: list[str] = field(default_factory=list)
    demo_mode: bool = False
    demo_condition: str = "implicit"
    demo_task_id: str = "A1_array_sum"

    # Flow state machine:
    # consent -> pretest -> (calibration) -> practice -> block_intro -> task -> task_check
    #   -> [task 2 -> task_check] -> block_survey -> ... -> final_ranking -> debrief
    stage: str = "consent"
    block_idx: int = -1                       # -1 = practice/pre, 0..2 = study blocks 1..3
    task_in_block: int = 0                    # 0 or 1 within a block
    trial_index: int = 0                      # monotonic count of task attempts (0 = practice, 1..6 = study)

    # Consent & demographics
    consent_data: bool = False
    consent_webcam: bool = False
    pretest_score: int | None = None
    course_level: str = ""
    years_coding: float = 0.0

    # Active task runtime state (persists across browser refreshes)
    current_code: str = ""
    task_started_mono: float = 0.0
    task_runs: int = 0
    task_solved: bool = False
    task_timed_out: bool = False
    task_skipped: bool = False
    task_logged_start: bool = False
    last_run_result: dict | None = None
    last_explanation: object | None = None
    last_intervention_mono: float | None = None
    last_intervention_id: str | None = None
    chat_history: list[dict] = field(default_factory=list)
    active_adaptation_level: int = 0
    active_highlight_line: int | None = None
    paused: bool = False

    # Lifecycle & trackers
    session_started_mono: float = field(default_factory=time.monotonic)
    behavior: BehaviorMonitor = field(init=False)
    log_path: Path = field(init=False)
    _rng: random.Random = field(init=False)
    _last_msg_idx: dict[tuple[str, str], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.behavior = BehaviorMonitor(self.cfg.get("behavior"))
        self._rng = random.Random(f"{self.participant_id}:{self.session_id}")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        safe_pid = "".join(c for c in self.participant_id if c.isalnum() or c in "-_") or "anon"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.log_path = RAW_DIR / f"{safe_pid}_{stamp}_{self.session_id[:6]}.jsonl"
        if self.demo_mode:
            self.stage = "task"
            self.condition_order = ["control", "verbal", "implicit"]
            self.task_set_order = ["A", "B", "C"]
            self.start_current_task(force=True)
        self.log(
            "session_start",
            app_version="2.0",
            git_commit=self.git_commit,
            config_hash=self.config_hash,
            demo_mode=self.demo_mode,
        )

    @property
    def active_condition(self) -> str:
        if self.demo_mode:
            return self.demo_condition
        if self.stage == "practice" or self.block_idx < 0:
            return "none"
        if 0 <= self.block_idx < len(self.condition_order):
            return self.condition_order[self.block_idx]
        return "none"

    @property
    def active_task_set(self) -> str:
        if self.demo_mode:
            t = TASKS.get(self.demo_task_id)
            return t.task_set if t else "sandbox"
        if self.stage == "practice" or self.block_idx < 0:
            return "practice"
        if 0 <= self.block_idx < len(self.task_set_order):
            return self.task_set_order[self.block_idx]
        return ""

    def current_task(self) -> CTask | None:
        if self.demo_mode:
            return TASKS.get(self.demo_task_id) or next(iter(TASKS.values()), None)
        if self.stage == "practice" or (self.stage == "task_check" and self.block_idx < 0):
            return TASKS.get(self.cfg["study"]["practice_task_id"])
        if 0 <= self.block_idx < len(self.task_set_order):
            set_name = self.task_set_order[self.block_idx]
            ids = self.cfg["study"]["task_sets"][set_name]
            if 0 <= self.task_in_block < len(ids):
                return TASKS.get(ids[self.task_in_block])
        return None

    def time_limit_sec(self) -> int:
        if self.demo_mode:
            return 0  # no countdown in demo mode
        if self.stage == "practice" or self.block_idx < 0:
            return int(self.cfg["study"].get("practice_time_limit_sec", 300))
        return int(self.cfg["study"].get("task_time_limit_sec", 420))

    def seconds_remaining(self, now: float | None = None) -> int:
        limit = self.time_limit_sec()
        if limit <= 0:
            return 0
        now = time.monotonic() if now is None else now
        elapsed = max(0.0, now - self.task_started_mono)
        return max(0, int(round(limit - elapsed)))

    def start_current_task(self, force: bool = False) -> None:
        if self.task_logged_start and not force:
            return
        task = self.current_task()
        if not task:
            return
        now = time.monotonic()
        self.current_code = task.starter_code
        self.task_started_mono = now
        self.task_runs = 0
        self.task_solved = False
        self.task_timed_out = False
        self.task_skipped = False
        self.task_logged_start = True
        self.last_run_result = None
        self.last_explanation = None
        self.last_intervention_mono = None
        self.last_intervention_id = None
        self.chat_history = []
        self.active_adaptation_level = 0
        self.active_highlight_line = None
        is_practice = (not self.demo_mode) and (self.stage == "practice" or self.block_idx < 0)
        self.behavior.reset_task(
            now=now,
            focus_line=task.focus_line,
            practice_mode=is_practice,
            reset_mute=self.demo_mode,
        )
        self.log("task_start", focus_line=task.focus_line, bug_types=list(task.bug_types))

    def finish_current_task(self, reason: str, vision_snap=None) -> None:
        """Close the active task ('solved' | 'timeout' | 'skipped') and transition stage."""
        elapsed = round(max(0.0, time.monotonic() - self.task_started_mono), 2)
        if reason == "timeout":
            self.task_timed_out = True
        elif reason == "skipped":
            self.task_skipped = True
        self.log(
            "task_end",
            vision_snap=vision_snap,
            end_reason=reason,
            solved=self.task_solved,
            timed_out=self.task_timed_out,
            skipped=self.task_skipped,
            time_on_task_sec=elapsed,
            n_runs=self.task_runs,
            n_interventions=self.behavior.interventions_shown,
            error_quotient=self.behavior.task_eq,
            paste_count=self.behavior.paste_count,
            blur_count=self.behavior.blur_count,
            muted=self.behavior.muted,
        )
        self.task_logged_start = False
        if self.demo_mode:
            return
        if self.block_idx < 0:
            # Practice finished -> enter Block 1 intro
            self.block_idx = 0
            self.task_in_block = 0
            self.behavior.reset_block()
            self.stage = "block_intro"
        else:
            # Study task -> 1-item frustration check (used for RQ3 detector validation)
            self.stage = "task_check"

    def submit_task_check(self, frustration_rating: int, vision_snap=None) -> None:
        self.log(
            "questionnaire",
            vision_snap=vision_snap,
            instrument="task_frustration",
            responses={"task_frustration": int(frustration_rating)},
        )
        set_name = self.task_set_order[self.block_idx]
        tasks_in_this_block = self.cfg["study"]["task_sets"][set_name]
        if self.task_in_block + 1 < len(tasks_in_this_block):
            self.task_in_block += 1
            self.trial_index += 1
            self.stage = "task"
            self.start_current_task(force=True)
        else:
            self.stage = "block_survey"

    def submit_block_survey(self, responses: dict, comment: str = "", vision_snap=None) -> None:
        self.log(
            "questionnaire",
            vision_snap=vision_snap,
            instrument="block_survey",
            responses=responses,
            comment=comment.strip(),
        )
        if self.block_idx + 1 < len(self.condition_order):
            self.block_idx += 1
            self.task_in_block = 0
            self.behavior.reset_block()
            self.stage = "block_intro"
        else:
            self.stage = "final_ranking"

    def submit_pretest(
        self,
        answers: dict[str, str],
        course_level: str,
        years_coding: float,
        self_efficacy: dict[str, int],
        counter: AssignmentCounter,
        vision_snap=None,
    ) -> None:
        score = score_pretest(answers)
        self.pretest_score = score
        self.course_level = course_level
        self.years_coding = years_coding
        min_score = int(self.cfg["study"].get("pretest_intermediate_min_score", 4))
        inferred = classify_expertise(score, course_level, min_score=min_score)
        if not self.expertise_override:
            self.expertise_group = inferred
        if not self.condition_order or not self.task_set_order:
            self.condition_order, self.task_set_order = counter.next_schedule(
                self.cfg, self.participant_id, self.expertise_group
            )
        self.log(
            "pretest_submitted",
            vision_snap=vision_snap,
            pretest_score=score,
            inferred_expertise=inferred,
            assigned_expertise=self.expertise_group,
            course_level=course_level,
            years_coding=years_coding,
            answers=answers,
            self_efficacy=self_efficacy,
        )
        if self.consent_webcam:
            self.stage = "calibration"
        else:
            self.stage = "practice"
            self.trial_index = 0
            self.start_current_task(force=True)

    def finish_calibration(self, vision_snap=None, skipped: bool = False) -> None:
        self.log("vision_calibration", vision_snap=vision_snap, skipped=skipped)
        self.stage = "practice"
        self.trial_index = 0
        self.start_current_task(force=True)

    def start_block_after_intro(self, pre_sam: dict[str, int], vision_snap=None) -> None:
        self.log("questionnaire", vision_snap=vision_snap, instrument="pre_block_sam", responses=pre_sam)
        self.trial_index += 1
        self.stage = "task"
        self.start_current_task(force=True)

    def submit_final_ranking(self, ranking: dict, best_why: str, annoy_why: str, vision_snap=None) -> None:
        # Map block-blind labels (block_1, block_2, block_3) to actual conditions for analysis.
        cond_ranking = {}
        for rank_pos, block_key in ranking.items():
            idx = int(block_key.split("_")[1]) - 1
            if 0 <= idx < len(self.condition_order):
                cond_ranking[rank_pos] = self.condition_order[idx]
        self.log(
            "preference",
            vision_snap=vision_snap,
            block_ranking=ranking,
            condition_ranking=cond_ranking,
            best_why=best_why.strip(),
            annoy_why=annoy_why.strip(),
        )
        self.log("session_end", vision_snap=vision_snap)
        self.stage = "debrief"

    def pick_message(
        self,
        condition: str,
        trigger: str,
        short_reason: str,
        target_line: int | None,
    ) -> tuple[str, str]:
        """Select a non-repeating message variant from the frozen bank in config.yaml."""
        bank = self.cfg.get("messages", {}).get(condition, {})
        variants = bank.get(trigger) or bank.get("fail_streak") or ["Check {line_hint}."]
        key = (condition, trigger)
        last_idx = self._last_msg_idx.get(key, -1)
        choices = [i for i in range(len(variants)) if i != last_idx] or [0]
        idx = self._rng.choice(choices)
        self._last_msg_idx[key] = idx
        line_hint = f"line {target_line}" if target_line else "the relevant line"
        reason = short_reason.strip() if short_reason else "Review the output below."
        text = variants[idx].format(line_hint=line_hint, short_reason=reason)
        msg_id = f"{condition}:{trigger}:{idx}"
        return msg_id, text

    def _vision_fields(self, snap) -> dict:
        if not self.consent_webcam or snap is None:
            return {
                "vision_available": False,
                "vision_camera_ok": None,
                "face_detected": None,
                "looking_at_screen": None,
                "gaze_away_sec": None,
                "away_streak_sec": None,
                "brow_down_score": None,
                "mouth_press_score": None,
            }
        return {
            "vision_available": bool(getattr(snap, "model_loaded", False) and snap.camera_ok),
            "vision_camera_ok": snap.camera_ok,
            "face_detected": snap.face_detected,
            "looking_at_screen": snap.looking_at_screen,
            "gaze_away_sec": snap.gaze_away_sec,
            "away_streak_sec": getattr(snap, "away_streak_sec", None),
            "brow_down_score": getattr(snap, "brow_down_score", None),
            "mouth_press_score": getattr(snap, "mouth_press_score", None),
        }

    def log(self, event: str, vision_snap=None, **payload) -> None:
        task = self.current_task()
        record = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "t_session_ms": int((time.monotonic() - self.session_started_mono) * 1000),
            "participant_id": self.participant_id,
            "session_id": self.session_id,
            "expertise_group": self.expertise_group,
            "condition_order": self.condition_order,
            "task_set_order": self.task_set_order,
            "block": self.block_idx + 1 if self.block_idx >= 0 else 0,
            "condition": self.active_condition,
            "task_id": task.task_id if task else None,
            "task_set": self.active_task_set or None,
            "trial_index": self.trial_index,
            "struggle_severity": self.behavior.active_severity,
            "event": event,
            **self._vision_fields(vision_snap),
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class SessionManager:
    """In-memory registry of active sessions created by /admin."""

    def __init__(self, cfg: dict, config_hash: str, git_commit: str) -> None:
        self.cfg = cfg
        self.config_hash = config_hash
        self.git_commit = git_commit
        self.counter = AssignmentCounter()
        self.sessions: dict[str, SessionState] = {}

    def create_session(
        self,
        participant_id: str,
        expertise_group: str = "auto",
        demo_mode: bool = False,
    ) -> SessionState:
        sid = uuid.uuid4().hex[:10]
        if demo_mode:
            sess = SessionState(
                session_id=sid,
                participant_id=participant_id or "DEMO",
                cfg=self.cfg,
                config_hash=self.config_hash,
                git_commit=self.git_commit,
                expertise_group="demo",
                demo_mode=True,
            )
            self.sessions[sid] = sess
            return sess

        override = expertise_group in {"novice", "intermediate"}
        cond_order: list[str] = []
        set_order: list[str] = []
        if override:
            cond_order, set_order = self.counter.next_schedule(self.cfg, participant_id, expertise_group)
        sess = SessionState(
            session_id=sid,
            participant_id=participant_id,
            cfg=self.cfg,
            config_hash=self.config_hash,
            git_commit=self.git_commit,
            expertise_group=expertise_group if override else "pending",
            expertise_override=override,
            condition_order=cond_order,
            task_set_order=set_order,
            demo_mode=False,
        )
        self.sessions[sid] = sess
        return sess

    def get(self, session_id: str | None) -> SessionState | None:
        if not session_id:
            return None
        return self.sessions.get(session_id)
