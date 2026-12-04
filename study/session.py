"""Per-participant study session state, counterbalancing, message selection, and JSONL telemetry.

Surveys (consent, pre-test, post-block ratings, final ranking) are handled externally via
Google Forms so the web app stays focused on the C Debugging Workspace and behavioral telemetry.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import urllib.parse
import uuid
import yaml

from c_core.tasks import TASKS, CTask
from modalities.behavior import BehaviorMonitor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ASSIGNMENTS_PATH = DATA_DIR / "assignments.json"

CONDITION_DEBRIEF_LABELS = {
    "control": "Neutral Control — brief factual text hints only (no voice, no emotional language, no UI changes)",
    "verbal": "Verbal Sympathy — explicit spoken & written empathic encouragement with escalating clues",
    "implicit": "Implicit Readability Adaptation — completely silent; line highlighting, inline error tooltip, simplified diff, and focus mode",
}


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


def format_google_form_url(cfg: dict, kind: str, participant_id: str, block: int = 0) -> str:
    template = (cfg.get("google_forms", {}).get(kind) or "").strip()
    if not template:
        return ""
    return (
        template
        .replace("{participant_id}", urllib.parse.quote(participant_id))
        .replace("{block}", str(block))
    )


def compute_schedule(cfg: dict, group_count: int) -> tuple[list[str], list[str]]:
    """Assign counterbalanced condition order & Latin-square task set order (18 unique pairs)."""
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
    """Isolated state for one participant or direct workspace session."""

    session_id: str
    participant_id: str
    cfg: dict
    config_hash: str
    git_commit: str
    expertise_group: str = "novice"          # 'novice', 'intermediate', or 'demo'
    condition_order: list[str] = field(default_factory=list)
    task_set_order: list[str] = field(default_factory=list)
    demo_mode: bool = False                  # True = direct workspace (task & condition selectable)
    demo_condition: str = "verbal"           # Default directly to Verbal Sympathy for instant testing!
    demo_task_id: str = "A1_array_sum"
    show_sensors_panel: bool = True

    # Blinded study flow (no in-app questionnaires — Google Forms used between blocks):
    # practice -> task (Block 1 T1, T2) -> block_break -> task (Block 2) -> block_break
    #          -> task (Block 3) -> block_break -> debrief
    stage: str = "practice"
    block_idx: int = -1                      # -1 = practice, 0..2 = study blocks 1..3
    task_in_block: int = 0                   # 0 or 1 within a block
    trial_index: int = 0                     # 0 = practice, 1..6 = study

    # Auto-on multimodal sensors (participant can toggle off anytime) & neural TTS voice
    use_vision: bool = True
    use_audio: bool = True
    client_vision: object | None = None
    client_audio: object | None = None
    tts_enabled: bool = True                 # Natural neural female voice in Verbal Sympathy mode
    tts_voice: str = "en-US-AvaNeural"

    # Active task runtime state (persists across refreshes)
    current_code: str = ""
    task_started_mono: float = 0.0
    task_runs: int = 0
    task_solved: bool = False
    task_timed_out: bool = False
    task_skipped: bool = False
    task_logged_start: bool = False
    task_first_compile_pass_sec: float | None = None
    task_compile_errors: int = 0
    task_logic_mismatches: int = 0
    task_runtime_errors: int = 0
    task_timeouts: int = 0
    task_max_fail_streak: int = 0
    task_max_clue_level: int = 0
    task_undos: int = 0
    task_redos: int = 0
    task_chars_inserted: int = 0
    task_chars_deleted: int = 0
    task_code_resets: int = 0
    task_voice_toggles: int = 0
    task_voice_replays: int = 0
    task_dismisses: int = 0
    task_trigger_counts: dict[str, int] = field(default_factory=dict)
    last_run_result: dict | None = None
    last_explanation: object | None = None
    last_intervention_mono: float | None = None
    last_intervention_id: str | None = None
    chat_history: list[dict] = field(default_factory=list)
    active_adaptation_level: int = 0
    active_highlight_line: int | None = None
    paused: bool = False

    session_started_mono: float = field(default_factory=time.monotonic)
    behavior: BehaviorMonitor = field(init=False)
    log_path: Path = field(init=False)
    _rng: random.Random = field(init=False)
    _last_msg_idx: dict[tuple[str, str], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.behavior = BehaviorMonitor(self.cfg.get("behavior"))
        self.tts_voice = str(self.cfg.get("tts", {}).get("voice", self.tts_voice))
        self._rng = random.Random(f"{self.participant_id}:{self.session_id}")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        safe_pid = "".join(c for c in self.participant_id if c.isalnum() or c in "-_") or "anon"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.log_path = RAW_DIR / f"{safe_pid}_{stamp}_{self.session_id[:6]}.jsonl"
        if self.demo_mode:
            self.stage = "task"
            self.condition_order = ["control", "verbal", "implicit"]
            self.task_set_order = ["A", "B", "C"]
        self.log(
            "session_start",
            app_version="2.1",
            git_commit=self.git_commit,
            config_hash=self.config_hash,
            demo_mode=self.demo_mode,
            use_vision=self.use_vision,
            use_audio=self.use_audio,
        )
        if self.demo_mode:
            self.start_current_task(force=True)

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
        if self.stage == "practice" or self.block_idx < 0:
            return TASKS.get(self.cfg["study"]["practice_task_id"])
        if 0 <= self.block_idx < len(self.task_set_order):
            set_name = self.task_set_order[self.block_idx]
            ids = self.cfg["study"]["task_sets"][set_name]
            if 0 <= self.task_in_block < len(ids):
                return TASKS.get(ids[self.task_in_block])
        return None

    def time_limit_sec(self) -> int:
        if self.demo_mode:
            return 0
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
        self.task_first_compile_pass_sec = None
        self.task_compile_errors = 0
        self.task_logic_mismatches = 0
        self.task_runtime_errors = 0
        self.task_timeouts = 0
        self.task_max_fail_streak = 0
        self.task_max_clue_level = 0
        self.task_undos = 0
        self.task_redos = 0
        self.task_chars_inserted = 0
        self.task_chars_deleted = 0
        self.task_code_resets = 0
        self.task_voice_toggles = 0
        self.task_voice_replays = 0
        self.task_dismisses = 0
        self.task_trigger_counts = {}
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

    def finish_current_task(self, reason: str, vision_snap=None, audio_snap=None) -> None:
        """Close the active task ('solved' | 'timeout' | 'skipped') and advance smoothly."""
        elapsed = round(max(0.0, time.monotonic() - self.task_started_mono), 2)
        if reason == "timeout":
            self.task_timed_out = True
        elif reason == "skipped":
            self.task_skipped = True
        self.log(
            "task_end",
            vision_snap=vision_snap,
            audio_snap=audio_snap,
            end_reason=reason,
            solved=self.task_solved,
            timed_out=self.task_timed_out,
            skipped=self.task_skipped,
            time_on_task_sec=elapsed,
            time_to_first_compile_pass_sec=self.task_first_compile_pass_sec,
            n_runs=self.task_runs,
            n_compile_errors=self.task_compile_errors,
            n_logic_mismatches=self.task_logic_mismatches,
            n_runtime_errors=self.task_runtime_errors,
            n_timeouts=self.task_timeouts,
            max_fail_streak=self.task_max_fail_streak,
            max_clue_level_reached=self.task_max_clue_level,
            n_interventions=self.behavior.interventions_shown,
            error_quotient=self.behavior.task_eq,
            n_undos=self.task_undos,
            n_redos=self.task_redos,
            total_chars_inserted=self.task_chars_inserted,
            total_chars_deleted=self.task_chars_deleted,
            n_code_resets=self.task_code_resets,
            paste_count=self.behavior.paste_count,
            blur_count=self.behavior.blur_count,
            muted=self.behavior.muted,
            voice_enabled_at_end=self.tts_enabled,
            n_voice_toggles=self.task_voice_toggles,
            n_voice_replays=self.task_voice_replays,
            n_dismisses=self.task_dismisses,
            trigger_counts=dict(self.task_trigger_counts),
            final_code=self.current_code,
        )
        self.task_logged_start = False
        if self.demo_mode:
            return

        if self.block_idx < 0:
            # Practice finished -> straight into Block 1 Task 1
            self.block_idx = 0
            self.task_in_block = 0
            self.trial_index = 1
            self.behavior.reset_block()
            self.stage = "task"
            self.start_current_task(force=True)
            return

        set_name = self.task_set_order[self.block_idx]
        tasks_in_this_block = self.cfg["study"]["task_sets"][set_name]
        if self.task_in_block + 1 < len(tasks_in_this_block):
            self.task_in_block += 1
            self.trial_index += 1
            self.stage = "task"
            self.start_current_task(force=True)
        else:
            # Block finished -> Google Form checkpoint
            self.stage = "block_break"

    def continue_after_block_break(self, vision_snap=None, audio_snap=None) -> None:
        self.log("block_break_completed", vision_snap=vision_snap, audio_snap=audio_snap)
        if self.block_idx + 1 < len(self.condition_order):
            self.block_idx += 1
            self.task_in_block = 0
            self.trial_index += 1
            self.behavior.reset_block()
            self.stage = "task"
            self.start_current_task(force=True)
        else:
            self.log("session_end", vision_snap=vision_snap, audio_snap=audio_snap)
            self.stage = "debrief"

    def pick_message(
        self,
        condition: str,
        trigger: str,
        short_reason: str,
        target_line: int | None,
        clue: str = "",
        deep_clue: str = "",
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
        clue_txt = clue.strip() if clue else "Compare your logic carefully with the sample input and output."
        deep_txt = deep_clue.strip() if deep_clue else clue_txt
        text = variants[idx].format(
            line_hint=line_hint, short_reason=reason, clue=clue_txt, deep_clue=deep_txt
        )
        msg_id = f"{condition}:{trigger}:{idx}"
        return msg_id, text

    def _sensor_fields(self, vision_snap, audio_snap) -> dict:
        if not self.use_vision or vision_snap is None:
            v = {
                "vision_available": False,
                "vision_camera_ok": None,
                "face_detected": None,
                "looking_at_screen": None,
                "head_yaw": None,
                "head_pitch": None,
                "gaze_away_sec": None,
                "current_gaze_away_sec": None,
                "longest_gaze_away_sec": None,
                "gaze_away_streak_count": None,
                "brow_down_score": None,
                "mouth_press_score": None,
                "facial_frustration_sec": None,
                "facial_frustrated": None,
            }
        else:
            v = {
                "vision_available": bool(getattr(vision_snap, "model_loaded", False) and vision_snap.camera_ok),
                "vision_camera_ok": vision_snap.camera_ok,
                "face_detected": vision_snap.face_detected,
                "looking_at_screen": vision_snap.looking_at_screen,
                "head_yaw": getattr(vision_snap, "head_yaw", None),
                "head_pitch": getattr(vision_snap, "head_pitch", None),
                "gaze_away_sec": vision_snap.gaze_away_sec,
                "current_gaze_away_sec": getattr(vision_snap, "current_gaze_away_sec", None),
                "longest_gaze_away_sec": getattr(vision_snap, "longest_gaze_away_sec", None),
                "gaze_away_streak_count": getattr(vision_snap, "gaze_away_streak_count", None),
                "brow_down_score": getattr(vision_snap, "brow_down_score", None),
                "mouth_press_score": getattr(vision_snap, "mouth_press_score", None),
                "facial_frustration_sec": getattr(vision_snap, "facial_frustration_sec", None),
                "facial_frustrated": getattr(vision_snap, "facial_frustrated", None),
            }

        if not self.use_audio or audio_snap is None:
            a = {
                "audio_available": False,
                "audio_speaking": None,
                "audio_rms_level": None,
                "audio_noise_floor_rms": None,
                "audio_zcr": None,
                "audio_speech_sec": None,
                "audio_silence_sec": None,
                "audio_vocal_burst": None,
                "audio_vocal_burst_count": None,
            }
        else:
            a = {
                "audio_available": bool(audio_snap.mic_ok),
                "audio_speaking": audio_snap.speaking if audio_snap.mic_ok else None,
                "audio_rms_level": audio_snap.rms_level if audio_snap.mic_ok else None,
                "audio_noise_floor_rms": getattr(audio_snap, "noise_floor_rms", None) if audio_snap.mic_ok else None,
                "audio_zcr": getattr(audio_snap, "zcr", None) if audio_snap.mic_ok else None,
                "audio_speech_sec": audio_snap.speech_sec if audio_snap.mic_ok else None,
                "audio_silence_sec": audio_snap.silence_sec if audio_snap.mic_ok else None,
                "audio_vocal_burst": getattr(audio_snap, "vocal_frustration_burst", None) if audio_snap.mic_ok else None,
                "audio_vocal_burst_count": getattr(audio_snap, "vocal_burst_count", None) if audio_snap.mic_ok else None,
            }
        return {**v, **a}

    def log(self, event: str, vision_snap=None, audio_snap=None, **payload) -> None:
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
            **self._sensor_fields(vision_snap, audio_snap),
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class SessionManager:
    """In-memory registry of active participant and workspace sessions."""

    def __init__(self, cfg: dict, config_hash: str, git_commit: str) -> None:
        self.cfg = cfg
        self.config_hash = config_hash
        self.git_commit = git_commit
        self.counter = AssignmentCounter()
        self.sessions: dict[str, SessionState] = {}

    def create_session(
        self,
        participant_id: str,
        expertise_group: str = "novice",
        demo_mode: bool = False,
        use_vision: bool = True,
        use_audio: bool = True,
        show_sensors_panel: bool | None = None,
        skip_practice: bool = False,
        condition_order_override: list[str] | None = None,
    ) -> SessionState:
        sid = uuid.uuid4().hex[:10]
        if demo_mode:
            sess = SessionState(
                session_id=sid,
                participant_id=participant_id or "WORKSPACE",
                cfg=self.cfg,
                config_hash=self.config_hash,
                git_commit=self.git_commit,
                expertise_group="demo",
                demo_mode=True,
                use_vision=use_vision,
                use_audio=use_audio,
                show_sensors_panel=True if show_sensors_panel is None else show_sensors_panel,
            )
            self.sessions[sid] = sess
            return sess

        exp = "intermediate" if expertise_group == "intermediate" else "novice"
        if condition_order_override:
            cond_order = list(condition_order_override)
            set_order = ["A", "B", "C"]
        else:
            cond_order, set_order = self.counter.next_schedule(self.cfg, participant_id, exp)
        sess = SessionState(
            session_id=sid,
            participant_id=participant_id,
            cfg=self.cfg,
            config_hash=self.config_hash,
            git_commit=self.git_commit,
            expertise_group=exp,
            condition_order=cond_order,
            task_set_order=set_order,
            demo_mode=False,
            use_vision=use_vision,
            use_audio=use_audio,
            show_sensors_panel=False if show_sensors_panel is None else show_sensors_panel,
            stage="task" if skip_practice else "practice",
            block_idx=0 if skip_practice else -1,
            trial_index=1 if skip_practice else 0,
        )
        self.sessions[sid] = sess
        return sess

    def get(self, session_id: str | None) -> SessionState | None:
        if not session_id:
            return None
        return self.sessions.get(session_id)

    def delete_session(self, session_id: str, delete_log: bool = False) -> bool:
        sess = self.sessions.pop(session_id, None)
        if sess is None:
            return False
        if delete_log:
            try:
                if sess.log_path.exists():
                    sess.log_path.unlink()
            except OSError:
                pass
        else:
            sess.log("session_removed_by_admin")
        return True

    def clear_all_results(
        self,
        clear_active_sessions: bool = True,
        raw_dir: Path = RAW_DIR,
        processed_dir: Path | None = None,
    ) -> dict[str, int]:
        """Wipe saved JSONL logs, processed outputs, counterbalancing counts, and optionally active sessions."""
        proc_dir = processed_dir if processed_dir is not None else (DATA_DIR / "processed")
        removed_raw = 0
        if raw_dir.exists():
            for f in raw_dir.glob("*.jsonl"):
                try:
                    f.unlink()
                    removed_raw += 1
                except OSError:
                    pass
        removed_proc = 0
        if proc_dir.exists():
            for child in list(proc_dir.iterdir()):
                try:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink()
                    removed_proc += 1
                except OSError:
                    pass
        if self.counter.path.exists():
            try:
                self.counter.path.unlink()
            except OSError:
                pass
        removed_sessions = 0
        if clear_active_sessions:
            removed_sessions = len(self.sessions)
            self.sessions.clear()
        return {
            "raw_files": removed_raw,
            "processed_items": removed_proc,
            "sessions": removed_sessions,
        }
