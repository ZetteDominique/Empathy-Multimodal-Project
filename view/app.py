"""NiceGUI C Debugging Workspace: direct workbench, blinded study sessions, neural female TTS,
live Vision+Audio sensors with frustration cues, inline Monaco adaptations, and /admin console.
"""
import asyncio
import json
import os
from pathlib import Path
import time
from nicegui import app, run, ui

from analysis.analyze import build_tables, load_jsonl_files
from c_core.c_runner import compile_and_test
from c_core.gcc_explainer import explain_result
from c_core.tasks import TASKS
from modalities.audio_tracker import AudioSnapshot, AudioTracker
from modalities.behavior import StruggleDecision
from modalities.tts_engine import FEMALE_VOICES, synthesize_to_url
from modalities.vision_tracker import VisionSnapshot, VisionTracker
from study.session import (
    CONDITION_DEBRIEF_LABELS,
    RAW_DIR,
    SessionManager,
    SessionState,
    format_google_form_url,
    get_admin_key,
    get_git_commit,
    load_config,
)
from view.adaptations import build_diff_html, compute_adaptation
from view.editor import MonacoEditor, register_monaco_assets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FACE_MODEL_PATH = PROJECT_ROOT / "assets" / "face_landmarker.task"

CFG, CONFIG_HASH = load_config()
GIT_COMMIT = get_git_commit()
MANAGER = SessionManager(CFG, CONFIG_HASH, GIT_COMMIT)

vision_cfg = CFG.get("vision", {})
VISION_TRACKER = VisionTracker(
    camera_index=int(vision_cfg.get("camera_index", 0)),
    poll_interval_sec=float(vision_cfg.get("poll_interval_sec", 0.25)),
    model_path=FACE_MODEL_PATH if FACE_MODEL_PATH.exists() else None,
    enable_blendshapes=bool(vision_cfg.get("enable_blendshapes", True)),
    min_away_streak_sec=float(vision_cfg.get("min_away_streak_sec", 1.5)),
    brow_frustration_threshold=float(vision_cfg.get("brow_frustration_threshold", 0.42)),
    brow_frustration_sec=float(vision_cfg.get("brow_frustration_sec", 2.5)),
)

audio_cfg = CFG.get("audio", {})
AUDIO_TRACKER = AudioTracker(
    sample_rate=int(audio_cfg.get("sample_rate", 16000)),
    block_duration_sec=float(audio_cfg.get("block_duration_sec", 0.12)),
    speech_rms_threshold=float(audio_cfg.get("speech_rms_threshold", 0.006)),
    burst_ratio=float(audio_cfg.get("burst_ratio", 8.0)),
    exclamation_rms_min=float(audio_cfg.get("exclamation_rms_min", 0.032)),
    sigh_rms_min=float(audio_cfg.get("sigh_rms_min", 0.0045)),
    sigh_rms_max=float(audio_cfg.get("sigh_rms_max", 0.025)),
    sigh_zcr_min=float(audio_cfg.get("sigh_zcr_min", 0.14)),
)


def _format_mmss(sec: int) -> str:
    m, s = divmod(max(0, int(sec)), 60)
    return f"{m:02d}:{s:02d}"


def _vision_snap_from_dict(d: dict | None) -> VisionSnapshot | None:
    if not isinstance(d, dict):
        return None
    return VisionSnapshot(
        camera_ok=bool(d.get("camera_ok", False)),
        model_loaded=bool(d.get("model_loaded", False)),
        face_detected=d.get("face_detected"),
        looking_at_screen=d.get("looking_at_screen"),
        head_yaw=d.get("head_yaw"),
        head_pitch=d.get("head_pitch"),
        gaze_away_sec=d.get("gaze_away_sec"),
        current_gaze_away_sec=d.get("current_gaze_away_sec"),
        longest_gaze_away_sec=d.get("longest_gaze_away_sec"),
        gaze_away_streak_count=d.get("gaze_away_streak_count"),
        brow_down_score=d.get("brow_down_score"),
        mouth_press_score=d.get("mouth_press_score"),
        facial_frustration_sec=float(d.get("facial_frustration_sec") or 0.0),
        facial_frustrated=bool(d.get("facial_frustrated", False)),
        calibrated=bool(d.get("calibrated", False)),
        updated_at=time.monotonic(),
        error=str(d.get("error") or ""),
    )


def _audio_snap_from_dict(d: dict | None) -> AudioSnapshot | None:
    if not isinstance(d, dict):
        return None
    return AudioSnapshot(
        mic_ok=bool(d.get("mic_ok", False)),
        speaking=bool(d.get("speaking", False)),
        rms_level=float(d.get("rms_level") or 0.0),
        peak_level=float(d.get("peak_level") or 0.0),
        noise_floor_rms=float(d.get("noise_floor_rms") or 0.002),
        zcr=float(d.get("zcr") or 0.0),
        speech_sec=float(d.get("speech_sec") or 0.0),
        silence_sec=float(d.get("silence_sec") or 0.0),
        vocal_frustration_burst=bool(d.get("vocal_frustration_burst", False)),
        last_burst_kind=str(d.get("last_burst_kind") or ""),
        vocal_burst_count=int(d.get("vocal_burst_count") or 0),
        updated_at=time.monotonic(),
        error=str(d.get("error") or ""),
    )


def _vision_snap_for(session: SessionState):
    if not session.use_vision:
        return None
    if isinstance(session.client_vision, VisionSnapshot):
        return session.client_vision
    return VisionSnapshot(error="Starting browser camera...")


def _audio_snap_for(session: SessionState):
    if not session.use_audio:
        return None
    if isinstance(session.client_audio, AudioSnapshot):
        return session.client_audio
    return AudioSnapshot(error="Starting browser mic...")


def _tts_stop() -> None:
    ui.run_javascript("window.EmpathyTTS && window.EmpathyTTS.stop();")


def _sensors_stop_all() -> None:
    ui.run_javascript("window.EmpathySensors && window.EmpathySensors.stopAll();")


def _sensor_js_configs() -> tuple[dict, dict]:
    v_cfg = {
        "pollIntervalMs": int(round(float(vision_cfg.get("poll_interval_sec", 0.25)) * 1000)),
        "minAwayStreakSec": float(vision_cfg.get("min_away_streak_sec", 1.5)),
        "browFrustrationThreshold": float(vision_cfg.get("brow_frustration_threshold", 0.42)),
        "browFrustrationSec": float(vision_cfg.get("brow_frustration_sec", 2.5)),
    }
    a_cfg = {
        "blockDurationMs": int(round(float(audio_cfg.get("block_duration_sec", 0.12)) * 1000)),
        "speechRmsThreshold": float(audio_cfg.get("speech_rms_threshold", 0.006)),
        "burstRatio": float(audio_cfg.get("burst_ratio", 8.0)),
        "exclamationRmsMin": float(audio_cfg.get("exclamation_rms_min", 0.032)),
        "sighRmsMin": float(audio_cfg.get("sigh_rms_min", 0.0045)),
        "sighRmsMax": float(audio_cfg.get("sigh_rms_max", 0.025)),
        "sighZcrMin": float(audio_cfg.get("sigh_zcr_min", 0.14)),
    }
    return v_cfg, a_cfg


def _schedule_female_voice(
    session: SessionState, text: str, avatar_id: str | None, client=None
) -> None:
    """Synthesize natural female neural voice (edge-tts, cached offline) and play it on the client."""
    target_client = client if client is not None else ui.context.client
    voice = session.tts_voice
    rate = str(CFG.get("tts", {}).get("rate", "+0%"))

    async def _run() -> None:
        url = await synthesize_to_url(text, voice=voice, rate=rate)
        if session.behavior.muted or not session.tts_enabled:
            return
        if target_client is None or getattr(target_client, "is_deleted", False):
            return
        try:
            target_client.run_javascript(
                f"window.EmpathyTTS && window.EmpathyTTS.playUrl("
                f"{json.dumps(url)}, {json.dumps(text)}, {json.dumps(avatar_id)});"
            )
        except Exception as exc:
            print(f"[TTS] run_javascript failed: {exc}", flush=True)

    asyncio.create_task(_run())


def _sync_hardware(session: SessionState) -> None:
    if session.use_vision and not VISION_TRACKER.running:
        VISION_TRACKER.start()
    if session.use_audio and not AUDIO_TRACKER.running:
        AUDIO_TRACKER.start()


# ---------------------------------------------------------------------------
# Blinded Study Checkpoints (External Google Forms — no in-app surveys)
# ---------------------------------------------------------------------------

def _open_switch_session_dialog(current_session: SessionState | None) -> None:
    """Allow switching to another session code or returning to the Direct / Demo Workspace."""
    with ui.dialog() as dlg, ui.card().classes("p-5 w-full max-w-md gap-3"):
        ui.label("Switch Session").classes("text-lg font-bold text-slate-800")
        if current_session is not None:
            mode_txt = "Direct / Demo Workspace" if current_session.demo_mode else f"Participant {current_session.participant_id}"
            ui.label(f"Current: {mode_txt} ({current_session.session_id})").classes("text-xs font-mono text-slate-500")

        code_in = ui.input("Enter Session Code (from /admin)").classes("w-full").props("outlined dense")

        def join_code() -> None:
            sid = (code_in.value or "").strip()
            if not sid or MANAGER.get(sid) is None:
                ui.notify("Session code not found. Create one in /admin first.", type="negative")
                return
            _tts_stop()
            app.storage.user["session_id"] = sid
            dlg.close()
            ui.navigate.to(f"/?sid={sid}")

        def go_direct() -> None:
            _tts_stop()
            app.storage.user.pop("session_id", None)
            dlg.close()
            ui.navigate.to("/?demo=1")

        with ui.row().classes("w-full justify-between items-center gap-2 mt-1 flex-wrap"):
            ui.button("Join Session Code", on_click=join_code, color="primary").props("dense")
            ui.button("Direct / Demo Workspace", on_click=go_direct, color="secondary").props("outline dense")

        ui.separator().classes("my-1")
        with ui.row().classes("w-full justify-between items-center text-xs flex-wrap gap-2"):
            with ui.row().classes("gap-3 items-center"):
                ui.link("Dashboard (/)", "/").classes("text-slate-600 underline")
                ui.link("Researcher Console (/admin)", "/admin").classes("text-indigo-600 underline")
            ui.button("Close", on_click=dlg.close).props("flat dense size=sm color=grey")
    dlg.open()


def _render_dashboard() -> None:
    """Landing dashboard on '/': choose Participant, Researcher / Admin, or Live Demo."""
    _sensors_stop_all()
    saved_sid = app.storage.user.get("session_id")
    resumable = MANAGER.get(saved_sid)
    if resumable is not None and (resumable.demo_mode or resumable.stage == "debrief"):
        resumable = None

    with ui.column().classes("w-full max-w-4xl my-12 px-4 gap-6 items-center"):
        # Header
        with ui.column().classes("items-center text-center gap-1"):
            ui.label("EMPATHY Study Platform").classes("text-3xl font-bold text-slate-900")
            ui.label(
                "C Debugging Workspace · Verbal Sympathy vs. Implicit Readability Adaptation (DLSU)"
            ).classes("text-sm text-slate-500")

        # Two role cards: Participant vs. Researcher / Admin
        with ui.row().classes("w-full gap-5 items-stretch flex-col md:flex-row"):
            # Participant Card
            with ui.card().classes("flex-1 p-6 border border-slate-200 shadow-md rounded-xl bg-white justify-between gap-4"):
                with ui.column().classes("w-full gap-2"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("person", size="sm", color="primary")
                        ui.label("Enter as Participant").classes("text-lg font-bold text-slate-800")
                    ui.label(
                        "Enter the Session Code given by the researcher to start your debugging session."
                    ).classes("text-sm text-slate-600")

                    code_in = ui.input(label="Session Code (e.g. a1b2c3d4e5)").classes("w-full mt-2").props("outlined dense")

                    def enter_participant() -> None:
                        sid = (code_in.value or "").strip()
                        if not sid or MANAGER.get(sid) is None:
                            ui.notify("Session code not found. Ask the researcher for your code.", type="negative")
                            return
                        app.storage.user["session_id"] = sid
                        ui.navigate.to(f"/?sid={sid}")

                    code_in.on("keydown.enter", lambda _: enter_participant())
                    ui.button("Start Participant Session", on_click=enter_participant, color="primary").classes("w-full mt-1")

                if resumable is not None:
                    with ui.row().classes("w-full items-center justify-between bg-blue-50 border border-blue-200 rounded-lg p-2.5"):
                        ui.label(f"Active session: {resumable.participant_id}").classes("text-xs font-mono text-blue-900")
                        ui.button(
                            "Resume →",
                            on_click=lambda s=resumable.session_id: ui.navigate.to(f"/?sid={s}"),
                            color="primary",
                        ).props("flat dense size=sm")

            # Researcher / Admin Card
            with ui.card().classes("flex-1 p-6 border border-slate-200 shadow-md rounded-xl bg-white justify-between gap-4"):
                with ui.column().classes("w-full gap-2"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("admin_panel_settings", size="sm", color="secondary")
                        ui.label("Enter as Researcher / Admin").classes("text-lg font-bold text-slate-800")
                    ui.label(
                        "Create counterbalanced participant sessions, monitor progress, export CSVs for analysis, or clear test logs."
                    ).classes("text-sm text-slate-600 leading-relaxed")

                ui.button(
                    "Open Researcher Console",
                    on_click=lambda: ui.navigate.to("/admin"),
                    color="secondary",
                ).props("icon=login").classes("w-full")

        # Secondary Demo / Sandbox launcher (never auto-created on '/')
        with ui.row().classes("w-full items-center justify-center gap-3 text-xs text-slate-500 mt-1"):
            ui.label("Testing or presenting?")
            ui.link("Open Live Demo / Direct Workspace →", "/?demo=1").classes(
                "text-indigo-600 hover:text-indigo-800 font-semibold no-underline"
            )


def _render_block_break(session: SessionState, refresh) -> None:
    _tts_stop()
    block_num = session.block_idx + 1
    form_url = format_google_form_url(CFG, "post_block_url", session.participant_id, block=block_num)
    is_last = (session.block_idx + 1) >= len(session.condition_order)

    with ui.card().classes("w-full max-w-xl my-12 p-6 border border-slate-200 shadow-md rounded-xl bg-white gap-4"):
        ui.label(f"Block {block_num} of 3 Complete!").classes("text-2xl font-bold text-emerald-700")
        with ui.row().classes("gap-3 flex-wrap"):
            ui.label(f"Participant ID: {session.participant_id}").classes(
                "text-xs font-mono px-2.5 py-1 rounded bg-slate-100 text-slate-800 border border-slate-200"
            )
            ui.label(f"Completed: Block {block_num}").classes(
                "text-xs font-mono px-2.5 py-1 rounded bg-slate-100 text-slate-800 border border-slate-200"
            )

        ui.label(
            f"Please complete the Block {block_num} Google Form survey before continuing. "
            "Use the Participant ID and Block number shown above."
        ).classes("text-sm text-slate-600 leading-relaxed")

        if form_url:
            ui.link(f"Open Block {block_num} Google Form ↗", form_url, new_tab=True).classes(
                "inline-block text-sm font-semibold text-white bg-indigo-600 hover:bg-indigo-700 "
                "px-4 py-2 rounded-lg text-center no-underline"
            )

        def proceed() -> None:
            session.client_vision = None
            session.client_audio = None
            ui.run_javascript("window.EmpathySensors && window.EmpathySensors.resetTask();")
            session.continue_after_block_break(_vision_snap_for(session), _audio_snap_for(session))
            refresh()

        btn_label = "Finish Study & View Debrief →" if is_last else f"I Submitted the Form — Start Block {block_num + 1} →"
        with ui.row().classes("w-full items-center justify-between mt-2 flex-wrap gap-2"):
            ui.button(btn_label, on_click=proceed, color="primary")
            ui.button("Switch Session", on_click=lambda: _open_switch_session_dialog(session)).props("flat dense size=sm color=grey")


def _render_debrief(session: SessionState) -> None:
    _tts_stop()
    _sensors_stop_all()
    final_url = format_google_form_url(CFG, "final_survey_url", session.participant_id, block=3)

    with ui.card().classes("w-full max-w-2xl my-10 p-6 border border-slate-200 shadow-md rounded-xl bg-white gap-4"):
        ui.label("Thank You — Study Complete").classes("text-2xl font-bold text-emerald-700")
        ui.label(f"Participant ID: {session.participant_id}  ·  Telemetry saved.").classes("text-xs font-mono text-slate-500")
        ui.label(
            "This study investigates 'When Empathy Annoys': whether explicit verbal sympathy "
            "(spoken & written encouragement during debugging) helps novice C learners while feeling "
            "intrusive to more experienced learners, compared to implicit readability adaptations "
            "(silently highlighting broken lines, simplifying compiler output, and focus dimming)."
        ).classes("text-sm text-slate-700 leading-relaxed")

        ui.label("Conditions You Experienced:").classes("text-sm font-semibold text-slate-800 mt-1")
        with ui.column().classes("w-full gap-1.5 bg-slate-50 p-3 rounded border border-slate-200"):
            for i, cond in enumerate(session.condition_order, start=1):
                ui.label(f"Block {i}: {CONDITION_DEBRIEF_LABELS.get(cond, cond)}").classes("text-sm text-slate-700")

        if final_url:
            ui.link("Open Final Ranking Google Form ↗", final_url, new_tab=True).classes(
                "inline-block text-sm font-semibold text-white bg-indigo-600 hover:bg-indigo-700 "
                "px-4 py-2 rounded-lg text-center no-underline w-fit"
            )

        ui.label(
            "Your behavioral telemetry is saved under your pseudonymous Participant ID only. "
            "No camera video or microphone audio was recorded."
        ).classes("text-xs text-slate-500 mt-2")

        with ui.row().classes("w-full justify-between items-center mt-2 flex-wrap gap-2"):
            ui.button("Switch Session", on_click=lambda: _open_switch_session_dialog(session)).props("outline size=sm")
            ui.link("Researcher Console (/admin)", "/admin").classes("text-xs text-indigo-600 underline")


# ---------------------------------------------------------------------------
# Main Coding Workspace (Direct / Demo Workbench AND Blinded Study Blocks)
# ---------------------------------------------------------------------------

def _render_workspace(session: SessionState, refresh, timers: list) -> None:
    was_started = session.task_logged_start
    session.start_current_task(force=False)
    if not was_started:
        session.client_vision = None
        session.client_audio = None
        session.behavior._seen_vocal_bursts = 0
    elif isinstance(session.client_audio, AudioSnapshot):
        session.behavior._seen_vocal_bursts = int(session.client_audio.vocal_burst_count or 0)
    task = session.current_task()
    if task is None:
        ui.label("No task configured.").classes("text-rose-600 p-6")
        return

    cond = session.active_condition  # 'none' (practice), 'control', 'verbal', or 'implicit'
    is_practice = (not session.demo_mode) and (session.stage == "practice" or session.block_idx < 0)
    assistant_name = CFG.get("app", {}).get("assistant_name", "Debbie")
    client_tag = f"ed_{session.session_id}_{int(time.time() * 1000) % 100000}"
    sensor_evt = f"cs_{client_tag}"
    avatar_id = f"av_{client_tag}"
    page_client = ui.context.client

    def on_client_sensors(e) -> None:
        raw = e.args[0] if (isinstance(e.args, list) and e.args) else e.args
        if not isinstance(raw, dict):
            return
        if session.use_vision and raw.get("vision") is not None:
            session.client_vision = _vision_snap_from_dict(raw.get("vision"))
        elif not session.use_vision:
            session.client_vision = None
        if session.use_audio and raw.get("audio") is not None:
            session.client_audio = _audio_snap_from_dict(raw.get("audio"))
        elif not session.use_audio:
            session.client_audio = None

    ui.on(sensor_evt, on_client_sensors)

    v_js_cfg, a_js_cfg = _sensor_js_configs()

    def _boot_client_sensors() -> None:
        payload = json.dumps({
            "eventName": sensor_evt,
            "useVision": bool(session.use_vision),
            "useAudio": bool(session.use_audio),
            "visionCfg": v_js_cfg,
            "audioCfg": a_js_cfg,
        })
        reset_call = "window.EmpathySensors.resetTask();" if not was_started else ""
        page_client.run_javascript(
            f"if (window.EmpathySensors) {{ window.EmpathySensors.configure({payload}); {reset_call} }}"
        )

    ui.timer(0.12, _boot_client_sensors, once=True)

    refs: dict = {
        "editor": None,
        "focus_chrome": [],
        "right_col": None,
        "output_box": None,
        "chat_box": None,
        "focus_banner": None,
        "embed_banner": None,
        "struggle_lbl": None,
        "cam_switch": None,
        "mic_switch": None,
        "last_trigger_name": "none",
        "awaiting_recovery": False,
        "tts_mute_mic_until": 0.0,
        "last_sensor_sample_at": 0.0,
    }

    def speak_and_guard_mic(text: str) -> None:
        # Suppress vocal burst self-triggering while Debbie speaks through laptop speakers
        est_sec = max(3.0, min(12.0, len(text) / 13.0 + 1.2))
        refs["tts_mute_mic_until"] = time.monotonic() + est_sec
        _schedule_female_voice(session, text, avatar_id, client=page_client)

    def maybe_log_recovery(action: str) -> None:
        """Log time-to-first-action (edit/run) right after an intervention (objective annoyance/recovery DV)."""
        if refs["awaiting_recovery"] and session.last_intervention_mono is not None:
            refs["awaiting_recovery"] = False
            lat_ms = int(max(0.0, (time.monotonic() - session.last_intervention_mono) * 1000))
            session.log(
                "post_intervention_recovery",
                vision_snap=_vision_snap_for(session),
                audio_snap=_audio_snap_for(session),
                action=action,
                recovery_latency_ms=lat_ms,
                last_intervention_id=session.last_intervention_id,
            )

    def refresh_struggle_meter() -> None:
        lbl = refs.get("struggle_lbl")
        if lbl is None:
            return
        bm = session.behavior
        lbl.set_text(
            f"Severity: L{bm.active_severity} / 3\n"
            f"Fail Streak: {bm.fail_streak} (same err: {bm.same_error_streak})\n"
            f"Jadud EQ: {bm.rolling_eq:.2f}\n"
            f"Undos (5s): {len(bm.undo_times)}\n"
            f"Last Trigger: {refs['last_trigger_name']}"
        )

    def apply_focus_mode_chrome(level: int) -> None:
        in_focus = (cond == "implicit") and (level >= 3) and (not session.behavior.muted)
        for el in refs["focus_chrome"]:
            el.set_visibility(not in_focus)
        if refs["right_col"] is not None and cond == "implicit":
            refs["right_col"].set_visibility(not in_focus)
        if refs["focus_banner"] is not None:
            refs["focus_banner"].set_visibility(in_focus)

    def render_output_panel() -> None:
        box = refs["output_box"]
        if box is None:
            return
        box.clear()
        res = session.last_run_result
        exp = session.last_explanation
        with box:
            if res is None:
                ui.label("Ready.").classes("text-sm text-slate-600 font-mono")
                return

            outcome = res["outcome"]
            timing = f"Compile: {res['compile_ms']:.0f}ms"
            if res["compiled"]:
                timing += f" · Run: {res['run_ms']:.0f}ms"
            test_summary = (
                f"{res['tests_passed']}/{res['tests_total']} tests passed"
                if res["tests_total"] > 0
                else ("Ran cleanly" if outcome == "pass" else "Run failed")
            )

            badge_map = {
                "pass": ("PASSED", "bg-emerald-100 text-emerald-800 border-emerald-200"),
                "compile_error": ("COMPILE ERROR", "bg-rose-100 text-rose-800 border-rose-200"),
                "runtime_error": ("RUNTIME ERROR", "bg-rose-100 text-rose-800 border-rose-200"),
                "timeout": ("TIMED OUT", "bg-amber-100 text-amber-800 border-amber-200"),
                "mismatch": ("WRONG OUTPUT", "bg-amber-100 text-amber-800 border-amber-200"),
            }
            tag_txt, tag_cls = badge_map.get(outcome, (outcome.upper(), "bg-slate-100 text-slate-800"))
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-1"):
                ui.label(tag_txt).classes(f"text-xs font-bold px-2.5 py-0.5 rounded border {tag_cls}")
                ui.label(f"{test_summary}  ·  {timing}").classes("text-xs font-mono text-slate-500")

            # Compact test-case status pills (shows sample vs hidden pass/fail without leaking hidden inputs)
            if res["compiled"] and res["tests_total"] > 0:
                ran_by_name = {tc["name"]: tc for tc in res["tests"]}
                with ui.row().classes("w-full gap-1.5 flex-wrap mb-1.5"):
                    for tc_def in task.tests:
                        name = tc_def["name"]
                        ran = ran_by_name.get(name)
                        if ran is None:
                            ui.label(f"• {name}").classes("text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-500")
                        elif ran["passed"]:
                            ui.label(f"✓ {name}").classes("text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200")
                        else:
                            ui.label(f"✗ {name}").classes("text-[11px] font-mono px-2 py-0.5 rounded bg-rose-50 text-rose-700 border border-rose-200")

            # Implicit Readability Adaptation (Severity >= 2): plain-language error + diff (+ logic clue at Sev 3)
            show_simplified = (
                cond == "implicit"
                and session.active_adaptation_level >= 2
                and not session.behavior.muted
                and outcome != "pass"
                and exp is not None
            )
            if show_simplified:
                with ui.column().classes("w-full bg-blue-50 border border-blue-200 rounded-lg p-3 gap-2 mb-2"):
                    line_tag = f"Line {exp.target_line}: " if exp.target_line else ""
                    ui.label(f"{line_tag}{exp.plain}").classes("text-sm font-medium text-blue-950")
                    if session.active_adaptation_level >= 3 and outcome == "mismatch" and task.hint:
                        ui.label(f"Hint: {task.hint}").classes("text-xs font-medium text-indigo-900 bg-indigo-100/80 px-2.5 py-1.5 rounded")
                    failed = res.get("failed_test") or {}
                    if outcome == "mismatch" and failed.get("visible") and failed.get("expected") is not None:
                        ui.html(build_diff_html(failed["expected"], failed.get("actual", "")), sanitize=False).classes("w-full")

            raw_parts: list[str] = []
            if res["compile_output"]:
                heading = "[Compiler Output]" if not res["compiled"] else "[-Wall Warnings]"
                raw_parts.append(f"{heading}\n{res['compile_output']}")
            if res["compiled"] and res["tests"]:
                shown_test = res["failed_test"] or res["tests"][0]
                if shown_test.get("visible"):
                    out_txt = shown_test.get("actual") or "(no output)"
                    raw_parts.append(f"[Program Output (sample)]\n{out_txt}")
                    if outcome == "mismatch" and shown_test.get("expected") is not None:
                        raw_parts.append(f"[Expected Output (sample)]\n{shown_test['expected'].strip()}")
                elif outcome == "mismatch":
                    raw_parts.append("Sample test passed, but one or more hidden test cases failed.")
                elif outcome == "timeout":
                    raw_parts.append("Execution timed out (possible infinite loop).")
                elif outcome == "runtime_error":
                    raw_parts.append(f"Program crashed with exit code {shown_test.get('returncode')}.")
            raw_text = "\n\n".join(raw_parts).strip() or "(no output)"

            if show_simplified:
                with ui.expansion("Show full compiler / raw output").classes("w-full text-xs text-slate-600 border border-slate-200 rounded"):
                    ui.label(raw_text).classes("w-full whitespace-pre-wrap font-mono text-xs text-slate-700 p-2 overflow-x-auto")
            else:
                box_cls = (
                    "w-full whitespace-pre-wrap font-mono text-xs bg-emerald-50 border border-emerald-200 rounded p-3 text-emerald-950 overflow-x-auto"
                    if outcome == "pass"
                    else "w-full whitespace-pre-wrap font-mono text-xs bg-slate-50 border border-slate-200 rounded p-3 text-slate-800 overflow-x-auto"
                )
                ui.label(raw_text).classes(box_cls)

    def render_assistant_panel() -> None:
        box = refs["chat_box"]
        if box is None:
            return
        box.clear()
        with box:
            if session.behavior.muted:
                ui.label(
                    "Assistant is muted. Click 'Unmute Assistant' in the top bar to re-enable."
                ).classes("text-xs text-slate-500 italic")
                return
            visible_msgs = [m for m in session.chat_history if not m.get("dismissed")]
            if not visible_msgs:
                ui.label("Standing by while you debug.").classes("text-xs text-slate-500")
                return
            for idx, msg in enumerate(visible_msgs[-4:]):
                is_latest = idx == len(visible_msgs[-4:]) - 1
                card_bg = "bg-emerald-50 border-emerald-200" if msg.get("kind") == "congrats" else "bg-slate-50 border-slate-200"
                with ui.card().classes(f"w-full p-3 border shadow-none rounded-lg gap-1 {card_bg}"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(assistant_name).classes("text-xs font-semibold text-slate-700")
                        if is_latest:
                            with ui.row().classes("items-center gap-1"):
                                if cond == "verbal" and session.tts_enabled:
                                    def replay_msg(m=msg) -> None:
                                        session.task_voice_replays += 1
                                        session.log(
                                            "voice_replayed",
                                            vision_snap=_vision_snap_for(session),
                                            audio_snap=_audio_snap_for(session),
                                            message_id=m.get("id"),
                                        )
                                        speak_and_guard_mic(m["text"])

                                    ui.button(
                                        icon="volume_up",
                                        on_click=replay_msg,
                                    ).props("flat dense round size=xs color=primary").tooltip("Replay voice")

                                def dismiss(m=msg) -> None:
                                    _tts_stop()
                                    m["dismissed"] = True
                                    session.task_dismisses += 1
                                    lat_ms = (
                                        int((time.monotonic() - m["shown_mono"]) * 1000)
                                        if m.get("shown_mono")
                                        else None
                                    )
                                    session.log(
                                        "intervention_dismissed",
                                        vision_snap=_vision_snap_for(session),
                                        audio_snap=_audio_snap_for(session),
                                        message_id=m.get("id"),
                                        dismiss_latency_ms=lat_ms,
                                    )
                                    render_assistant_panel()

                                ui.button("Dismiss", on_click=dismiss).props("flat dense size=xs color=grey")
                    ui.label(msg["text"]).classes("text-sm text-slate-800 leading-relaxed")

    def deliver_congrats() -> None:
        """Condition-specific positive feedback when all tests pass."""
        if is_practice or session.behavior.muted or cond not in ("control", "verbal"):
            return
        msg_id, text = session.pick_message(cond, "task_passed", "", None)
        now = time.monotonic()
        session.chat_history.append({
            "id": msg_id,
            "text": text,
            "kind": "congrats",
            "shown_mono": now,
            "dismissed": False,
        })
        spoke_tts = False
        if cond == "verbal" and session.tts_enabled:
            speak_and_guard_mic(text)
            spoke_tts = True
        session.log(
            "congrats_shown",
            vision_snap=_vision_snap_for(session),
            audio_snap=_audio_snap_for(session),
            message_id=msg_id,
            message_text=text,
            spoke_tts=spoke_tts,
        )
        render_assistant_panel()

    def deliver_decision(decision: StruggleDecision, run_result: dict | None = None, explanation=None) -> None:
        if not decision.detected:
            return
        v_snap = _vision_snap_for(session)
        a_snap = _audio_snap_for(session)
        refs["last_trigger_name"] = decision.trigger
        session.log(
            "struggle_detected",
            vision_snap=v_snap,
            audio_snap=a_snap,
            trigger=decision.trigger,
            severity=decision.severity,
            target_line=decision.target_line,
            should_intervene=decision.should_intervene,
            suppressed_reason=decision.suppressed_reason,
            signals=decision.signals,
        )
        refresh_struggle_meter()
        if not decision.should_intervene:
            return

        outcome = compute_adaptation(
            session, decision, run_result, explanation, task_hint=task.hint, task_deep_hint=task.deep_hint
        )
        clue_level_map = {
            "guaranteed_first_error": 1,
            "fail_streak": 2,
            "same_error_stuck": 2,
            "heavy_fail_streak": 3,
            "deep_stuck_clues": 4,
            "vocal_exclamation": 2,
        }
        clue_level = clue_level_map.get(decision.trigger, 0)
        session.task_max_clue_level = max(session.task_max_clue_level, clue_level)
        session.task_trigger_counts[decision.trigger] = session.task_trigger_counts.get(decision.trigger, 0) + 1
        now = time.monotonic()
        session.last_intervention_mono = now
        refs["awaiting_recovery"] = True

        if outcome.condition in ("control", "verbal") and outcome.message_text:
            session.last_intervention_id = outcome.message_id
            session.chat_history.append({
                "id": outcome.message_id,
                "text": outcome.message_text,
                "kind": "struggle",
                "shown_mono": now,
                "dismissed": False,
            })
            spoke_tts = False
            if outcome.condition == "verbal" and session.tts_enabled and not session.behavior.muted:
                speak_and_guard_mic(outcome.message_text)
                spoke_tts = True
            session.log(
                "intervention_shown",
                vision_snap=v_snap,
                audio_snap=a_snap,
                trigger=outcome.trigger,
                severity=outcome.severity,
                clue_level=clue_level,
                target_line=outcome.target_line,
                message_id=outcome.message_id,
                message_text=outcome.message_text,
                spoke_tts=spoke_tts,
                tts_voice=session.tts_voice if spoke_tts else None,
                adaptation_level=0,
            )
            render_assistant_panel()
        elif outcome.condition == "implicit":
            _tts_stop()
            session.active_adaptation_level = outcome.adaptation_level
            session.active_highlight_line = outcome.target_line
            session.last_intervention_id = f"implicit:L{outcome.adaptation_level}"
            marker_text = outcome.clue_text if outcome.adaptation_level >= 3 else (
                explanation.plain if (explanation and outcome.adaptation_level >= 2) else None
            )
            if refs["editor"] is not None:
                refs["editor"].apply_adaptation(outcome.adaptation_level, outcome.target_line, marker_text)
            apply_focus_mode_chrome(outcome.adaptation_level)
            render_output_panel()
            session.log(
                "intervention_shown",
                vision_snap=v_snap,
                audio_snap=a_snap,
                trigger=outcome.trigger,
                severity=outcome.severity,
                clue_level=clue_level,
                target_line=outcome.target_line,
                message_id=None,
                spoke_tts=False,
                adaptation_level=outcome.adaptation_level,
            )

    def clear_implicit_ui(log_event_name: str | None = None) -> None:
        session.active_adaptation_level = 0
        session.active_highlight_line = None
        if refs["editor"] is not None:
            refs["editor"].apply_adaptation(0, None, None)
        apply_focus_mode_chrome(0)
        render_output_panel()
        refresh_struggle_meter()
        if log_event_name:
            session.log(log_event_name, vision_snap=_vision_snap_for(session), audio_snap=_audio_snap_for(session))

    async def handle_run(code_override: str | None = None) -> None:
        if session.paused:
            ui.notify("Session is paused by the researcher.", type="warning")
            return
        maybe_log_recovery("run")
        if refs["editor"] is not None and code_override is None:
            code = await refs["editor"].get_code()
        else:
            code = code_override if code_override is not None else session.current_code
        session.current_code = code

        run_btn.disable()
        try:
            result = await run.io_bound(compile_and_test, code, list(task.tests))
        finally:
            run_btn.enable()

        now = time.monotonic()
        session.task_runs += 1
        if result["compiled"] and session.task_first_compile_pass_sec is None:
            session.task_first_compile_pass_sec = round(max(0.0, now - session.task_started_mono), 2)
        if result["outcome"] == "compile_error":
            session.task_compile_errors += 1
        elif result["outcome"] == "mismatch":
            session.task_logic_mismatches += 1
        elif result["outcome"] == "runtime_error":
            session.task_runtime_errors += 1
        elif result["outcome"] == "timeout":
            session.task_timeouts += 1
        session.last_run_result = result
        explanation = explain_result(result, code, task.focus_line)
        session.last_explanation = explanation
        error_type = explanation.error_type if explanation else None
        target_line = explanation.target_line if explanation else (result.get("error_line") or task.focus_line)

        decision = session.behavior.record_run(
            now=now,
            outcome=result["outcome"],
            compiled=result["compiled"],
            error_type=error_type,
            target_line=target_line,
        )
        session.task_max_fail_streak = max(session.task_max_fail_streak, session.behavior.fail_streak)
        session.log(
            "run",
            vision_snap=_vision_snap_for(session),
            audio_snap=_audio_snap_for(session),
            run_index=session.task_runs,
            outcome=result["outcome"],
            compiled=result["compiled"],
            error_line=result["error_line"],
            warning_line=result["warning_line"],
            target_line=target_line,
            error_type=error_type,
            tests_passed=result["tests_passed"],
            tests_total=result["tests_total"],
            compile_ms=result["compile_ms"],
            run_ms=result["run_ms"],
            error_quotient=session.behavior.rolling_eq,
            code=code,
        )

        if result["outcome"] == "pass":
            _tts_stop()
            session.task_solved = True
            refs["last_trigger_name"] = "task_passed"
            clear_implicit_ui()
            deliver_congrats()
            if not session.demo_mode and refs.get("next_btn") is not None:
                refs["next_btn"].set_visibility(True)
            ui.notify("All tests passed!", type="positive")
        else:
            render_output_panel()
            if cond == "implicit" and session.active_adaptation_level >= 1 and not session.behavior.muted:
                session.active_highlight_line = target_line
                marker = explanation.plain if (explanation and session.active_adaptation_level >= 2) else None
                if refs["editor"] is not None:
                    refs["editor"].apply_adaptation(session.active_adaptation_level, target_line, marker)
            deliver_decision(decision, run_result=result, explanation=explanation)
        refresh_struggle_meter()

    # ---------- Window Frame Layout ----------
    with ui.card().classes(
        "w-full max-w-[1520px] my-3 p-0 overflow-hidden border border-slate-300 shadow-lg rounded-xl bg-white"
    ):
        # Dark IDE Title Bar
        with ui.row().classes("w-full items-center justify-between px-4 py-2.5 bg-slate-900 text-white flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2.5"):
                ui.element("span").classes("w-3 h-3 rounded-full bg-rose-400 inline-block")
                ui.element("span").classes("w-3 h-3 rounded-full bg-amber-400 inline-block")
                ui.element("span").classes("w-3 h-3 rounded-full bg-emerald-400 inline-block")
                ui.label("C Debugging Workspace").classes("text-base font-semibold ml-1")

                if not session.demo_mode:
                    stage_txt = (
                        "Practice Task (No Assistant)"
                        if is_practice
                        else f"Block {session.block_idx + 1} of 3 · Task {session.task_in_block + 1} of 2"
                    )
                    ui.label(stage_txt).classes("text-xs px-2.5 py-0.5 rounded-full bg-slate-700 text-slate-200")

            with ui.row().classes("items-center gap-2 flex-wrap"):
                timer_lbl = ui.label(_format_mmss(session.seconds_remaining())).classes(
                    "text-xs font-mono font-semibold px-2.5 py-1 rounded bg-slate-800 text-slate-100"
                )
                timer_lbl.set_visibility(not session.demo_mode)

                def _apply_vision_toggle(enabled: bool, sync_switch: bool = True) -> None:
                    session.use_vision = bool(enabled)
                    if not session.use_vision:
                        session.client_vision = None
                    page_client.run_javascript(
                        f"window.EmpathySensors && window.EmpathySensors.setVision({json.dumps(session.use_vision)});"
                    )
                    cam_top_btn.set_text("Cam: On" if session.use_vision else "Cam: Off")
                    cam_top_btn.classes(
                        replace=(
                            "text-xs px-2.5 rounded bg-emerald-700 text-white"
                            if session.use_vision
                            else "text-xs px-2.5 rounded bg-slate-800 text-slate-300"
                        )
                    )
                    if sync_switch and refs["cam_switch"] is not None:
                        refs["cam_switch"].set_value(session.use_vision)
                    session.log("sensor_toggled", sensor="vision", enabled=session.use_vision)
                    refresh_sensors_ui()

                def _apply_audio_toggle(enabled: bool, sync_switch: bool = True) -> None:
                    session.use_audio = bool(enabled)
                    if not session.use_audio:
                        session.client_audio = None
                    page_client.run_javascript(
                        f"window.EmpathySensors && window.EmpathySensors.setAudio({json.dumps(session.use_audio)});"
                    )
                    mic_top_btn.set_text("Mic: On" if session.use_audio else "Mic: Off")
                    mic_top_btn.classes(
                        replace=(
                            "text-xs px-2.5 rounded bg-emerald-700 text-white"
                            if session.use_audio
                            else "text-xs px-2.5 rounded bg-slate-800 text-slate-300"
                        )
                    )
                    if sync_switch and refs["mic_switch"] is not None:
                        refs["mic_switch"].set_value(session.use_audio)
                    session.log("sensor_toggled", sensor="audio", enabled=session.use_audio)
                    refresh_sensors_ui()

                cam_top_btn = ui.button(
                    "Cam: On" if session.use_vision else "Cam: Off",
                    on_click=lambda: _apply_vision_toggle(not session.use_vision),
                ).props("flat dense size=sm icon=videocam").classes(
                    "text-xs px-2.5 rounded bg-emerald-700 text-white"
                    if session.use_vision
                    else "text-xs px-2.5 rounded bg-slate-800 text-slate-300"
                ).tooltip("Toggle webcam (processed locally in browser; never recorded)")

                mic_top_btn = ui.button(
                    "Mic: On" if session.use_audio else "Mic: Off",
                    on_click=lambda: _apply_audio_toggle(not session.use_audio),
                ).props("flat dense size=sm icon=mic").classes(
                    "text-xs px-2.5 rounded bg-emerald-700 text-white"
                    if session.use_audio
                    else "text-xs px-2.5 rounded bg-slate-800 text-slate-300"
                ).tooltip("Toggle microphone volume/sigh sensor (never recorded)")

                if not is_practice:
                    def toggle_mute() -> None:
                        new_muted = not session.behavior.muted
                        session.behavior.set_muted(new_muted)
                        if new_muted:
                            _tts_stop()
                            clear_implicit_ui()
                        lat_ms = (
                            int((time.monotonic() - session.last_intervention_mono) * 1000)
                            if session.last_intervention_mono is not None
                            else None
                        )
                        session.log(
                            "assistant_muted" if new_muted else "assistant_unmuted",
                            vision_snap=_vision_snap_for(session),
                            audio_snap=_audio_snap_for(session),
                            ms_since_last_intervention=lat_ms,
                            last_intervention_id=session.last_intervention_id,
                        )
                        mute_btn.set_text("Unmute Assistant" if new_muted else "Mute Assistant")
                        render_assistant_panel()

                    mute_btn = ui.button(
                        "Unmute Assistant" if session.behavior.muted else "Mute Assistant",
                        on_click=toggle_mute,
                    ).props("flat dense size=sm color=white").classes("text-xs bg-slate-800 px-2.5 rounded")

                if session.demo_mode:
                    ui.button("Switch Session", on_click=lambda: _open_switch_session_dialog(session)).props(
                        "flat dense size=sm color=grey-4"
                    ).classes("text-xs")
                    ui.link("Researcher Admin", "/admin").classes(
                        "text-xs text-slate-300 hover:text-white uppercase tracking-wider no-underline"
                    )
                else:
                    def confirm_skip() -> None:
                        with ui.dialog() as dlg, ui.card().classes("p-5 max-w-sm"):
                            ui.label("Skip this task?").classes("text-base font-bold text-slate-800")
                            ui.label("You can skip without penalty. Continue to the next step?").classes("text-sm text-slate-600")
                            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                                ui.button("Cancel", on_click=dlg.close).props("flat")
                                def do_skip() -> None:
                                    _tts_stop()
                                    dlg.close()
                                    if refs["editor"]:
                                        refs["editor"].dispose()
                                    session.finish_current_task("skipped", _vision_snap_for(session), _audio_snap_for(session))
                                    refresh()
                                ui.button("Skip Task", on_click=do_skip, color="warning")
                        dlg.open()

                    skip_btn = ui.button("Skip Task", on_click=confirm_skip).props("flat dense size=sm color=grey-4").classes("text-xs")
                    refs["focus_chrome"].append(skip_btn)
                    switch_btn = ui.button("Switch Session", on_click=lambda: _open_switch_session_dialog(session)).props(
                        "flat dense size=sm color=grey-4"
                    ).classes("text-xs")
                    refs["focus_chrome"].append(switch_btn)

        # Embed permission banner (shown only if browser blocks cam/mic inside an external iframe)
        embed_banner = ui.row().classes(
            "w-full items-center justify-between px-4 py-1.5 bg-amber-50 border-b border-amber-200 text-xs text-amber-900"
        )
        embed_banner.set_visibility(False)
        refs["embed_banner"] = embed_banner
        with embed_banner:
            ui.label("Camera/Mic permission was blocked inside this embedded frame. Open the direct app URL to enable sensors.")
            ui.button(
                "Open Direct URL ↗",
                on_click=lambda: ui.run_javascript("window.open(window.location.href, '_blank');"),
            ).props("flat dense size=xs color=warning")

        # Focus-mode exit banner (only visible in Implicit Severity 3)
        focus_banner = ui.row().classes(
            "w-full items-center justify-between px-4 py-1.5 bg-blue-50 border-b border-blue-200 text-xs text-blue-900"
        )
        focus_banner.set_visibility(False)
        refs["focus_banner"] = focus_banner
        with focus_banner:
            ui.label("Focus view active around the highlighted line.")
            ui.button("Show full view", on_click=lambda: clear_implicit_ui("focus_view_exited")).props("flat dense size=xs color=primary")

        # Main Body
        with ui.row().classes("w-full gap-4 p-4 items-start flex-col lg:flex-row lg:flex-nowrap"):
            # Left Main Column
            with ui.column().classes("w-full lg:flex-1 min-w-0 gap-3"):
                if session.demo_mode:
                    task_opts = {tid: f"{t.task_set}: {t.title}" for tid, t in TASKS.items()}
                    def on_task_sel(e) -> None:
                        _tts_stop()
                        if refs["editor"]:
                            refs["editor"].dispose()
                        session.demo_task_id = e.value
                        session.start_current_task(force=True)
                        refresh()
                    sel = ui.select(task_opts, value=session.demo_task_id, label="Debugging Task", on_change=on_task_sel).classes("w-full")
                    refs["focus_chrome"].append(sel)

                # Prompt + Sample I/O
                with ui.column().classes("w-full bg-slate-50 border border-slate-200 rounded-lg p-3 gap-2"):
                    ui.label(task.title).classes("text-sm font-bold text-slate-800")
                    ui.label(task.prompt).classes("text-sm text-slate-700 whitespace-pre-line")
                    if task.sample:
                        with ui.row().classes("w-full gap-3 flex-wrap"):
                            with ui.column().classes("flex-1 min-w-[150px] bg-white border border-slate-200 rounded p-2 gap-0.5"):
                                ui.label("Sample stdin:").classes("text-[11px] font-semibold text-slate-500")
                                ui.label(task.sample["stdin"].strip() or "(none)").classes("text-xs font-mono text-slate-800 whitespace-pre-wrap")
                            with ui.column().classes("flex-1 min-w-[150px] bg-white border border-slate-200 rounded p-2 gap-0.5"):
                                ui.label("Expected stdout:").classes("text-[11px] font-semibold text-slate-500")
                                ui.label(task.sample["expected"].strip()).classes("text-xs font-mono text-slate-800 whitespace-pre-wrap")

                # Monaco C Editor
                def on_edit(data: dict) -> None:
                    now = time.monotonic()
                    maybe_log_recovery("edit")
                    ins, dels = int(data.get("inserted", 0)), int(data.get("deleted", 0))
                    line = data.get("cursor_line")
                    session.task_chars_inserted += max(0, ins)
                    session.task_chars_deleted += max(0, dels)
                    session.current_code = data.get("code", session.current_code)
                    session.log(
                        "edit",
                        vision_snap=_vision_snap_for(session),
                        audio_snap=_audio_snap_for(session),
                        chars_inserted=ins, chars_deleted=dels, cursor_line=line,
                    )
                    dec = session.behavior.record_edit(now, ins, dels, cursor_line=line)
                    deliver_decision(dec, session.last_run_result, session.last_explanation)

                def on_undo(data: dict) -> None:
                    now = time.monotonic()
                    maybe_log_recovery("undo")
                    line = data.get("cursor_line")
                    session.task_undos += 1
                    session.current_code = data.get("code", session.current_code)
                    dec = session.behavior.record_undo(now, cursor_line=line)
                    session.log(
                        "undo",
                        vision_snap=_vision_snap_for(session),
                        audio_snap=_audio_snap_for(session),
                        cursor_line=line, undos_in_window=dec.signals.get("undos_in_window"),
                    )
                    deliver_decision(dec, session.last_run_result, session.last_explanation)
                    refresh_struggle_meter()

                def on_redo(data: dict) -> None:
                    session.task_redos += 1
                    session.current_code = data.get("code", session.current_code)
                    session.log("redo", vision_snap=_vision_snap_for(session), audio_snap=_audio_snap_for(session), cursor_line=data.get("cursor_line"))

                def on_paste(data: dict) -> None:
                    session.behavior.record_paste(time.monotonic(), int(data.get("length", 0)))
                    session.log("paste", vision_snap=_vision_snap_for(session), audio_snap=_audio_snap_for(session), length=int(data.get("length", 0)))

                def on_blur() -> None:
                    session.behavior.record_blur(time.monotonic())
                    session.log("window_blur", vision_snap=_vision_snap_for(session), audio_snap=_audio_snap_for(session))

                def on_focus() -> None:
                    session.log("window_focus", vision_snap=_vision_snap_for(session), audio_snap=_audio_snap_for(session))

                def on_editor_ready() -> None:
                    if cond == "implicit" and session.active_adaptation_level > 0 and not session.behavior.muted:
                        marker = (
                            session.last_explanation.plain
                            if (session.last_explanation and session.active_adaptation_level >= 2)
                            else None
                        )
                        editor.apply_adaptation(session.active_adaptation_level, session.active_highlight_line, marker)
                        apply_focus_mode_chrome(session.active_adaptation_level)

                editor = MonacoEditor(
                    container_id=client_tag,
                    initial_code=session.current_code,
                    on_edit=on_edit,
                    on_undo=on_undo,
                    on_redo=on_redo,
                    on_paste=on_paste,
                    on_blur=on_blur,
                    on_focus=on_focus,
                    on_run_shortcut=lambda code: ui.timer(0.01, lambda c=code: handle_run(c), once=True),
                    on_ready=on_editor_ready,
                )
                refs["editor"] = editor

                # Action Row
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        run_btn = ui.button("Compile & Run", on_click=lambda: handle_run(), color="primary").props("icon=play_arrow")

                        def reset_starter() -> None:
                            _tts_stop()
                            session.task_code_resets += 1
                            session.current_code = task.starter_code
                            editor.set_code(task.starter_code)
                            clear_implicit_ui()
                            session.log("code_reset", vision_snap=_vision_snap_for(session), audio_snap=_audio_snap_for(session))

                        ui.button("Reset Code", on_click=reset_starter).props("outline size=sm color=grey-7")

                        if not session.demo_mode:
                            def next_step() -> None:
                                _tts_stop()
                                editor.dispose()
                                session.finish_current_task("solved", _vision_snap_for(session), _audio_snap_for(session))
                                refresh()

                            next_btn = ui.button("Continue to Next Step →", on_click=next_step, color="positive")
                            next_btn.set_visibility(session.task_solved)
                            refs["next_btn"] = next_btn

                    if session.demo_mode:
                        def on_cond_change(e) -> None:
                            _tts_stop()
                            if refs["editor"]:
                                refs["editor"].dispose()
                            session.demo_condition = e.value
                            session.chat_history.clear()
                            session.active_adaptation_level = 0
                            session.behavior.reset_block()
                            session.behavior.reset_task(time.monotonic(), focus_line=task.focus_line, reset_mute=True)
                            session.log("mode_change", new_mode=e.value)
                            refresh()

                        cond_toggle = ui.toggle(
                            {"control": "Control", "verbal": "Verbal Sympathy", "implicit": "Readability Adaptation"},
                            value=session.demo_condition,
                            on_change=on_cond_change,
                        )
                        refs["focus_chrome"].append(cond_toggle)

                # Compiler / Program Output Card
                with ui.card().classes("w-full p-3 border border-slate-200 shadow-none rounded-lg"):
                    ui.label("Compiler / Program Output").classes("font-semibold text-sm text-slate-800 mb-1")
                    output_box = ui.column().classes("w-full gap-1")
                    refs["output_box"] = output_box
                    render_output_panel()

            # Right Side Column: SENSORS + Struggle Inspector (Demo) + Assistant Card
            show_right = session.show_sensors_panel or session.demo_mode or (not is_practice and cond in ("control", "verbal"))
            sensor_labels: dict[str, ui.label] = {}

            if show_right:
                with ui.column().classes("w-full lg:w-80 lg:shrink-0 gap-3") as rcol:
                    refs["right_col"] = rcol

                    # SENSORS Card (Vision + Audio RMS)
                    if session.show_sensors_panel:
                        with ui.card().classes("w-full p-4 border border-slate-200 shadow-none rounded-lg bg-slate-50 gap-2") as scard:
                            refs["focus_chrome"].append(scard)
                            with ui.row().classes("w-full items-center justify-between"):
                                ui.label("SENSORS").classes("text-xs font-bold uppercase tracking-wider text-slate-500")
                                if session.demo_mode:
                                    def reset_sensors() -> None:
                                        session.client_vision = None
                                        session.client_audio = None
                                        session.behavior._seen_vocal_bursts = 0
                                        page_client.run_javascript("window.EmpathySensors && window.EmpathySensors.resetTask();")
                                    ui.button("Reset", on_click=reset_sensors).props("flat dense size=xs color=grey")

                            # VISION section + 1-click 3s Gaze Calibration
                            with ui.row().classes("w-full items-center justify-between gap-1"):
                                ui.label("VISION").classes("text-[11px] font-semibold uppercase tracking-wider text-slate-500")
                                with ui.row().classes("items-center gap-1"):
                                    if session.demo_mode:
                                        cal_btn = ui.button("Calibrate (3s)").props("flat dense size=xs color=primary")

                                        def start_calib() -> None:
                                            if not session.use_vision:
                                                ui.notify("Turn on Cam first to calibrate gaze.", type="warning")
                                                return
                                            page_client.run_javascript("window.EmpathySensors && window.EmpathySensors.beginCalibration();")
                                            cal_btn.set_text("Look at screen...")
                                            cal_btn.disable()

                                            async def finish_calib() -> None:
                                                ok = False
                                                try:
                                                    ok = bool(await page_client.run_javascript(
                                                        "window.EmpathySensors ? window.EmpathySensors.finishCalibration() : false",
                                                        timeout=2.0,
                                                    ))
                                                except Exception:
                                                    ok = False
                                                cal_btn.set_text("Calibrate (3s)")
                                                cal_btn.enable()
                                                ui.notify(
                                                    "Gaze calibrated! Yaw & Pitch centered." if ok else "No face detected during calibration.",
                                                    type="positive" if ok else "warning",
                                                )

                                            ui.timer(3.0, finish_calib, once=True)

                                        cal_btn.on_click(start_calib)

                                        def toggle_cam(e) -> None:
                                            if bool(e.value) != session.use_vision:
                                                _apply_vision_toggle(bool(e.value), sync_switch=False)

                                        refs["cam_switch"] = ui.switch("Cam", value=session.use_vision, on_change=toggle_cam).props("dense size=xs")

                            sensor_labels["v_status"] = ui.label("Status: Camera Off").classes("text-xs font-mono text-slate-600")
                            sensor_labels["v_details"] = ui.label(
                                "Away Total: --\nCurrent Streak: --\nLongest Streak: --\nStreak Count: --\nHead Yaw: --\nHead Pitch: --\nBrow (AU4): --"
                            ).classes("text-xs font-mono text-slate-700 whitespace-pre-line leading-relaxed")

                            ui.separator().classes("my-1")

                            # AUDIO section (RMS + adaptive noise floor + vocal burst)
                            with ui.row().classes("w-full items-center justify-between"):
                                ui.label("AUDIO").classes("text-[11px] font-semibold uppercase tracking-wider text-slate-500")
                                if session.demo_mode:
                                    def toggle_mic(e) -> None:
                                        if bool(e.value) != session.use_audio:
                                            _apply_audio_toggle(bool(e.value), sync_switch=False)
                                    refs["mic_switch"] = ui.switch("Mic", value=session.use_audio, on_change=toggle_mic).props("dense size=xs")

                            sensor_labels["a_details"] = ui.label(
                                "Status: Mic Off\nRMS Level: --\nSpeech Time: --\nSilence Time: --\nVocal Bursts: --"
                            ).classes("text-xs font-mono text-slate-700 whitespace-pre-line leading-relaxed")

                    # Assistant Card (ONLY in Control & Verbal — NEVER in Implicit or Practice)
                    if not is_practice and cond in ("control", "verbal"):
                        with ui.card().classes("w-full p-4 border border-slate-200 shadow-none rounded-lg bg-white gap-3"):
                            with ui.row().classes("w-full items-center justify-between"):
                                with ui.row().classes("items-center gap-2.5"):
                                    ui.avatar(assistant_name[0], color="primary", text_color="white", size="sm").props(f'id="{avatar_id}"')
                                    with ui.column().classes("gap-0"):
                                        ui.label(assistant_name).classes("text-sm font-bold text-slate-800 leading-tight")
                                        ui.label("Coding Assistant").classes("text-[11px] text-slate-500 leading-tight")
                                if cond == "verbal":
                                    def toggle_tts(e) -> None:
                                        session.tts_enabled = bool(e.value)
                                        session.task_voice_toggles += 1
                                        if not session.tts_enabled:
                                            _tts_stop()
                                        lat_ms = (
                                            int((time.monotonic() - session.last_intervention_mono) * 1000)
                                            if session.last_intervention_mono is not None
                                            else None
                                        )
                                        session.log(
                                            "voice_toggled",
                                            vision_snap=_vision_snap_for(session),
                                            audio_snap=_audio_snap_for(session),
                                            tts_enabled=session.tts_enabled,
                                            ms_since_last_intervention=lat_ms,
                                            last_intervention_id=session.last_intervention_id,
                                        )
                                    ui.switch("Voice", value=session.tts_enabled, on_change=toggle_tts).props("dense size=xs")

                            # Female neural voice picker (Direct/Demo mode only — hidden from study participants)
                            if session.demo_mode and cond == "verbal":
                                def on_voice_change(e) -> None:
                                    session.tts_voice = str(e.value)
                                    speak_and_guard_mic("Hi, I am Debbie. Ready to debug together!")
                                ui.select(
                                    FEMALE_VOICES,
                                    value=session.tts_voice if session.tts_voice in FEMALE_VOICES else "en-US-AvaNeural",
                                    label="Female Neural Voice",
                                    on_change=on_voice_change,
                                ).props("dense outlined").classes("w-full text-xs")

                            ui.separator()
                            chat_box = ui.column().classes("w-full gap-2")
                            refs["chat_box"] = chat_box
                            render_assistant_panel()

                    # Live Struggle Engine Inspector (Direct/Demo mode ONLY — great for Week 14 presentation)
                    if session.demo_mode:
                        with ui.card().classes("w-full p-3 border border-slate-200 shadow-none rounded-lg bg-slate-50 gap-1") as mcard:
                            refs["focus_chrome"].append(mcard)
                            ui.label("STRUGGLE ENGINE (DEMO)").classes("text-[11px] font-bold uppercase tracking-wider text-slate-500")
                            struggle_lbl = ui.label("").classes("text-xs font-mono text-slate-700 whitespace-pre-line leading-relaxed")
                            refs["struggle_lbl"] = struggle_lbl
                            refresh_struggle_meter()

    def refresh_sensors_ui() -> None:
        vs = _vision_snap_for(session)
        aus = _audio_snap_for(session)
        embed_blocked = any(
            s is not None and "blocked in embed" in (getattr(s, "error", "") or "").lower()
            for s in (vs, aus)
        )
        if refs["embed_banner"] is not None:
            refs["embed_banner"].set_visibility(embed_blocked)

        if not sensor_labels:
            return
        if not session.use_vision or vs is None:
            sensor_labels["v_status"].set_text("Status: Camera Off")
            sensor_labels["v_status"].classes(replace="text-xs font-mono text-slate-500")
            sensor_labels["v_details"].set_text(
                "Away Total: --\nCurrent Streak: --\nLongest Streak: --\nStreak Count: --\nHead Yaw: --\nHead Pitch: --\nBrow (AU4): --"
            )
        else:
            if not vs.camera_ok:
                sensor_labels["v_status"].set_text(f"Status: {vs.error or 'Camera Offline'}")
                sensor_labels["v_status"].classes(replace="text-xs font-mono text-amber-700" if "Starting" in (vs.error or "") else "text-xs font-mono text-rose-600")
                sensor_labels["v_details"].set_text("Away Total: --\nCurrent Streak: --\nLongest Streak: --\nStreak Count: --\nHead Yaw: --\nHead Pitch: --\nBrow (AU4): --")
            elif not vs.model_loaded:
                sensor_labels["v_status"].set_text(f"Status: {vs.error or 'Loading face model...'}")
                sensor_labels["v_status"].classes(replace="text-xs font-mono text-amber-700")
            else:
                if vs.face_detected is False:
                    st_txt, st_cls = "Status: No Face Detected", "text-xs font-mono text-amber-700"
                elif vs.facial_frustrated:
                    st_txt, st_cls = "Status: Frustrated (AU4 Furrow)", "text-xs font-mono text-rose-600 font-semibold"
                elif vs.looking_at_screen:
                    st_txt, st_cls = "Status: Looking at Screen", "text-xs font-mono text-emerald-700"
                else:
                    st_txt, st_cls = "Status: Looking Away", "text-xs font-mono text-amber-700"
                sensor_labels["v_status"].set_text(st_txt)
                sensor_labels["v_status"].classes(replace=st_cls)
                yaw_s = f"{vs.head_yaw:+.2f}" if vs.head_yaw is not None else "--"
                pit_s = f"{vs.head_pitch:+.2f}" if vs.head_pitch is not None else "--"
                brow_s = f"{vs.brow_down_score:.2f}" if vs.brow_down_score is not None else "--"
                if vs.facial_frustration_sec > 0:
                    brow_s += f" ({vs.facial_frustration_sec:.1f}s)"
                sensor_labels["v_details"].set_text(
                    f"Away Total: {vs.gaze_away_sec or 0.0:.1f}s\n"
                    f"Current Streak: {vs.current_gaze_away_sec or 0.0:.1f}s\n"
                    f"Longest Streak: {vs.longest_gaze_away_sec or 0.0:.1f}s\n"
                    f"Streak Count: #{vs.gaze_away_streak_count or 0}\n"
                    f"Head Yaw: {yaw_s}\n"
                    f"Head Pitch: {pit_s}\n"
                    f"Brow (AU4): {brow_s}"
                )

        if not session.use_audio or aus is None:
            sensor_labels["a_details"].set_text("Status: Mic Off\nRMS Level: --\nSpeech Time: --\nSilence Time: --\nVocal Bursts: --")
        else:
            if not aus.mic_ok:
                sensor_labels["a_details"].set_text(f"Status: {aus.error or 'Mic Offline'}\nRMS Level: --\nSpeech Time: --\nSilence Time: --\nVocal Bursts: --")
            else:
                sensor_labels["a_details"].set_text(
                    f"Status: {aus.status_label}\n"
                    f"RMS: {aus.rms_level:.4f} (floor {aus.noise_floor_rms:.4f})\n"
                    f"ZCR: {aus.zcr:.3f}\n"
                    f"Speech Time: {aus.speech_sec:.1f}s\n"
                    f"Silence Time: {aus.silence_sec:.1f}s\n"
                    f"Vocal Bursts: #{aus.vocal_burst_count}"
                )

    timed_out_guard = {"done": False}

    def tick_workspace() -> None:
        if session.paused:
            return
        refresh_sensors_ui()

        if not session.demo_mode:
            rem = session.seconds_remaining()
            timer_lbl.set_text(_format_mmss(rem))
            if rem <= 60:
                timer_lbl.classes(replace="text-xs font-mono font-semibold px-2.5 py-1 rounded bg-amber-600 text-white")
            if rem <= 0 and not timed_out_guard["done"]:
                timed_out_guard["done"] = True
                _tts_stop()
                if refs["editor"]:
                    refs["editor"].dispose()
                session.finish_current_task("timeout", _vision_snap_for(session), _audio_snap_for(session))
                refresh()
                return

        now = time.monotonic()
        v_snap = _vision_snap_for(session)
        a_snap = _audio_snap_for(session)

        # Periodic 2.0s multimodal sensor heartbeat for continuous pre/post-intervention time-series analysis
        if (session.use_vision or session.use_audio) and (now - refs["last_sensor_sample_at"]) >= 2.0:
            refs["last_sensor_sample_at"] = now
            session.log("sensor_sample", vision_snap=v_snap, audio_snap=a_snap)

        # Ignore mic bursts caused by Debbie's own TTS coming out of laptop speakers
        a_for_trigger = a_snap
        if a_snap is not None and now < refs["tts_mute_mic_until"]:
            session.behavior._seen_vocal_bursts = max(
                session.behavior._seen_vocal_bursts, int(getattr(a_snap, "vocal_burst_count", 0) or 0)
            )
            a_for_trigger = None

        # Check facial (AU4 brow furrow) & vocal (sigh/exclamation) frustration triggers
        mm_dec = session.behavior.check_multimodal_frustration(now, v_snap, a_for_trigger)
        if mm_dec.detected:
            deliver_decision(mm_dec, session.last_run_result, session.last_explanation)

        # Check gaze-gated idle trigger
        idle_dec = session.behavior.check_idle(now, vision_snapshot=v_snap)
        if idle_dec.detected:
            deliver_decision(idle_dec, session.last_run_result, session.last_explanation)

        if cond == "implicit" and session.active_adaptation_level > 0 and session.behavior.should_relax_adaptation(now):
            session.behavior.active_severity = 0
            clear_implicit_ui("adaptation_relaxed")

    refresh_sensors_ui()
    timers.append(ui.timer(0.5, tick_workspace))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@ui.page("/")
def workspace_page(sid: str | None = None, demo: int = 0) -> None:
    register_monaco_assets()

    session: SessionState | None = None
    if demo == 1:
        app.storage.user.pop("session_id", None)
        ws_sid = app.storage.user.get("workspace_sid")
        session = MANAGER.get(ws_sid)
        if session is None or not session.demo_mode:
            session = MANAGER.create_session("WORKSPACE", demo_mode=True, use_vision=True, use_audio=True)
            app.storage.user["workspace_sid"] = session.session_id
    elif sid:
        session = MANAGER.get(sid)
        if session is not None:
            app.storage.user["session_id"] = sid
        else:
            ui.notify("Session code not found or has ended.", type="warning")

    active_timers: list = []

    def cancel_timers() -> None:
        for t in active_timers:
            try:
                t.cancel()
            except Exception:
                pass
        active_timers.clear()

    ui.context.client.on_disconnect(cancel_timers)

    with ui.column().classes("w-full min-h-screen items-center bg-slate-100 px-3 py-2"):
        stage_host = ui.column().classes("w-full items-center")

    def refresh() -> None:
        cancel_timers()
        stage_host.clear()
        with stage_host:
            if session is None:
                _render_dashboard()
            elif session.stage in ("practice", "task"):
                _render_workspace(session, refresh, active_timers)
            elif session.stage == "block_break":
                _render_block_break(session, refresh)
            elif session.stage == "debrief":
                _render_debrief(session)

    refresh()


@ui.page("/admin")
def admin_page() -> None:
    expected_key = get_admin_key(CFG)
    app.storage.user.pop("admin_ok", None)  # never persist admin auth across visits/restarts
    auth_state = {"ok": False}

    with ui.column().classes("w-full min-h-screen items-center bg-slate-100 p-6"):
        root = ui.column().classes("w-full max-w-5xl gap-4")

    def render_admin() -> None:
        root.clear()
        with root:
            if not auth_state["ok"]:
                with ui.card().classes("w-full max-w-md mx-auto mt-12 p-6 border border-slate-200 rounded-xl bg-white"):
                    ui.label("Researcher Console").classes("text-xl font-bold text-slate-800")
                    ui.label("Enter the researcher access key to manage blinded study sessions and export CSVs.").classes("text-sm text-slate-500")
                    key_in = ui.input("Access Key", password=True, password_toggle_button=True).classes("w-full mt-3").props("outlined autofocus")

                    def unlock() -> None:
                        if (key_in.value or "") == expected_key:
                            auth_state["ok"] = True
                            render_admin()
                        else:
                            ui.notify("Incorrect access key.", type="negative")

                    key_in.on("keydown.enter", lambda _: unlock())
                    ui.button("Unlock", on_click=unlock, color="primary").classes("w-full mt-3")
                    ui.link("← Back to Dashboard", "/").classes("block text-center text-xs text-slate-500 mt-3 no-underline hover:text-slate-800")
                return

            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                with ui.column().classes("gap-0"):
                    ui.label("EMPATHY Researcher Console").classes("text-2xl font-bold text-slate-800")
                    ui.label(f"Config hash: {CONFIG_HASH}  ·  Git: {GIT_COMMIT}").classes("text-xs font-mono text-slate-500")
                with ui.row().classes("gap-2"):
                    ui.button("Dashboard", on_click=lambda: ui.navigate.to("/")).props("flat color=grey")
                    ui.button("Open Live Demo", on_click=lambda: ui.navigate.to("/?demo=1"), color="secondary").props("outline")
                    ui.button("Lock", on_click=lambda: (auth_state.update({"ok": False}), render_admin())).props("flat color=grey")

            # Create blinded participant session
            with ui.card().classes("w-full p-5 border border-slate-200 rounded-xl bg-white gap-3"):
                ui.label("Create Blinded Participant Session (Google Forms Workflow)").classes("text-base font-bold text-slate-800")
                ui.label(
                    "Administer Consent & Pre-Test via Google Forms, enter the participant's ID & expertise group below, "
                    "and open the generated link. Between blocks, the app pauses for your Post-Block Google Form."
                ).classes("text-xs text-slate-500")

                # Row 1: Participant ID & Select Boxes
                with ui.row().classes("w-full items-end gap-3 flex-wrap"):
                    pid_in = ui.input("Participant ID (e.g. P001)").classes("w-48").props("outlined dense")
                    exp_sel = ui.select(
                        {"novice": "Novice (< CCPROG3)", "intermediate": "Intermediate (Finished CCPROG3)"},
                        value="novice",
                        label="Expertise Group",
                    ).classes("w-60").props("outlined dense")
                    mode_sel = ui.select(
                        {
                            "research": "Research Study (Auto-Counterbalanced: Control / Verbal / Implicit)",
                            "all_verbal": "Test Only: Full Verbal Sympathy (all 3 blocks)",
                            "verbal_first": "Test Only: Verbal → Implicit → Control",
                            "implicit_first": "Test Only: Implicit → Verbal → Control",
                            "control_first": "Test Only: Control → Verbal → Implicit",
                        },
                        value="research",
                        label="Study Condition Mode",
                    ).classes("flex-1 min-w-[280px]").props("outlined dense")

                # Row 2: Sensor & Practice Checkboxes separated cleanly below
                with ui.row().classes("w-full items-center gap-4 flex-wrap pt-1"):
                    cam_cb = ui.checkbox("Enable Vision (Webcam)", value=True)
                    mic_cb = ui.checkbox("Enable Audio (RMS only)", value=True)
                    show_sens_cb = ui.checkbox("Show Sensors card", value=False)
                    skip_prac_cb = ui.checkbox("Skip Practice", value=False)

                created_box = ui.column().classes("w-full")

                def create() -> None:
                    pid = (pid_in.value or "").strip()
                    if not pid:
                        ui.notify("Please enter a Participant ID.", type="warning")
                        return
                    override_map = {
                        "all_verbal": ["verbal", "verbal", "verbal"],
                        "verbal_first": ["verbal", "implicit", "control"],
                        "implicit_first": ["implicit", "verbal", "control"],
                        "control_first": ["control", "verbal", "implicit"],
                    }
                    sess = MANAGER.create_session(
                        pid,
                        expertise_group=str(exp_sel.value),
                        demo_mode=False,
                        use_vision=bool(cam_cb.value),
                        use_audio=bool(mic_cb.value),
                        show_sensors_panel=bool(show_sens_cb.value),
                        skip_practice=bool(skip_prac_cb.value),
                        condition_order_override=override_map.get(str(mode_sel.value)),
                    )
                    created_box.clear()
                    with created_box:
                        with ui.row().classes("w-full items-center justify-between bg-emerald-50 border border-emerald-200 rounded p-3 flex-wrap gap-2"):
                            sched = f"Order: {' → '.join(sess.condition_order)} | Sets: {' → '.join(sess.task_set_order)}"
                            ui.label(f"Created {sess.participant_id} ({sess.expertise_group}) · {sched}").classes("text-xs font-mono text-emerald-900")
                            ui.link(f"Open Participant View (/?sid={sess.session_id})", f"/?sid={sess.session_id}", new_tab=True).classes(
                                "text-xs font-semibold text-indigo-700 underline"
                            )
                    pid_in.value = ""
                    render_sessions_table()

                ui.button("Create Session", on_click=create, color="primary").classes("w-fit")

            # Active sessions table
            with ui.card().classes("w-full p-5 border border-slate-200 rounded-xl bg-white gap-2"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Active Sessions").classes("text-base font-bold text-slate-800")
                    ui.button("Refresh", on_click=lambda: render_sessions_table()).props("flat dense size=sm")
                table_host = ui.column().classes("w-full gap-2")

            def render_sessions_table() -> None:
                table_host.clear()
                with table_host:
                    if not MANAGER.sessions:
                        ui.label("No active sessions yet.").classes("text-sm text-slate-500")
                        return
                    for s in MANAGER.sessions.values():
                        with ui.row().classes("w-full items-center justify-between bg-slate-50 border border-slate-200 rounded p-2.5 text-xs flex-wrap gap-2"):
                            t = s.current_task()
                            info = (
                                f"{s.participant_id} ({s.session_id}) · exp={s.expertise_group} · stage={s.stage} · "
                                f"block={s.block_idx + 1 if s.block_idx >= 0 else 0} · cond={s.active_condition} · "
                                f"task={t.task_id if t else '-'} · runs={s.task_runs} · "
                                f"interv={s.behavior.interventions_shown} · muted={s.behavior.muted}"
                            )
                            ui.label(info).classes("font-mono text-slate-700")
                            with ui.row().classes("gap-2 items-center"):
                                ui.link("Open", f"/?sid={s.session_id}", new_tab=True).classes("text-indigo-600 underline")

                                def toggle_pause(sess=s) -> None:
                                    sess.paused = not sess.paused
                                    sess.log("session_paused" if sess.paused else "session_resumed")
                                    render_sessions_table()

                                def confirm_delete(sess=s) -> None:
                                    with ui.dialog() as dlg, ui.card().classes("p-5 max-w-md gap-3"):
                                        ui.label(f"Remove session {sess.participant_id} ({sess.session_id})?").classes("text-base font-bold text-slate-800")
                                        ui.label("Choose whether to keep the saved JSONL telemetry file or delete it as well.").classes("text-sm text-slate-600")
                                        with ui.row().classes("w-full justify-end gap-2 mt-2 flex-wrap"):
                                            ui.button("Cancel", on_click=dlg.close).props("flat size=sm")

                                            def do_rm(del_log: bool) -> None:
                                                MANAGER.delete_session(sess.session_id, delete_log=del_log)
                                                if app.storage.user.get("session_id") == sess.session_id:
                                                    app.storage.user.pop("session_id", None)
                                                if app.storage.user.get("workspace_sid") == sess.session_id:
                                                    app.storage.user.pop("workspace_sid", None)
                                                dlg.close()
                                                ui.notify(
                                                    "Session & log deleted." if del_log else "Session removed (log file kept).",
                                                    type="info",
                                                )
                                                render_admin() if del_log else render_sessions_table()

                                            ui.button("Remove (Keep Log)", on_click=lambda: do_rm(False), color="warning").props("outline size=sm")
                                            ui.button("Delete + Log", on_click=lambda: do_rm(True), color="negative").props("size=sm")
                                    dlg.open()

                                ui.button("Resume" if s.paused else "Pause", on_click=toggle_pause).props("dense outline size=xs")
                                ui.button("Delete", on_click=confirm_delete, color="negative").props("dense flat size=xs")

            render_sessions_table()

            # Telemetry CSV Export + Counterbalancing Summary
            with ui.card().classes("w-full p-5 border border-slate-200 rounded-xl bg-white gap-3"):
                ui.label("Telemetry Export (for Results & Analysis)").classes("text-base font-bold text-slate-800")
                counts = MANAGER.counter._read().get("counts", {})
                ui.label(
                    f"Counterbalanced assignments — Novice: {counts.get('novice', 0)} · Intermediate: {counts.get('intermediate', 0)}"
                ).classes("text-xs font-mono text-slate-700")

                def download_export(which: str) -> None:
                    recs = load_jsonl_files(RAW_DIR, include_demo=False)
                    trials_df, blocks_df, interv_df = build_tables(recs)
                    if which == "report":
                        from analysis.analyze import run_statistics
                        report_txt = run_statistics(trials_df, blocks_df)
                        ui.download(report_txt.encode("utf-8"), "empathy_summary_report.txt")
                        return
                    df_map = {"trials": trials_df, "blocks": blocks_df, "interventions": interv_df}
                    df = df_map[which]
                    if df.empty:
                        ui.notify("No study session telemetry recorded yet (create a participant session first).", type="warning")
                        return
                    ui.download(df.to_csv(index=False).encode("utf-8"), f"empathy_{which}.csv")

                def confirm_clear_all() -> None:
                    RAW_DIR.mkdir(parents=True, exist_ok=True)
                    n_files = len(list(RAW_DIR.glob("*.jsonl")))
                    with ui.dialog() as dlg, ui.card().classes("p-5 max-w-md gap-3"):
                        ui.label("Are you sure you want to clear all results & analysis data?").classes(
                            "text-base font-bold text-rose-700"
                        )
                        ui.label(
                            f"This will permanently delete {n_files} raw telemetry file(s) in data/raw/, "
                            "clear generated CSVs/plots in data/processed/, and reset counterbalancing counts to 0."
                        ).classes("text-sm text-slate-600 leading-relaxed")
                        clear_active_cb = ui.checkbox("Also clear active sessions in memory", value=True).classes("text-xs text-slate-700")
                        with ui.row().classes("w-full justify-end gap-2 mt-2"):
                            ui.button("Cancel", on_click=dlg.close).props("flat size=sm")

                            def do_clear() -> None:
                                clear_active = bool(clear_active_cb.value)
                                summary = MANAGER.clear_all_results(clear_active_sessions=clear_active)
                                if clear_active:
                                    app.storage.user.pop("session_id", None)
                                    app.storage.user.pop("workspace_sid", None)
                                dlg.close()
                                ui.notify(
                                    f"Cleared {summary['raw_files']} log(s), {summary['sessions']} session(s), and reset counts.",
                                    type="positive",
                                )
                                render_admin()

                            ui.button("Yes, Clear Everything", on_click=do_clear, color="negative").props("size=sm")
                    dlg.open()

                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("gap-2 flex-wrap"):
                        ui.button("trials.csv", on_click=lambda: download_export("trials"), color="primary").props("outline size=sm icon=download")
                        ui.button("blocks.csv", on_click=lambda: download_export("blocks"), color="primary").props("outline size=sm icon=download")
                        ui.button("interventions.csv", on_click=lambda: download_export("interventions"), color="primary").props("outline size=sm icon=download")
                        ui.button("summary_report.txt", on_click=lambda: download_export("report"), color="secondary").props("outline size=sm icon=description")
                    ui.button("Clear All Results & Logs", on_click=confirm_clear_all, color="negative").props("outline size=sm icon=delete_forever")

                RAW_DIR.mkdir(parents=True, exist_ok=True)
                files = sorted(RAW_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
                ui.label(f"Saved raw telemetry files in data/raw/: {len(files)}").classes("text-xs text-slate-500")
                for f in files[:12]:
                    ui.label(f"• {f.name} ({f.stat().st_size:,} bytes)").classes("text-xs font-mono text-slate-600")

    render_admin()


def _shutdown_sensors() -> None:
    VISION_TRACKER.stop()
    AUDIO_TRACKER.stop()


app.on_shutdown(_shutdown_sensors)


def start_server() -> None:
    port = int(os.environ.get("PORT", CFG.get("app", {}).get("port", 8081)))
    host = os.environ.get("HOST", "0.0.0.0")
    headless = bool(os.environ.get("PORT") or os.environ.get("HEADLESS"))
    title = CFG.get("app", {}).get("title", "C Debugging Workspace")
    secret = os.environ.get("EMPATHY_STORAGE_SECRET", "empathy-local-study-secret")
    ui.run(title=title, host=host, port=port, storage_secret=secret, reload=False, show=not headless)


if __name__ in {"__main__", "__mp_main__"}:
    start_server()
