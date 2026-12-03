"""NiceGUI web application: blinded participant study flow, live demo mode, and /admin console."""
from pathlib import Path
import os
import time
from nicegui import app, run, ui

from c_core.c_runner import compile_and_test
from c_core.gcc_explainer import explain_result
from c_core.tasks import TASKS
from modalities.behavior import StruggleDecision
from modalities.vision_tracker import VisionTracker
from study.questionnaires import (
    BLOCK_SURVEY_SECTIONS,
    CONDITION_DEBRIEF_LABELS,
    CONSENT_SECTIONS,
    COURSE_LEVEL_OPTIONS,
    PRETEST_ITEMS,
    SAM_ITEMS,
    SELF_EFFICACY_ITEMS,
)
from study.session import (
    RAW_DIR,
    SessionManager,
    SessionState,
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
)


def _format_mmss(sec: int) -> str:
    m, s = divmod(max(0, int(sec)), 60)
    return f"{m:02d}:{s:02d}"


def _vision_snap_for(session: SessionState):
    if not session.consent_webcam:
        return None
    return VISION_TRACKER.get_snapshot()


def _format_vision_badge(session: SessionState) -> tuple[str, str]:
    if not session.consent_webcam:
        return "Camera: Off", "text-xs px-2.5 py-1 rounded-full bg-slate-700 text-slate-300"
    snap = VISION_TRACKER.get_snapshot()
    if not snap.camera_ok:
        return "Camera: Unavailable", "text-xs px-2.5 py-1 rounded-full bg-rose-900/70 text-rose-200"
    if not snap.model_loaded:
        return "Camera: Model Missing", "text-xs px-2.5 py-1 rounded-full bg-amber-900/70 text-amber-200"
    if snap.face_detected is False:
        return "Cam: No Face", "text-xs px-2.5 py-1 rounded-full bg-amber-900/70 text-amber-200"
    if snap.looking_at_screen is True:
        return "Cam: Active · On Screen", "text-xs px-2.5 py-1 rounded-full bg-emerald-900/70 text-emerald-200"
    return "Cam: Active · Looking Away", "text-xs px-2.5 py-1 rounded-full bg-amber-900/70 text-amber-200"


def _likert_radio(store: dict, key: str, low: str = "1", high: str = "7") -> None:
    with ui.column().classes("w-full gap-0.5"):
        with ui.row().classes("w-full items-center justify-between text-[11px] text-slate-500"):
            ui.label(low)
            ui.label(high)
        r = ui.radio({i: str(i) for i in range(1, 8)}, value=store.get(key)).props("inline dense").classes("w-full justify-between")
        r.on_value_change(lambda e, k=key: store.__setitem__(k, int(e.value)) if e.value is not None else None)


# ---------------------------------------------------------------------------
# Participant Stage Renderers
# ---------------------------------------------------------------------------

def _render_landing() -> None:
    with ui.card().classes("w-full max-w-lg mt-12 p-6 border border-slate-200 shadow-md rounded-xl bg-white"):
        ui.label("C Debugging Study Workspace").classes("text-xl font-bold text-slate-800")
        ui.label(
            "Enter the Session Code given to you by the researcher to start or resume your session."
        ).classes("text-sm text-slate-600 mt-1")

        code_input = ui.input(label="Session Code").classes("w-full mt-4").props("outlined")

        def join() -> None:
            sid = (code_input.value or "").strip()
            if not sid or MANAGER.get(sid) is None:
                ui.notify("Session code not found. Please check with the researcher.", type="negative")
                return
            app.storage.user["session_id"] = sid
            ui.navigate.to(f"/?sid={sid}")

        ui.button("Join Session", on_click=join, color="primary").classes("w-full mt-3")
        ui.separator().classes("my-4")
        with ui.row().classes("w-full justify-between text-xs"):
            ui.link("Researcher Console (/admin)", "/admin").classes("text-slate-500 hover:text-slate-800")
            ui.link("Open Live Demo Mode", "/?demo=1").classes("text-indigo-600 hover:text-indigo-800 font-medium")


def _render_consent(session: SessionState, refresh) -> None:
    with ui.card().classes("w-full max-w-3xl my-6 p-6 border border-slate-200 shadow-md rounded-xl bg-white"):
        ui.label("Informed Consent").classes("text-2xl font-bold text-slate-800")
        ui.label(f"Participant ID: {session.participant_id}").classes("text-xs font-mono text-slate-500 mb-3")

        for heading, body in CONSENT_SECTIONS:
            with ui.column().classes("w-full gap-0.5 mb-3"):
                ui.label(heading).classes("text-sm font-semibold text-slate-800")
                ui.label(body).classes("text-sm text-slate-600 leading-relaxed")

        ui.separator().classes("my-3")
        agree_cb = ui.checkbox(
            "I have read the information above, understand my rights under RA 10173, and voluntarily agree to participate."
        ).classes("text-sm font-medium text-slate-800")
        cam_cb = ui.checkbox(
            "Optional: I allow local webcam gaze estimation (no video/images are ever stored; derived numbers only)."
        ).classes("text-sm text-slate-700")

        def proceed() -> None:
            if not agree_cb.value:
                ui.notify("Please check the consent box to continue.", type="warning")
                return
            session.consent_data = True
            session.consent_webcam = bool(cam_cb.value)
            if session.consent_webcam:
                VISION_TRACKER.start()
                VISION_TRACKER.reset(reset_calibration=True)
            session.log(
                "consent",
                vision_snap=_vision_snap_for(session),
                consent_data=True,
                consent_webcam=session.consent_webcam,
            )
            session.stage = "pretest"
            refresh()

        ui.button("Continue to Background & Pre-Test", on_click=proceed, color="primary").classes("mt-4")


def _render_pretest(session: SessionState, refresh) -> None:
    answers: dict[str, str] = {}
    se_answers: dict[str, int] = {}

    with ui.card().classes("w-full max-w-3xl my-6 p-6 border border-slate-200 shadow-md rounded-xl bg-white gap-4"):
        ui.label("Background & Quick C Pre-Test").classes("text-2xl font-bold text-slate-800")
        ui.label(
            "Answer honestly without external references. This helps us group responses by C programming background."
        ).classes("text-sm text-slate-600")

        ui.label("1. Programming Background").classes("text-base font-semibold text-slate-800 mt-2")
        course_sel = ui.select(COURSE_LEVEL_OPTIONS, label="Current C Course / Background").classes("w-full").props("outlined")
        years_num = ui.number(label="Approximate years of programming experience (e.g. 0.5, 2)", value=0.5, min=0, max=20, step=0.5).classes("w-full").props("outlined")

        ui.label("2. C Debugging Confidence (1 = Strongly Disagree, 7 = Strongly Agree)").classes("text-base font-semibold text-slate-800 mt-3")
        for item in SELF_EFFICACY_ITEMS:
            with ui.column().classes("w-full bg-slate-50 p-3 rounded border border-slate-200 gap-1"):
                ui.label(item["text"]).classes("text-sm text-slate-800")
                _likert_radio(se_answers, item["id"], "1 — Disagree", "7 — Agree")

        ui.label("3. Short C Knowledge Check (6 items)").classes("text-base font-semibold text-slate-800 mt-3")
        for item in PRETEST_ITEMS:
            with ui.column().classes("w-full bg-slate-50 p-3 rounded border border-slate-200 gap-1"):
                ui.markdown(item["prompt"]).classes("text-sm text-slate-800")
                r = ui.radio(item["options"]).props("dense")
                r.on_value_change(lambda e, pid=item["id"]: answers.__setitem__(pid, e.value) if e.value else None)

        def submit() -> None:
            if not course_sel.value:
                ui.notify("Please select your C course / background.", type="warning")
                return
            if len(se_answers) < len(SELF_EFFICACY_ITEMS):
                ui.notify("Please answer all 3 confidence ratings.", type="warning")
                return
            if len(answers) < len(PRETEST_ITEMS):
                ui.notify("Please answer all 6 C knowledge items.", type="warning")
                return
            session.submit_pretest(
                answers=answers,
                course_level=str(course_sel.value),
                years_coding=float(years_num.value or 0.0),
                self_efficacy=se_answers,
                counter=MANAGER.counter,
                vision_snap=_vision_snap_for(session),
            )
            refresh()

        ui.button("Submit & Continue", on_click=submit, color="primary").classes("mt-4")


def _render_calibration(session: SessionState, refresh, timers: list) -> None:
    calib_sec = float(CFG.get("vision", {}).get("calibration_sec", 5.0))
    VISION_TRACKER.start()
    VISION_TRACKER.begin_calibration()
    start_t = time.monotonic()
    done = {"flag": False}

    with ui.card().classes("w-full max-w-xl my-10 p-6 border border-slate-200 shadow-md rounded-xl bg-white items-center text-center gap-4"):
        ui.label("Quick Webcam Calibration (5 seconds)").classes("text-xl font-bold text-slate-800")
        ui.label(
            "Please sit comfortably and look directly at the center of this screen. "
            "No images or video are recorded."
        ).classes("text-sm text-slate-600")

        status_lbl = ui.label("Initializing camera...").classes("text-sm font-mono text-slate-700")
        bar = ui.linear_progress(value=0.0, show_value=False).classes("w-full")

        with ui.row().classes("gap-3 mt-2"):
            cont_btn = ui.button(
                "Continue to Practice Task",
                color="primary",
                on_click=lambda: (session.finish_calibration(_vision_snap_for(session), skipped=False), refresh()),
            )
            cont_btn.disable()
            ui.button(
                "Skip Calibration",
                on_click=lambda: (
                    VISION_TRACKER.finish_calibration(),
                    session.finish_calibration(_vision_snap_for(session), skipped=True),
                    refresh(),
                ),
            ).props("outline")

    def tick() -> None:
        if done["flag"]:
            return
        elapsed = time.monotonic() - start_t
        bar.set_value(min(1.0, elapsed / max(0.5, calib_sec)))
        snap = VISION_TRACKER.get_snapshot()
        if not snap.camera_ok:
            status_lbl.set_text(f"Camera unavailable ({snap.error or 'offline'}) — you may click Skip Calibration.")
        elif snap.face_detected:
            status_lbl.set_text(f"Face detected — keep looking at the screen ({max(0.0, calib_sec - elapsed):.1f}s)")
        else:
            status_lbl.set_text("Looking for face... center yourself in front of the camera.")
        if elapsed >= calib_sec:
            done["flag"] = True
            ok = VISION_TRACKER.finish_calibration()
            VISION_TRACKER.reset(reset_calibration=False)
            status_lbl.set_text(
                "Calibration complete!" if ok else "Calibration finished (camera fallback active)."
            )
            cont_btn.enable()

    timers.append(ui.timer(0.25, tick))


def _render_block_intro(session: SessionState, refresh) -> None:
    block_num = session.block_idx + 1
    pre_sam: dict[str, int] = {}

    with ui.card().classes("w-full max-w-2xl my-8 p-6 border border-slate-200 shadow-md rounded-xl bg-white gap-4"):
        ui.label(f"Block {block_num} of 3").classes("text-2xl font-bold text-slate-800")
        ui.label(
            f"You are about to begin Block {block_num}. It has 2 short C debugging tasks (up to "
            f"{session.time_limit_sec() // 60} minutes each). Please work without external websites or AI tools."
        ).classes("text-sm text-slate-600 leading-relaxed")
        ui.label(
            "An assistant is active during this block. You can mute or unmute it at any time using the toolbar button."
        ).classes("text-sm text-slate-600")

        ui.separator()
        ui.label("Quick Mood Check Before Starting").classes("text-base font-semibold text-slate-800")
        for item in SAM_ITEMS:
            with ui.column().classes("w-full bg-slate-50 p-3 rounded border border-slate-200 gap-1"):
                ui.label(item["text"]).classes("text-sm text-slate-800")
                _likert_radio(pre_sam, item["id"], item["low"], item["high"])

        def start_blk() -> None:
            if len(pre_sam) < len(SAM_ITEMS):
                ui.notify("Please complete both mood ratings first.", type="warning")
                return
            if session.consent_webcam:
                VISION_TRACKER.reset(reset_calibration=False)
            session.start_block_after_intro(pre_sam, vision_snap=_vision_snap_for(session))
            refresh()

        ui.button(f"Start Block {block_num}", on_click=start_blk, color="primary").classes("mt-2")


def _render_task_check(session: SessionState, refresh) -> None:
    rating = {"val": None}
    banner = (
        "Task Solved!" if session.task_solved
        else ("Time Limit Reached" if session.task_timed_out else "Task Skipped")
    )
    badge_cls = "text-emerald-700" if session.task_solved else "text-amber-700"

    with ui.card().classes("w-full max-w-xl my-10 p-6 border border-slate-200 shadow-md rounded-xl bg-white gap-4"):
        ui.label(banner).classes(f"text-xl font-bold {badge_cls}")
        ui.label("Quick check before moving on:").classes("text-sm text-slate-600")
        with ui.column().classes("w-full bg-slate-50 p-4 rounded border border-slate-200 gap-2"):
            ui.label("How frustrated did you feel during the task you just finished?").classes("text-sm font-medium text-slate-800")
            _likert_radio(rating, "val", "1 — Not at all", "7 — Extremely")

        def submit() -> None:
            if rating["val"] is None:
                ui.notify("Please select a rating from 1 to 7.", type="warning")
                return
            session.submit_task_check(int(rating["val"]), vision_snap=_vision_snap_for(session))
            refresh()

        ui.button("Continue", on_click=submit, color="primary").classes("mt-2")


def _render_block_survey(session: SessionState, refresh) -> None:
    block_num = session.block_idx + 1
    responses: dict[str, int] = {}
    expected_ids = [it["id"] for sec in BLOCK_SURVEY_SECTIONS for it in sec["items"]]

    with ui.card().classes("w-full max-w-3xl my-6 p-6 border border-slate-200 shadow-md rounded-xl bg-white gap-4"):
        ui.label(f"Block {block_num} Questionnaire").classes("text-2xl font-bold text-slate-800")
        ui.label(
            f"Please rate your experience with the Block {block_num} assistant and debugging tasks."
        ).classes("text-sm text-slate-600")

        for sec in BLOCK_SURVEY_SECTIONS:
            ui.separator().classes("my-1")
            ui.label(sec["title"]).classes("text-base font-semibold text-slate-800")
            for item in sec["items"]:
                with ui.column().classes("w-full bg-slate-50 p-3 rounded border border-slate-200 gap-1"):
                    ui.label(item["text"]).classes("text-sm text-slate-800")
                    _likert_radio(responses, item["id"], sec["scale_low"], sec["scale_high"])

        comment_box = ui.textarea(
            label=f"Optional: Any quick thoughts on the Block {block_num} assistant?"
        ).classes("w-full mt-2").props("outlined rows=2")

        def submit() -> None:
            missing = [k for k in expected_ids if k not in responses]
            if missing:
                ui.notify(f"Please answer all rating items ({len(missing)} remaining).", type="warning")
                return
            session.submit_block_survey(responses, comment=comment_box.value or "", vision_snap=_vision_snap_for(session))
            refresh()

        ui.button("Submit Block Questionnaire", on_click=submit, color="primary").classes("mt-3")


def _render_final_ranking(session: SessionState, refresh) -> None:
    opts = {
        "block_1": "Block 1 Assistant",
        "block_2": "Block 2 Assistant",
        "block_3": "Block 3 Assistant",
    }
    with ui.card().classes("w-full max-w-2xl my-8 p-6 border border-slate-200 shadow-md rounded-xl bg-white gap-4"):
        ui.label("Final Preference & Feedback").classes("text-2xl font-bold text-slate-800")
        ui.label(
            "Rank the three assistants you experienced from 1st (Most Preferred) to 3rd (Least Preferred)."
        ).classes("text-sm text-slate-600")

        r1 = ui.select(opts, label="1st Choice (Most Preferred)").classes("w-full").props("outlined")
        r2 = ui.select(opts, label="2nd Choice").classes("w-full").props("outlined")
        r3 = ui.select(opts, label="3rd Choice (Least Preferred)").classes("w-full").props("outlined")

        best_why = ui.textarea(label="Which assistant helped you most, and why?").classes("w-full").props("outlined rows=3")
        annoy_why = ui.textarea(label="Which assistant annoyed you or got in your way most, and why?").classes("w-full").props("outlined rows=3")

        def submit() -> None:
            vals = [r1.value, r2.value, r3.value]
            if any(v is None for v in vals) or len(set(vals)) != 3:
                ui.notify("Please assign each of Block 1, Block 2, and Block 3 to a distinct rank.", type="warning")
                return
            session.submit_final_ranking(
                ranking={"rank_1": r1.value, "rank_2": r2.value, "rank_3": r3.value},
                best_why=best_why.value or "",
                annoy_why=annoy_why.value or "",
                vision_snap=_vision_snap_for(session),
            )
            refresh()

        ui.button("Complete Study", on_click=submit, color="primary").classes("mt-3")


def _render_debrief(session: SessionState) -> None:
    if session.consent_webcam and VISION_TRACKER.running:
        VISION_TRACKER.stop()

    with ui.card().classes("w-full max-w-2xl my-8 p-6 border border-slate-200 shadow-md rounded-xl bg-white gap-4"):
        ui.label("Thank You — Study Debrief").classes("text-2xl font-bold text-emerald-700")
        ui.label(f"Participant ID: {session.participant_id}  ·  Session saved.").classes("text-xs font-mono text-slate-500")
        ui.label(
            "This study investigates 'When Empathy Annoys': whether explicit verbal sympathy "
            "(pep talks when you struggle) helps novice C learners while feeling intrusive or annoying "
            "to more experienced learners, compared to implicit readability adaptations (silently "
            "highlighting broken lines, simplifying compiler output, and dimming surrounding code)."
        ).classes("text-sm text-slate-700 leading-relaxed")

        ui.label("Conditions You Experienced:").classes("text-sm font-semibold text-slate-800 mt-1")
        with ui.column().classes("w-full gap-1.5 bg-slate-50 p-3 rounded border border-slate-200"):
            for i, cond in enumerate(session.condition_order, start=1):
                ui.label(f"Block {i}: {CONDITION_DEBRIEF_LABELS.get(cond, cond)}").classes("text-sm text-slate-700")

        ui.label(
            "Your data is stored under your pseudonymous Participant ID only. If you have any questions "
            "or wish to withdraw your data, please let the researcher know right now."
        ).classes("text-xs text-slate-500 mt-2")


# ---------------------------------------------------------------------------
# Main Coding Workspace (Practice, Study Task, and Live Demo Mode)
# ---------------------------------------------------------------------------

def _render_workspace(session: SessionState, refresh, timers: list) -> None:
    session.start_current_task(force=False)
    task = session.current_task()
    if task is None:
        ui.label("No task configured.").classes("text-rose-600 p-6")
        return

    cond = session.active_condition  # 'none' (practice), 'control', 'verbal', or 'implicit'
    is_practice = (not session.demo_mode) and (session.stage == "practice" or session.block_idx < 0)
    assistant_name = CFG.get("app", {}).get("assistant_name", "Debbie")
    client_tag = f"ed_{session.session_id}_{int(time.time() * 1000) % 100000}"

    # References updated dynamically by run/intervention handlers
    refs: dict = {"editor": None, "focus_chrome": [], "right_col": None, "output_box": None, "chat_box": None}

    def apply_focus_mode_chrome(level: int) -> None:
        in_focus = (cond == "implicit") and (level >= 3) and (not session.behavior.muted)
        for el in refs["focus_chrome"]:
            el.set_visibility(not in_focus)
        if refs["right_col"] is not None and cond == "implicit":
            refs["right_col"].set_visibility(not in_focus)
        if refs.get("focus_banner") is not None:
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
                ui.label("Click 'Compile & Run' (or press Ctrl+Enter) to test your code.").classes(
                    "text-sm text-slate-500 font-mono"
                )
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
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-2"):
                ui.label(tag_txt).classes(f"text-xs font-bold px-2.5 py-0.5 rounded border {tag_cls}")
                ui.label(f"{test_summary}  ·  {timing}").classes("text-xs font-mono text-slate-500")

            # Implicit Readability Adaptation (Severity >= 2): simplified plain-language error + diff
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
                    failed = res.get("failed_test") or {}
                    if outcome == "mismatch" and failed.get("visible") and failed.get("expected") is not None:
                        ui.html(build_diff_html(failed["expected"], failed.get("actual", "")), sanitize=False).classes("w-full")

            # Build raw text output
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
                ui.label(raw_text).classes(
                    "w-full whitespace-pre-wrap font-mono text-xs bg-slate-50 border border-slate-200 rounded p-3 text-slate-800 overflow-x-auto"
                )

    def render_assistant_panel() -> None:
        box = refs["chat_box"]
        if box is None:
            return
        box.clear()
        with box:
            if session.behavior.muted:
                ui.label(
                    "Assistant is muted for this block. Click 'Unmute Assistant' in the top bar to re-enable."
                ).classes("text-xs text-slate-500 italic")
                return
            visible_msgs = [m for m in session.chat_history if not m.get("dismissed")]
            if not visible_msgs:
                ui.label("Standing by while you debug.").classes("text-xs text-slate-500")
                return
            for idx, msg in enumerate(visible_msgs[-4:]):
                is_latest = idx == len(visible_msgs[-4:]) - 1
                with ui.card().classes("w-full p-3 bg-slate-50 border border-slate-200 shadow-none rounded-lg gap-1"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(assistant_name).classes("text-xs font-semibold text-slate-700")
                        if is_latest:
                            def dismiss(m=msg) -> None:
                                m["dismissed"] = True
                                lat_ms = (
                                    int((time.monotonic() - m["shown_mono"]) * 1000)
                                    if m.get("shown_mono")
                                    else None
                                )
                                session.log(
                                    "intervention_dismissed",
                                    vision_snap=_vision_snap_for(session),
                                    message_id=m.get("id"),
                                    dismiss_latency_ms=lat_ms,
                                )
                                render_assistant_panel()

                            ui.button("Dismiss", on_click=dismiss).props("flat dense size=xs color=grey")
                    ui.label(msg["text"]).classes("text-sm text-slate-800 leading-relaxed")

    def deliver_decision(decision: StruggleDecision, run_result: dict | None = None, explanation=None) -> None:
        if not decision.detected:
            return
        snap = _vision_snap_for(session)
        session.log(
            "struggle_detected",
            vision_snap=snap,
            trigger=decision.trigger,
            severity=decision.severity,
            target_line=decision.target_line,
            should_intervene=decision.should_intervene,
            suppressed_reason=decision.suppressed_reason,
            signals=decision.signals,
        )
        if not decision.should_intervene:
            return

        outcome = compute_adaptation(session, decision, run_result, explanation)
        now = time.monotonic()
        session.last_intervention_mono = now

        if outcome.condition in ("control", "verbal") and outcome.message_text:
            session.last_intervention_id = outcome.message_id
            session.chat_history.append({
                "id": outcome.message_id,
                "text": outcome.message_text,
                "shown_mono": now,
                "dismissed": False,
            })
            session.log(
                "intervention_shown",
                vision_snap=snap,
                trigger=outcome.trigger,
                severity=outcome.severity,
                target_line=outcome.target_line,
                message_id=outcome.message_id,
                message_text=outcome.message_text,
                adaptation_level=0,
            )
            render_assistant_panel()
        elif outcome.condition == "implicit":
            session.active_adaptation_level = outcome.adaptation_level
            session.active_highlight_line = outcome.target_line
            session.last_intervention_id = f"implicit:L{outcome.adaptation_level}"
            if refs["editor"] is not None:
                refs["editor"].apply_adaptation(outcome.adaptation_level, outcome.target_line)
            apply_focus_mode_chrome(outcome.adaptation_level)
            render_output_panel()
            session.log(
                "intervention_shown",
                vision_snap=snap,
                trigger=outcome.trigger,
                severity=outcome.severity,
                target_line=outcome.target_line,
                message_id=None,
                adaptation_level=outcome.adaptation_level,
            )

    def clear_implicit_ui(log_event_name: str | None = None) -> None:
        session.active_adaptation_level = 0
        session.active_highlight_line = None
        if refs["editor"] is not None:
            refs["editor"].apply_adaptation(0, None)
        apply_focus_mode_chrome(0)
        render_output_panel()
        if log_event_name:
            session.log(log_event_name, vision_snap=_vision_snap_for(session))

    async def handle_run(code_override: str | None = None) -> None:
        if session.paused:
            ui.notify("Session is paused by the researcher.", type="warning")
            return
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
        session.log(
            "run",
            vision_snap=_vision_snap_for(session),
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
            session.task_solved = True
            clear_implicit_ui()
            if not session.demo_mode and refs.get("next_btn") is not None:
                refs["next_btn"].set_visibility(True)
            ui.notify("All tests passed!", type="positive")
        else:
            render_output_panel()
            # Keep highlight synced to the latest error line if already in Implicit mode
            if cond == "implicit" and session.active_adaptation_level >= 1 and not session.behavior.muted:
                session.active_highlight_line = target_line
                if refs["editor"] is not None:
                    refs["editor"].apply_adaptation(session.active_adaptation_level, target_line)
            deliver_decision(decision, run_result=result, explanation=explanation)

    # ---------- Window Frame Layout ----------
    with ui.card().classes(
        "w-full max-w-[1520px] my-3 p-0 overflow-hidden border border-slate-300 shadow-lg rounded-xl bg-white"
    ):
        # Title bar
        with ui.row().classes("w-full items-center justify-between px-4 py-2.5 bg-slate-900 text-white flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2.5"):
                ui.element("span").classes("w-2.5 h-2.5 rounded-full bg-rose-400 inline-block")
                ui.element("span").classes("w-2.5 h-2.5 rounded-full bg-amber-400 inline-block")
                ui.element("span").classes("w-2.5 h-2.5 rounded-full bg-emerald-400 inline-block")
                ui.label("C Debugging Workspace").classes("text-sm font-semibold ml-1")

                if session.demo_mode:
                    stage_txt = "LIVE DEMO MODE"
                elif is_practice:
                    stage_txt = "Practice Task (No Assistant)"
                else:
                    stage_txt = f"Block {session.block_idx + 1} of 3 · Task {session.task_in_block + 1} of 2"
                ui.label(stage_txt).classes("text-xs px-2.5 py-0.5 rounded-full bg-slate-700 text-slate-200")

            with ui.row().classes("items-center gap-2"):
                # Camera status pill (only if opted in)
                cam_txt, cam_cls = _format_vision_badge(session)
                cam_badge = ui.label(cam_txt).classes(cam_cls)
                cam_badge.set_visibility(session.consent_webcam)
                if session.consent_webcam:
                    refs["focus_chrome"].append(cam_badge)

                # Countdown timer (study/practice only)
                timer_lbl = ui.label(_format_mmss(session.seconds_remaining())).classes(
                    "text-xs font-mono font-semibold px-2.5 py-1 rounded bg-slate-800 text-slate-100"
                )
                timer_lbl.set_visibility(not session.demo_mode)

                # Mute Assistant button (behavioral annoyance DV — present in ALL 3 study conditions & demo)
                if not is_practice:
                    def toggle_mute() -> None:
                        new_muted = not session.behavior.muted
                        session.behavior.set_muted(new_muted)
                        lat_ms = (
                            int((time.monotonic() - session.last_intervention_mono) * 1000)
                            if session.last_intervention_mono is not None
                            else None
                        )
                        session.log(
                            "assistant_muted" if new_muted else "assistant_unmuted",
                            vision_snap=_vision_snap_for(session),
                            ms_since_last_intervention=lat_ms,
                            last_intervention_id=session.last_intervention_id,
                        )
                        mute_btn.set_text("Unmute Assistant" if new_muted else "Mute Assistant")
                        if new_muted:
                            clear_implicit_ui()
                        render_assistant_panel()

                    mute_btn = ui.button(
                        "Unmute Assistant" if session.behavior.muted else "Mute Assistant",
                        on_click=toggle_mute,
                    ).props("flat dense size=sm color=white").classes("text-xs bg-slate-800 px-2.5 rounded")

                # Skip task button (study / practice)
                if not session.demo_mode:
                    def confirm_skip() -> None:
                        with ui.dialog() as dlg, ui.card().classes("p-5 max-w-sm"):
                            ui.label("Skip this task?").classes("text-base font-bold text-slate-800")
                            ui.label("You can skip without penalty if you feel stuck. Continue to the next step?").classes("text-sm text-slate-600")
                            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                                ui.button("Cancel", on_click=dlg.close).props("flat")
                                def do_skip() -> None:
                                    dlg.close()
                                    if refs["editor"]:
                                        refs["editor"].dispose()
                                    session.finish_current_task("skipped", vision_snap=_vision_snap_for(session))
                                    refresh()
                                ui.button("Skip Task", on_click=do_skip, color="warning")
                        dlg.open()

                    skip_btn = ui.button("Skip Task", on_click=confirm_skip).props("flat dense size=sm color=grey-4").classes("text-xs")
                    refs["focus_chrome"].append(skip_btn)

        # Demo-mode controls (NEVER shown to real study participants)
        if session.demo_mode:
            with ui.row().classes("w-full items-center justify-between px-4 py-2 bg-indigo-50 border-b border-indigo-200 flex-wrap gap-2"):
                with ui.row().classes("items-center gap-3 flex-wrap"):
                    ui.label("Demo Controls:").classes("text-xs font-bold uppercase tracking-wider text-indigo-800")
                    task_opts = {tid: f"{t.task_set}: {t.title}" for tid, t in TASKS.items()}
                    def on_demo_task(e) -> None:
                        if refs["editor"]:
                            refs["editor"].dispose()
                        session.demo_task_id = e.value
                        session.start_current_task(force=True)
                        refresh()
                    ui.select(task_opts, value=session.demo_task_id, on_change=on_demo_task).props("dense outlined").classes("w-56 bg-white")

                    def on_demo_cond(e) -> None:
                        if refs["editor"]:
                            refs["editor"].dispose()
                        session.demo_condition = e.value
                        session.chat_history.clear()
                        session.active_adaptation_level = 0
                        session.behavior.reset_block()
                        session.behavior.reset_task(time.monotonic(), focus_line=task.focus_line, reset_mute=True)
                        refresh()
                    ui.toggle(
                        {"control": "Control", "verbal": "Verbal Sympathy", "implicit": "Implicit Adaptation"},
                        value=session.demo_condition,
                        on_change=on_demo_cond,
                    ).props("dense")

                with ui.row().classes("items-center gap-1.5"):
                    def sim_level(sev: int) -> None:
                        line = (
                            session.last_explanation.target_line
                            if session.last_explanation and session.last_explanation.target_line
                            else task.focus_line
                        )
                        fake = StruggleDecision(
                            detected=True,
                            should_intervene=True,
                            trigger="guaranteed_first_error" if sev == 1 else "fail_streak",
                            severity=sev,
                            target_line=line,
                            signals={"demo_simulated": True},
                        )
                        if session.last_run_result is None:
                            # Run starter code once so simplified error card has real gcc output to simplify
                            res = compile_and_test(session.current_code, list(task.tests))
                            session.last_run_result = res
                            session.last_explanation = explain_result(res, session.current_code, task.focus_line)
                            if session.last_explanation and session.last_explanation.target_line:
                                fake.target_line = session.last_explanation.target_line
                        deliver_decision(fake, session.last_run_result, session.last_explanation)

                    ui.button("Trigger Sev 1", on_click=lambda: sim_level(1)).props("dense outline size=sm color=indigo")
                    ui.button("Trigger Sev 2", on_click=lambda: sim_level(2)).props("dense outline size=sm color=indigo")
                    ui.button("Trigger Sev 3", on_click=lambda: sim_level(3)).props("dense outline size=sm color=indigo")
                    ui.button("Reset UI", on_click=lambda: (clear_implicit_ui(), session.chat_history.clear(), render_assistant_panel())).props("dense flat size=sm color=grey")

        # Focus-mode subtle exit bar (only visible in Implicit Severity 3)
        focus_banner = ui.row().classes(
            "w-full items-center justify-between px-4 py-1.5 bg-blue-50 border-b border-blue-200 text-xs text-blue-900"
        )
        focus_banner.set_visibility(False)
        refs["focus_banner"] = focus_banner
        with focus_banner:
            ui.label("Focus view active around the highlighted line.")
            ui.button("Show full view", on_click=lambda: clear_implicit_ui("focus_view_exited")).props("flat dense size=xs color=primary")

        # Main workspace body (stacks vertically on narrow screens, side-by-side on desktop)
        with ui.row().classes("w-full gap-4 p-4 items-start flex-col lg:flex-row lg:flex-nowrap"):
            # Left column: Prompt + Editor + Controls + Output
            with ui.column().classes("w-full lg:flex-1 min-w-0 gap-3"):
                with ui.column().classes("w-full bg-slate-50 border border-slate-200 rounded-lg p-3 gap-1.5"):
                    ui.label(task.title).classes("text-base font-bold text-slate-800")
                    ui.label(task.prompt).classes("text-sm text-slate-700 whitespace-pre-line")
                    if task.sample:
                        with ui.row().classes("w-full gap-3 mt-1 flex-wrap"):
                            with ui.column().classes("flex-1 min-w-[160px] bg-white border border-slate-200 rounded p-2 gap-0.5"):
                                ui.label("Sample Input").classes("text-[11px] font-semibold uppercase text-slate-500")
                                ui.label(task.sample["stdin"].strip() or "(none)").classes("text-xs font-mono text-slate-800 whitespace-pre-wrap")
                            with ui.column().classes("flex-1 min-w-[160px] bg-white border border-slate-200 rounded p-2 gap-0.5"):
                                ui.label("Expected Output").classes("text-[11px] font-semibold uppercase text-slate-500")
                                ui.label(task.sample["expected"].strip()).classes("text-xs font-mono text-slate-800 whitespace-pre-wrap")

                # Monaco C Editor
                def on_edit(data: dict) -> None:
                    now = time.monotonic()
                    ins = int(data.get("inserted", 0))
                    dels = int(data.get("deleted", 0))
                    line = data.get("cursor_line")
                    session.current_code = data.get("code", session.current_code)
                    session.log(
                        "edit",
                        vision_snap=_vision_snap_for(session),
                        chars_inserted=ins,
                        chars_deleted=dels,
                        cursor_line=line,
                    )
                    dec = session.behavior.record_edit(now, ins, dels, cursor_line=line)
                    deliver_decision(dec, session.last_run_result, session.last_explanation)

                def on_undo(data: dict) -> None:
                    now = time.monotonic()
                    line = data.get("cursor_line")
                    session.current_code = data.get("code", session.current_code)
                    dec = session.behavior.record_undo(now, cursor_line=line)
                    session.log(
                        "undo",
                        vision_snap=_vision_snap_for(session),
                        cursor_line=line,
                        undos_in_window=dec.signals.get("undos_in_window"),
                    )
                    deliver_decision(dec, session.last_run_result, session.last_explanation)

                def on_redo(data: dict) -> None:
                    session.current_code = data.get("code", session.current_code)
                    session.log("redo", vision_snap=_vision_snap_for(session), cursor_line=data.get("cursor_line"))

                def on_paste(data: dict) -> None:
                    session.behavior.record_paste(time.monotonic(), int(data.get("length", 0)))
                    session.log(
                        "paste",
                        vision_snap=_vision_snap_for(session),
                        length=int(data.get("length", 0)),
                        cursor_line=data.get("cursor_line"),
                    )

                def on_blur() -> None:
                    session.behavior.record_blur(time.monotonic())
                    session.log("window_blur", vision_snap=_vision_snap_for(session))

                def on_focus() -> None:
                    session.log("window_focus", vision_snap=_vision_snap_for(session))

                def on_editor_ready() -> None:
                    if cond == "implicit" and session.active_adaptation_level > 0 and not session.behavior.muted:
                        editor.apply_adaptation(session.active_adaptation_level, session.active_highlight_line)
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

                # Action buttons
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2"):
                        run_btn = ui.button("Compile & Run", on_click=lambda: handle_run(), color="primary").props("icon=play_arrow")

                        def reset_starter() -> None:
                            session.current_code = task.starter_code
                            editor.set_code(task.starter_code)
                            session.log("code_reset", vision_snap=_vision_snap_for(session))
                            ui.notify("Starter code restored.", type="info")

                        ui.button("Reset Code", on_click=reset_starter).props("outline size=sm color=grey-7")
                        ui.label("Shortcut: Ctrl+Enter").classes("text-xs text-slate-400")

                    if not session.demo_mode:
                        def next_step() -> None:
                            editor.dispose()
                            session.finish_current_task("solved", vision_snap=_vision_snap_for(session))
                            refresh()

                        next_btn = ui.button("Continue to Next Step →", on_click=next_step, color="positive")
                        next_btn.set_visibility(session.task_solved)
                        refs["next_btn"] = next_btn

                # Compiler & Test Output card
                with ui.card().classes("w-full p-3 border border-slate-200 shadow-none rounded-lg"):
                    ui.label("Compiler & Test Output").classes("text-xs font-bold uppercase tracking-wider text-slate-500 mb-1")
                    output_box = ui.column().classes("w-full gap-1")
                    refs["output_box"] = output_box
                    render_output_panel()

            # Right column (Control & Verbal show Assistant panel; Implicit & Practice omit chat completely)
            if not is_practice and cond in ("control", "verbal"):
                with ui.column().classes("w-full lg:w-80 lg:shrink-0 gap-3") as rcol:
                    refs["right_col"] = rcol
                    with ui.card().classes("w-full p-4 border border-slate-200 shadow-none rounded-lg bg-white gap-3"):
                        with ui.row().classes("items-center gap-2.5"):
                            ui.avatar(assistant_name[0], color="primary", text_color="white", size="sm")
                            with ui.column().classes("gap-0"):
                                ui.label(assistant_name).classes("text-sm font-bold text-slate-800 leading-tight")
                                ui.label("Coding Assistant").classes("text-[11px] text-slate-500 leading-tight")
                        ui.separator()
                        chat_box = ui.column().classes("w-full gap-2")
                        refs["chat_box"] = chat_box
                        render_assistant_panel()

    # Periodic 1s timer: countdown + idle check + vision badge + focus relaxation
    timed_out_guard = {"done": False}

    def tick_workspace() -> None:
        if session.paused:
            return
        if session.consent_webcam:
            t_txt, t_cls = _format_vision_badge(session)
            cam_badge.set_text(t_txt)
            cam_badge.classes(replace=t_cls)

        if not session.demo_mode:
            rem = session.seconds_remaining()
            timer_lbl.set_text(_format_mmss(rem))
            if rem <= 60:
                timer_lbl.classes(replace="text-xs font-mono font-semibold px-2.5 py-1 rounded bg-amber-600 text-white")
            if rem <= 0 and not timed_out_guard["done"]:
                timed_out_guard["done"] = True
                if refs["editor"]:
                    refs["editor"].dispose()
                session.finish_current_task("timeout", vision_snap=_vision_snap_for(session))
                refresh()
                return

        now = time.monotonic()
        snap = _vision_snap_for(session)
        idle_dec = session.behavior.check_idle(now, vision_snapshot=snap)
        if idle_dec.detected:
            deliver_decision(idle_dec, session.last_run_result, session.last_explanation)

        if cond == "implicit" and session.active_adaptation_level > 0 and session.behavior.should_relax_adaptation(now):
            session.behavior.active_severity = 0
            clear_implicit_ui("adaptation_relaxed")

    timers.append(ui.timer(1.0, tick_workspace))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@ui.page("/")
def participant_page(sid: str | None = None, demo: int = 0) -> None:
    register_monaco_assets()

    session: SessionState | None = None
    if demo == 1:
        demo_sid = app.storage.user.get("demo_sid")
        session = MANAGER.get(demo_sid)
        if session is None or not session.demo_mode:
            session = MANAGER.create_session("DEMO", demo_mode=True)
            app.storage.user["demo_sid"] = session.session_id
    elif sid:
        session = MANAGER.get(sid)
        if session is not None:
            app.storage.user["session_id"] = sid
    else:
        saved_sid = app.storage.user.get("session_id")
        session = MANAGER.get(saved_sid)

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
                _render_landing()
            elif session.stage == "consent":
                _render_consent(session, refresh)
            elif session.stage == "pretest":
                _render_pretest(session, refresh)
            elif session.stage == "calibration":
                _render_calibration(session, refresh, active_timers)
            elif session.stage in ("practice", "task"):
                _render_workspace(session, refresh, active_timers)
            elif session.stage == "block_intro":
                _render_block_intro(session, refresh)
            elif session.stage == "task_check":
                _render_task_check(session, refresh)
            elif session.stage == "block_survey":
                _render_block_survey(session, refresh)
            elif session.stage == "final_ranking":
                _render_final_ranking(session, refresh)
            elif session.stage == "debrief":
                _render_debrief(session)

    refresh()


@ui.page("/admin")
def admin_page() -> None:
    expected_key = get_admin_key(CFG)

    with ui.column().classes("w-full min-h-screen items-center bg-slate-100 p-6"):
        root = ui.column().classes("w-full max-w-5xl gap-4")

    def render_admin() -> None:
        root.clear()
        authed = bool(app.storage.user.get("admin_ok"))
        with root:
            if not authed:
                with ui.card().classes("w-full max-w-md mx-auto mt-12 p-6 border border-slate-200 rounded-xl bg-white"):
                    ui.label("Researcher Console").classes("text-xl font-bold text-slate-800")
                    ui.label("Enter the researcher access key to manage study sessions.").classes("text-sm text-slate-500")
                    key_in = ui.input("Access Key", password=True, password_toggle_button=True).classes("w-full mt-3").props("outlined")

                    def unlock() -> None:
                        if (key_in.value or "") == expected_key:
                            app.storage.user["admin_ok"] = True
                            render_admin()
                        else:
                            ui.notify("Incorrect access key.", type="negative")

                    ui.button("Unlock", on_click=unlock, color="primary").classes("w-full mt-3")
                return

            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                with ui.column().classes("gap-0"):
                    ui.label("EMPATHY Researcher Console").classes("text-2xl font-bold text-slate-800")
                    ui.label(f"Config hash: {CONFIG_HASH}  ·  Git: {GIT_COMMIT}").classes("text-xs font-mono text-slate-500")
                with ui.row().classes("gap-2"):
                    ui.button("Open Live Demo Mode", on_click=lambda: ui.navigate.to("/?demo=1"), color="secondary").props("outline")
                    ui.button(
                        "Lock",
                        on_click=lambda: (app.storage.user.pop("admin_ok", None), render_admin()),
                    ).props("flat color=grey")

            # Create participant session
            with ui.card().classes("w-full p-5 border border-slate-200 rounded-xl bg-white gap-3"):
                ui.label("Create Participant Session").classes("text-base font-bold text-slate-800")
                with ui.row().classes("w-full items-end gap-3 flex-wrap"):
                    pid_in = ui.input("Participant ID (e.g. P001)").classes("w-52").props("outlined dense")
                    exp_sel = ui.select(
                        {
                            "auto": "Auto (classify from pre-test)",
                            "novice": "Novice (override)",
                            "intermediate": "Intermediate (override)",
                        },
                        value="auto",
                        label="Expertise Group",
                    ).classes("w-64").props("outlined dense")
                    created_box = ui.column().classes("w-full")

                    def create() -> None:
                        pid = (pid_in.value or "").strip()
                        if not pid:
                            ui.notify("Please enter a Participant ID.", type="warning")
                            return
                        sess = MANAGER.create_session(pid, expertise_group=str(exp_sel.value))
                        created_box.clear()
                        with created_box:
                            with ui.row().classes("w-full items-center justify-between bg-emerald-50 border border-emerald-200 rounded p-3 flex-wrap gap-2"):
                                sched = (
                                    f"Order: {' → '.join(sess.condition_order)} | Sets: {' → '.join(sess.task_set_order)}"
                                    if sess.condition_order
                                    else "Schedule will auto-assign upon pre-test completion."
                                )
                                ui.label(f"Created {sess.participant_id} · Code: {sess.session_id} · {sched}").classes("text-xs font-mono text-emerald-900")
                                ui.link(f"Open Participant View (/?sid={sess.session_id})", f"/?sid={sess.session_id}", new_tab=True).classes(
                                    "text-xs font-semibold text-indigo-700 underline"
                                )
                        pid_in.value = ""
                        render_sessions_table()

                    ui.button("Create Session", on_click=create, color="primary")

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

                                ui.button("Resume" if s.paused else "Pause", on_click=toggle_pause).props("dense outline size=xs")

            render_sessions_table()

            # Counterbalancing counts & saved logs
            with ui.card().classes("w-full p-5 border border-slate-200 rounded-xl bg-white gap-2"):
                ui.label("Counterbalancing & Saved Telemetry Files").classes("text-base font-bold text-slate-800")
                counts = MANAGER.counter._read().get("counts", {})
                ui.label(
                    f"Assigned schedules — Novice: {counts.get('novice', 0)} · Intermediate: {counts.get('intermediate', 0)}"
                ).classes("text-sm font-mono text-slate-700")
                RAW_DIR.mkdir(parents=True, exist_ok=True)
                files = sorted(RAW_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
                ui.label(f"Saved JSONL files in data/raw/: {len(files)}").classes("text-xs text-slate-500")
                for f in files[:15]:
                    ui.label(f"• {f.name} ({f.stat().st_size:,} bytes)").classes("text-xs font-mono text-slate-600")

    render_admin()


app.on_shutdown(VISION_TRACKER.stop)


def start_server() -> None:
    port = int(CFG.get("app", {}).get("port", 8081))
    title = CFG.get("app", {}).get("title", "C Debugging Study Workspace")
    secret = os.environ.get("EMPATHY_STORAGE_SECRET", "empathy-local-study-secret")
    ui.run(title=title, port=port, storage_secret=secret, reload=False)


if __name__ in {"__main__", "__mp_main__"}:
    start_server()
