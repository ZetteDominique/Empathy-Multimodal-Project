from collections import deque
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from nicegui import app, run, ui
from c_core.c_runner import compile_and_run_c
from c_core.tasks import CTask, active_tasks, evaluate_task
from modalities.audio_tracker import AudioTracker
from modalities.vision_tracker import VisionTracker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / 'telemetry_log.jsonl'
FACE_MODEL_PATH = PROJECT_ROOT / 'assets' / 'face_landmarker.task'

UNDO_WINDOW_SEC = 5.0
UNDO_BURST_THRESHOLD = 3
UNDO_COOLDOWN_SEC = 8.0

vision_tracker = VisionTracker(
    camera_index=0,
    poll_interval_sec=0.25,
    model_path=FACE_MODEL_PATH if FACE_MODEL_PATH.exists() else None,
)

audio_tracker = AudioTracker(
    device=None,
    sample_rate=16000,
    block_duration_sec=0.2,
    speech_rms_threshold=0.02,
)

state = {
    'last_activity': time.monotonic(),
    'idle_announced': False,
    'fail_streak': 0,
    'mode': 'sympathy',  # 'sympathy' or 'readability'
    'task_index': 0,
    'task_solved': False,
    'undo_timestamps': deque(),
    'last_undo_alert_at': -999.0,
}


def current_task() -> CTask:
    tasks = active_tasks()
    idx = max(0, min(int(state['task_index']), len(tasks) - 1))
    state['task_index'] = idx
    return tasks[idx]


def _vision_payload() -> dict:
    snap = vision_tracker.get_snapshot()
    return {
        'vision_camera_ok': snap.camera_ok,
        'face_detected': snap.face_detected,
        'looking_at_screen': snap.looking_at_screen,
        'head_yaw': snap.head_yaw,
        'head_pitch': snap.head_pitch,
        'gaze_away_sec': snap.gaze_away_sec,
        'current_gaze_away_sec': snap.current_gaze_away_sec,
        'longest_gaze_away_sec': snap.longest_gaze_away_sec,
        'gaze_away_streak_count': snap.gaze_away_streak_count,
    }


def _audio_payload() -> dict:
    snap = audio_tracker.get_snapshot()
    return {
        'mic_ok': snap.mic_ok,
        'speaking': snap.speaking,
        'rms_level': snap.rms_level,
        'speech_sec': snap.speech_sec,
        'silence_sec': snap.silence_sec,
    }


def _vision_status_lines() -> list[tuple[str, str]]:
    snap = vision_tracker.get_snapshot()
    if not snap.camera_ok:
        detail = f' ({snap.error})' if snap.error else ''
        return [(f'Status: Camera Offline{detail}', 'text-xs font-mono text-rose-600')]

    if not snap.face_detected:
        status_line = ('Status: No Face Detected', 'text-xs font-mono text-amber-700')
    elif snap.looking_at_screen:
        status_line = ('Status: Looking at Screen', 'text-xs font-mono text-emerald-700')
    else:
        status_line = ('Status: Looking Away', 'text-xs font-mono text-amber-700')

    neutral_cls = 'text-xs font-mono text-slate-700'
    return [
        status_line,
        (f'Away Total: {snap.gaze_away_sec:.1f}s', neutral_cls),
        (f'Current Streak: {snap.current_gaze_away_sec:.1f}s', neutral_cls),
        (f'Longest Streak: {snap.longest_gaze_away_sec:.1f}s', neutral_cls),
        (f'Streak Count: #{snap.gaze_away_streak_count}', neutral_cls),
        (f'Head Yaw: {snap.head_yaw:+.2f}', neutral_cls),
        (f'Head Pitch: {snap.head_pitch:+.2f}', neutral_cls),
    ]


def _audio_status_lines() -> list[tuple[str, str]]:
    snap = audio_tracker.get_snapshot()
    if not snap.mic_ok:
        detail = f' ({snap.error})' if snap.error else ''
        return [(f'Status: Mic Offline{detail}', 'text-xs font-mono text-rose-600')]

    state_label = 'Speaking' if snap.speaking else 'Quiet'
    state_cls = (
        'text-xs font-mono text-emerald-700'
        if snap.speaking
        else 'text-xs font-mono text-slate-700'
    )
    neutral_cls = 'text-xs font-mono text-slate-700'
    return [
        (f'Status: {state_label}', state_cls),
        (f'RMS Level: {snap.rms_level:.4f}', neutral_cls),
        (f'Speech Time: {snap.speech_sec:.1f}s', neutral_cls),
        (f'Silence Time: {snap.silence_sec:.1f}s', neutral_cls),
    ]


def log_event(event_type: str, **payload) -> None:
    task = current_task()
    record = {
        'ts_utc': datetime.now(timezone.utc).isoformat(),
        'event': event_type,
        'task_id': task.task_id,
        'mode': state['mode'],
        'fail_streak': state['fail_streak'],
        **_vision_payload(),
        **_audio_payload(),
        **payload,
    }
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')


def mark_activity() -> None:
    state['last_activity'] = time.monotonic()
    state['idle_announced'] = False


def sync_task_io(label_el: ui.label, task: CTask) -> None:
    parts: list[str] = []
    if task.stdin_data.strip():
        parts.append(f"Sample stdin:\n{task.stdin_data.strip()}")
    if task.expected_stdout.strip():
        parts.append(f"Expected stdout:\n{task.expected_stdout.strip()}")
    label_el.set_text('\n\n'.join(parts))
    label_el.set_visibility(bool(parts))


def apply_feedback(feedback_label: ui.label, reason: str, focus_line: int | None = None) -> None:
    if state['mode'] == 'sympathy':
        messages = {
            'fail_streak': 'Debugging streaks happen to everyone—take a breath, you got this!',
            'rapid_undo': 'Rewinding edits a lot? Totally normal when tracking down a tricky C bug—keep going!',
            'idle': 'Still thinking it through? Take your time—you can figure it out!',
        }
        feedback_label.set_text(messages.get(reason, 'Keep going—you got this!'))
    else:
        line_hint = f' around line {focus_line}' if focus_line else ''
        messages = {
            'fail_streak': f'Readability adaptation: focus on compiler/runtime output and check{line_hint}.',
            'rapid_undo': f'Readability adaptation: pause rapid edits and inspect logic{line_hint}.',
            'idle': f'Readability adaptation: review task input/output and inspect{line_hint}.',
        }
        feedback_label.set_text(
            messages.get(reason, f'Readability adaptation: inspect code{line_hint}.')
        )


def handle_undo_key(feedback_label: ui.label) -> None:
    now = time.monotonic()
    mark_activity()

    timestamps: deque[float] = state['undo_timestamps']
    timestamps.append(now)
    while timestamps and (now - timestamps[0]) > UNDO_WINDOW_SEC:
        timestamps.popleft()

    undo_count = len(timestamps)
    log_event('undo_key', undos_in_window=undo_count, window_sec=UNDO_WINDOW_SEC)

    if (
        undo_count >= UNDO_BURST_THRESHOLD
        and (now - state['last_undo_alert_at']) >= UNDO_COOLDOWN_SEC
    ):
        state['last_undo_alert_at'] = now
        task = current_task()
        log_event(
            'struggle_trigger',
            trigger='rapid_undo',
            undos_in_window=undo_count,
            window_sec=UNDO_WINDOW_SEC,
            line=task.focus_line,
        )
        apply_feedback(feedback_label, 'rapid_undo', focus_line=task.focus_line)


async def handle_run(
    code: str,
    run_btn: ui.button,
    output_label: ui.label,
    feedback_label: ui.label,
) -> None:
    mark_activity()
    run_btn.disable()
    output_label.set_text('Compiling and running...')
    task = current_task()
    try:
        result = await run.io_bound(compile_and_run_c, code, task.stdin_data)
    finally:
        run_btn.enable()

    compile_ms = result.get('compile_ms', 0.0)
    run_ms = result.get('run_ms', 0.0)
    timing_summary = (
        f"Compile: {compile_ms:.1f}ms"
        if result['stage'] == 'compile'
        else f"Compile: {compile_ms:.1f}ms | Run: {run_ms:.1f}ms"
    )

    if not result['ok']:
        state['fail_streak'] += 1
        detail = result['output'].strip() or f"(Process exited with code {result['returncode']} and no output)"
        log_event(
            'run_failure',
            stage=result['stage'],
            returncode=result['returncode'],
            line=result['line'],
            compile_ms=compile_ms,
            run_ms=run_ms,
        )
        output_label.set_text(
            f"[{result['stage']} failed | streak: {state['fail_streak']} | {timing_summary}]\n{detail}"
        )
        if state['fail_streak'] >= 2:
            target_line = result['line'] or task.focus_line
            log_event('struggle_trigger', trigger='fail_streak', line=target_line)
            apply_feedback(feedback_label, 'fail_streak', focus_line=target_line)
        return

    passed, test_msg = evaluate_task(task, result['output'])
    prog_out = result['output'] or '(Program exited with code 0 and no output)'
    warning_block = f"[-Wall Warnings]\n{result['warnings']}\n\n" if result.get('warnings') else ''

    if task.difficulty == 'blank':
        state['fail_streak'] = 0
        log_event('sandbox_run', compile_ms=compile_ms, run_ms=run_ms)
        output_label.set_text(
            f"{warning_block}[Program Output]\n{prog_out}\n\n[Timing]\n{timing_summary}\n\n[Run Info]\n{test_msg}"
        )
        feedback_label.set_text(f'Sandbox {timing_summary}.')
        return

    if passed:
        state['fail_streak'] = 0
        first_solve = not state['task_solved']
        state['task_solved'] = True
        log_event(
            'task_solved',
            first_solve=first_solve,
            compile_ms=compile_ms,
            run_ms=run_ms,
        )
        output_label.set_text(
            f"{warning_block}[Program Output]\n{prog_out}\n\n[Timing]\n{timing_summary}\n\n[Test Result]\n{test_msg}"
        )
        feedback_label.set_text(f'Task passed ({timing_summary}).')
    else:
        state['fail_streak'] += 1
        log_event('test_mismatch', compile_ms=compile_ms, run_ms=run_ms)
        output_label.set_text(
            f"{warning_block}[Program Output]\n{prog_out}\n\n[Timing]\n{timing_summary}\n\n[Test Result]\n{test_msg}"
        )
        if state['fail_streak'] >= 2:
            log_event('struggle_trigger', trigger='fail_streak', line=task.focus_line)
            apply_feedback(feedback_label, 'fail_streak', focus_line=task.focus_line)


def _start_trackers() -> None:
    vision_tracker.start()
    audio_tracker.start()


def _stop_trackers() -> None:
    vision_tracker.stop()
    audio_tracker.stop()


@ui.page('/')
def main_page() -> None:
    initial_task = current_task()
    state['task_solved'] = False
    state['fail_streak'] = 0
    state['undo_timestamps'].clear()
    tasks = active_tasks()
    task_options = {idx: t.title for idx, t in enumerate(tasks)}

    with ui.column().classes('w-full min-h-screen items-center justify-start bg-slate-100 p-4'):
        # Main Window Container
        with ui.card().classes(
            'w-full max-w-[1600px] p-0 overflow-hidden border border-slate-300 shadow-lg rounded-xl bg-white'
        ):
            # Window Title Bar
            with ui.row().classes(
                'w-full items-center justify-between px-4 py-2.5 bg-slate-800 text-white'
            ):
                with ui.row().classes('items-center gap-2'):
                    ui.element('span').classes('w-3 h-3 rounded-full bg-red-400 inline-block')
                    ui.element('span').classes('w-3 h-3 rounded-full bg-amber-400 inline-block')
                    ui.element('span').classes('w-3 h-3 rounded-full bg-emerald-400 inline-block')
                    ui.label('C Debugging Workspace').classes('text-base font-semibold ml-2')

                ui.label('EMPATHY Experiment').classes('text-xs uppercase tracking-wider text-slate-300')

            # Window Body Container
            with ui.row().classes('w-full gap-4 p-4 items-start'):
                # Left Main Area: Task + Editor + Controls + Compiler Output at Bottom
                with ui.column().classes('flex-1 min-w-[320px] gap-3'):
                    task_select = ui.select(
                        task_options,
                        value=state['task_index'],
                        label='Debugging Task',
                    ).classes('w-full')

                    task_prompt = ui.label(initial_task.prompt).classes(
                        'text-sm text-slate-700 bg-slate-50 p-3 rounded border border-slate-200'
                    )
                    task_io = ui.label('').classes(
                        'text-xs font-mono text-slate-600 bg-slate-50 p-2.5 rounded '
                        'border border-slate-200 whitespace-pre-wrap'
                    )
                    sync_task_io(task_io, initial_task)

                    editor = ui.textarea(
                        label='C Code',
                        value=initial_task.starter_code,
                        on_change=lambda _: mark_activity(),
                    ).classes('w-full font-mono border border-slate-200 rounded').props(
                        'rows=12 outlined spellcheck="false" autocomplete="off" '
                        'autocorrect="off" autocapitalize="off"'
                    )

                    editor.on(
                        'mount',
                        f'''() => {{
                            const root = getElement({editor.id}).$el;
                            const ta = root ? root.querySelector('textarea') : null;
                            if (!ta || ta.dataset.tabBound === '1') return;
                            ta.dataset.tabBound = '1';
                            ta.addEventListener('keydown', (e) => {{
                                if (e.key === 'Tab' && !e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey) {{
                                    e.preventDefault();
                                    e.stopPropagation();
                                    const start = ta.selectionStart ?? ta.value.length;
                                    const end = ta.selectionEnd ?? ta.value.length;
                                    const indent = '    ';
                                    if (typeof document.execCommand === 'function') {{
                                        document.execCommand('insertText', false, indent);
                                    }} else {{
                                        const setter = Object.getOwnPropertyDescriptor(
                                            window.HTMLTextAreaElement.prototype,
                                            'value'
                                        )?.set;
                                        const nextVal = ta.value.slice(0, start) + indent + ta.value.slice(end);
                                        if (setter) setter.call(ta, nextVal);
                                        else ta.value = nextVal;
                                        ta.selectionStart = ta.selectionEnd = start + indent.length;
                                        ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
                                    }}
                                }}
                            }}, true);
                        }}''',
                    )
                    editor.on('keydown.ctrl.z', lambda _: handle_undo_key(feedback))
                    editor.on('keydown.meta.z', lambda _: handle_undo_key(feedback))

                    def on_task_change(e) -> None:
                        state['task_index'] = int(e.value)
                        new_task = current_task()
                        state['task_solved'] = False
                        state['fail_streak'] = 0
                        state['undo_timestamps'].clear()
                        mark_activity()
                        task_prompt.set_text(new_task.prompt)
                        sync_task_io(task_io, new_task)
                        editor.set_value(new_task.starter_code)
                        editor.update()
                        output.set_text('Ready.')
                        feedback.set_text('New task loaded.')
                        log_event('task_start', difficulty=new_task.difficulty)

                    task_select.on_value_change(on_task_change)

                    with ui.row().classes('w-full gap-2 items-center justify-between flex-wrap'):
                        run_btn = ui.button('Compile & Run', color='primary')
                        ui.toggle(
                            {'sympathy': 'Verbal Sympathy', 'readability': 'Readability Adaptation'},
                            value=state['mode'],
                            on_change=lambda e: (
                                state.update({'mode': e.value}),
                                log_event('mode_change', new_mode=e.value),
                            ),
                        )

                    # Compiler / Program Output at the Bottom
                    with ui.card().classes('w-full border border-slate-200 shadow-none'):
                        ui.label('Compiler / Program Output').classes('font-semibold text-slate-800')
                        output = ui.label('Ready.').classes(
                            'w-full whitespace-pre-wrap font-mono text-sm text-slate-700 overflow-x-auto'
                        )

                # Right Side Panel: Sensors + Assistant / Adaptation
                with ui.column().classes('w-full md:w-96 gap-3'):
                    with ui.card().classes('w-full border border-slate-200 shadow-none bg-slate-50 gap-2'):
                        ui.label('Sensors').classes(
                            'text-xs font-semibold uppercase tracking-wider text-slate-500'
                        )

                        with ui.column().classes('w-full gap-0.5') as vision_box:
                            ui.label('Vision').classes(
                                'text-[11px] font-semibold uppercase tracking-wide text-slate-500'
                            )
                            vision_labels: list[ui.label] = []
                            for text, cls in _vision_status_lines():
                                vision_labels.append(ui.label(text).classes(cls))

                        ui.separator().classes('my-1')

                        with ui.column().classes('w-full gap-0.5') as audio_box:
                            ui.label('Audio').classes(
                                'text-[11px] font-semibold uppercase tracking-wide text-slate-500'
                            )
                            audio_labels: list[ui.label] = []
                            for text, cls in _audio_status_lines():
                                audio_labels.append(ui.label(text).classes(cls))

                    with ui.card().classes('w-full border border-slate-200 shadow-none'):
                        ui.label('Assistant / Adaptation').classes('font-semibold text-slate-800')
                        feedback = ui.label('No struggle trigger yet.').classes('text-sm text-slate-700')

            run_btn.on_click(
                lambda: handle_run(editor.value or '', run_btn, output, feedback)
            )
            log_event('task_start', difficulty=initial_task.difficulty)

    def _sync_vertical_labels(
        container: ui.column,
        heading: str,
        labels: list[ui.label],
        lines: list[tuple[str, str]],
    ) -> list[ui.label]:
        if len(labels) != len(lines):
            container.clear()
            with container:
                ui.label(heading).classes(
                    'text-[11px] font-semibold uppercase tracking-wide text-slate-500'
                )
                return [ui.label(text).classes(cls) for text, cls in lines]
        for lbl, (text, cls) in zip(labels, lines):
            lbl.set_text(text)
            lbl.classes(replace=cls)
        return labels

    def refresh_sensors_ui() -> None:
        nonlocal vision_labels, audio_labels
        vision_labels = _sync_vertical_labels(
            vision_box, 'Vision', vision_labels, _vision_status_lines()
        )
        audio_labels = _sync_vertical_labels(
            audio_box, 'Audio', audio_labels, _audio_status_lines()
        )

    def poll_idle() -> None:
        idle_sec = time.monotonic() - state['last_activity']
        if idle_sec >= 15 and not state['idle_announced']:
            state['idle_announced'] = True
            task = current_task()
            snap = vision_tracker.get_snapshot()
            log_event(
                'struggle_trigger',
                trigger='idle',
                idle_sec=round(idle_sec, 1),
                line=task.focus_line,
            )
            apply_feedback(feedback, 'idle', focus_line=task.focus_line)
            if (
                snap.camera_ok
                and snap.face_detected
                and not snap.looking_at_screen
                and state['mode'] == 'sympathy'
            ):
                feedback.set_text('Looked away to think it over? Take your time—you got this!')

    sensor_timer = ui.timer(0.5, refresh_sensors_ui)
    idle_timer = ui.timer(1.0, poll_idle)

    def cleanup_client_timers() -> None:
        sensor_timer.cancel()
        idle_timer.cancel()

    ui.context.client.on_disconnect(cleanup_client_timers)


app.on_startup(_start_trackers)
app.on_shutdown(_stop_trackers)
ui.run(title='EMPATHY C Prototype', port=8081)