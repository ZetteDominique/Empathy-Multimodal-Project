from collections import deque
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from nicegui import run, ui
from c_runner import compile_and_run_c
from tasks import TASKS, CTask, evaluate_task

LOG_PATH = Path('telemetry_log.jsonl')

UNDO_WINDOW_SEC = 5.0
UNDO_BURST_THRESHOLD = 3
UNDO_COOLDOWN_SEC = 8.0

state = {
    'last_activity': time.monotonic(),
    'idle_announced': False,
    'fail_streak': 0,
    'mode': 'sympathy',  # 'sympathy' or 'readability'
    'task_index': 0,
    'task_started_at': time.monotonic(),
    'task_solved': False,
    'undo_timestamps': deque(),
    'last_undo_alert_at': -999.0,
}


def current_task() -> CTask:
    return TASKS[state['task_index']]


def log_event(event_type: str, **payload) -> None:
    task = current_task()
    record = {
        'ts_utc': datetime.now(timezone.utc).isoformat(),
        'event': event_type,
        'task_id': task.task_id,
        'mode': state['mode'],
        'fail_streak': state['fail_streak'],
        **payload,
    }
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')


def mark_activity() -> None:
    state['last_activity'] = time.monotonic()
    state['idle_announced'] = False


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

    if not result['ok']:
        state['fail_streak'] += 1
        detail = result['output'].strip() or f"(Process exited with code {result['returncode']} and no output)"
        log_event(
            'run_failure',
            stage=result['stage'],
            returncode=result['returncode'],
            line=result['line'],
        )
        output_label.set_text(
            f"[{result['stage']} failed | streak: {state['fail_streak']}]\n{detail}"
        )
        if state['fail_streak'] >= 2:
            target_line = result['line'] or task.focus_line
            log_event('struggle_trigger', trigger='fail_streak', line=target_line)
            apply_feedback(feedback_label, 'fail_streak', focus_line=target_line)
        return

    passed, test_msg = evaluate_task(task, result['output'])
    prog_out = result['output'] or '(Program exited with code 0 and no output)'
    warning_block = f"[-Wall Warnings]\n{result['warnings']}\n\n" if result.get('warnings') else ''

    if passed:
        state['fail_streak'] = 0
        elapsed = round(time.monotonic() - state['task_started_at'], 2)
        first_solve = not state['task_solved']
        state['task_solved'] = True
        log_event('task_solved', elapsed_sec=elapsed, first_solve=first_solve)
        output_label.set_text(f"{warning_block}[Program Output]\n{prog_out}\n\n[Test Result]\n{test_msg}")
        feedback_label.set_text(f'Task passed in {elapsed}s.')
    else:
        state['fail_streak'] += 1
        log_event('test_mismatch', elapsed_sec=round(time.monotonic() - state['task_started_at'], 2))
        output_label.set_text(f"{warning_block}[Program Output]\n{prog_out}\n\n[Test Result]\n{test_msg}")
        if state['fail_streak'] >= 2:
            log_event('struggle_trigger', trigger='fail_streak', line=task.focus_line)
            apply_feedback(feedback_label, 'fail_streak', focus_line=task.focus_line)


@ui.page('/')
def main_page() -> None:
    initial_task = current_task()
    state['task_started_at'] = time.monotonic()
    state['task_solved'] = False
    state['fail_streak'] = 0
    state['undo_timestamps'].clear()

    with ui.column().classes('w-full min-h-screen items-center justify-start bg-slate-100 p-4'):
        # Main Window Container
        with ui.card().classes(
            'w-full max-w-6xl p-0 overflow-hidden border border-slate-300 shadow-lg rounded-xl bg-white'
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
                    task_options = {idx: t.title for idx, t in enumerate(TASKS)}
                    task_select = ui.select(
                        task_options,
                        value=state['task_index'],
                        label='Debugging Task',
                    ).classes('w-full')

                    task_prompt = ui.label(initial_task.prompt).classes(
                        'text-sm text-slate-700 bg-slate-50 p-3 rounded border border-slate-200'
                    )
                    task_io = ui.label(
                        f"Sample stdin:\n{initial_task.stdin_data.strip()}\n"
                        f"Expected stdout:\n{initial_task.expected_stdout.strip()}"
                    ).classes(
                        'text-xs font-mono text-slate-600 bg-slate-50 p-2.5 rounded '
                        'border border-slate-200 whitespace-pre-wrap'
                    )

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
                        state['task_started_at'] = time.monotonic()
                        state['task_solved'] = False
                        state['fail_streak'] = 0
                        state['undo_timestamps'].clear()
                        mark_activity()
                        task_prompt.set_text(new_task.prompt)
                        task_io.set_text(
                            f"Sample stdin:\n{new_task.stdin_data.strip()}\n"
                            f"Expected stdout:\n{new_task.expected_stdout.strip()}"
                        )
                        editor.value = new_task.starter_code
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

                # Right Side Panel: Assistant / Adaptation
                with ui.column().classes('w-full md:w-96 gap-3'):
                    with ui.card().classes('w-full border border-slate-200 shadow-none'):
                        ui.label('Assistant / Adaptation').classes('font-semibold text-slate-800')
                        feedback = ui.label('No struggle trigger yet.').classes('text-sm text-slate-700')

            run_btn.on_click(
                lambda: handle_run(editor.value or '', run_btn, output, feedback)
            )
            log_event('task_start', difficulty=initial_task.difficulty)

    def poll_idle() -> None:
        idle_sec = time.monotonic() - state['last_activity']
        if idle_sec >= 15 and not state['idle_announced']:
            state['idle_announced'] = True
            task = current_task()
            log_event(
                'struggle_trigger',
                trigger='idle',
                idle_sec=round(idle_sec, 1),
                line=task.focus_line,
            )
            apply_feedback(feedback, 'idle', focus_line=task.focus_line)

    ui.timer(1.0, poll_idle)


ui.run(title='EMPATHY C Prototype', port=8081)