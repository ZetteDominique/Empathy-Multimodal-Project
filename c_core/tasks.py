from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CTask:
    task_id: str
    title: str
    difficulty: str  # 'blank', 'novice', or 'intermediate'
    prompt: str
    starter_code: str
    stdin_data: str
    expected_stdout: str
    focus_line: int | None


FALLBACK_TASKS: list[CTask] = [
    CTask(
        task_id='task_0_blank',
        title='0. Blank C Sandbox',
        difficulty='blank',
        prompt='Freeform C coding and debugging workspace. No task folders loaded.',
        starter_code='#include <stdio.h>\n\nint main(void) {\n    return 0;\n}\n',
        stdin_data='',
        expected_stdout='',
        focus_line=None,
    )
]


def _read_optional_txt(path: Path) -> str:
    if not path.exists():
        return ''
    return path.read_text(encoding='utf-8').replace('\r\n', '\n')


def _parse_meta_txt(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for raw_line in _read_optional_txt(path).splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        data[key.strip()] = value.strip()
    return data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_tasks_from_dir(tasks_dir: Path = PROJECT_ROOT / 'tasks') -> list[CTask]:
    if not tasks_dir.exists():
        return []

    loaded: list[CTask] = []
    for folder in sorted(p for p in tasks_dir.iterdir() if p.is_dir()):
        meta_path = folder / 'meta.txt'
        if not meta_path.exists():
            continue

        meta = _parse_meta_txt(meta_path)
        task_id = meta.get('task_id')
        title = meta.get('title')
        if not task_id or not title:
            continue

        focus_raw = meta.get('focus_line', '')
        focus_line = int(focus_raw) if focus_raw.isdigit() else None

        loaded.append(
            CTask(
                task_id=task_id,
                title=title,
                difficulty=meta.get('difficulty', 'novice'),
                prompt=_read_optional_txt(folder / 'prompt.txt').strip(),
                starter_code=_read_optional_txt(folder / 'starter.txt'),
                stdin_data=_read_optional_txt(folder / 'stdin.txt'),
                expected_stdout=_read_optional_txt(folder / 'expected.txt'),
                focus_line=focus_line,
            )
        )
    return loaded


TASKS: list[CTask] = load_tasks_from_dir()


def active_tasks() -> list[CTask]:
    return TASKS if TASKS else FALLBACK_TASKS


def normalize_output(text: str) -> str:
    return '\n'.join(line.rstrip() for line in text.replace('\r\n', '\n').strip().splitlines())


def evaluate_task(task: CTask, actual_stdout: str) -> tuple[bool, str]:
    if task.expected_stdout.strip() == '':
        return True, 'Freeform task executed (no expected test output configured).'
    actual_norm = normalize_output(actual_stdout)
    expected_norm = normalize_output(task.expected_stdout)
    if actual_norm == expected_norm:
        return True, f'Test passed! Expected: {expected_norm!r} | Got: {actual_norm!r}'
    return False, f'Test mismatch. Expected: {expected_norm!r} | Got: {actual_norm!r}'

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