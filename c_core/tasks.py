"""Load debugging tasks from the tasks/ folder.

Each task folder contains:
  meta.txt     key=value lines: task_id, title, set (practice|A|B|C|sandbox), focus_line, bug_types
  prompt.txt   instructions shown to the participant
  starter.c    buggy starting code shown in the editor
  solution.c   reference fix (never shown; used by tests to validate the task)
  tests/NN.in + tests/NN.out   test cases; 01 is the visible sample, the rest are hidden
"""
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = PROJECT_ROOT / "tasks"


@dataclass(frozen=True)
class CTask:
    task_id: str
    title: str
    task_set: str
    prompt: str
    starter_code: str
    focus_line: int | None
    bug_types: tuple[str, ...] = ()
    hint: str = ""
    deep_hint: str = ""
    tests: tuple[dict, ...] = field(default_factory=tuple)
    folder: Path | None = None

    @property
    def sample(self) -> dict | None:
        return self.tests[0] if self.tests else None


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n") if path.exists() else ""


def _parse_meta(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for raw in _read(path).splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            data[key.strip()] = value.strip()
    return data


def _load_tests(folder: Path) -> tuple[dict, ...]:
    tests_dir = folder / "tests"
    if not tests_dir.exists():
        return ()
    cases = []
    for i, inp in enumerate(sorted(tests_dir.glob("*.in"))):
        cases.append({
            "name": "sample" if i == 0 else f"hidden {i}",
            "stdin": _read(inp),
            "expected": _read(inp.with_suffix(".out")),
            "visible": i == 0,
        })
    return tuple(cases)


def load_tasks(tasks_dir: Path = TASKS_DIR) -> dict[str, CTask]:
    tasks: dict[str, CTask] = {}
    if not tasks_dir.exists():
        return tasks
    for folder in sorted(p for p in tasks_dir.iterdir() if p.is_dir()):
        meta = _parse_meta(folder / "meta.txt")
        if not meta.get("task_id") or not meta.get("title"):
            continue
        focus = meta.get("focus_line", "")
        tasks[meta["task_id"]] = CTask(
            task_id=meta["task_id"],
            title=meta["title"],
            task_set=meta.get("set", "sandbox"),
            prompt=_read(folder / "prompt.txt").strip(),
            starter_code=_read(folder / "starter.c"),
            focus_line=int(focus) if focus.isdigit() else None,
            bug_types=tuple(b for b in meta.get("bug_types", "").split(",") if b),
            hint=meta.get("hint", "").strip(),
            deep_hint=meta.get("deep_hint", "").strip(),
            tests=_load_tests(folder),
            folder=folder,
        )
    return tasks


TASKS: dict[str, CTask] = load_tasks()


def tasks_in_set(task_set: str) -> list[CTask]:
    return [t for t in TASKS.values() if t.task_set == task_set]
