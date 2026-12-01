from dataclasses import dataclass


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


TASKS: list[CTask] = [
    CTask(
        task_id='task_0_blank',
        title='0. Blank C Sandbox',
        difficulty='blank',
        prompt='Freeform C coding and debugging workspace. Edit or run your C code with gcc -Wall.',
        starter_code=(
            '#include <stdio.h>\n\n'
            'int main(){\n'
            '    printf("Hello World!");\n\n'
            '    return 0;\n'
            '}\n'
        ),
        stdin_data='',
        expected_stdout='',
        focus_line=None,
    ),
    CTask(
        task_id='task_1_off_by_one',
        title='1. Array Sum Off-By-One',
        difficulty='novice',
        prompt=(
            'Read N integers and print their sum. Fix the loop/indexing bug so it '
            'sums all N elements without reading out of bounds or miscounting.'
        ),
        starter_code='',
        stdin_data='4\n10 20 30 40\n',
        expected_stdout='100\n',
        focus_line=9,
    ),
    CTask(
        task_id='task_2_average_type',
        title='2. Integer Division in Average',
        difficulty='intermediate',
        prompt=(
            'Read N integers and print their average formatted to 2 decimal places '
            '(%.2f). Fix why the average loses fractional precision.'
        ),
        starter_code='',
        stdin_data='3\n5 6 8\n',
        expected_stdout='6.33\n',
        focus_line=10,
    ),
]


def normalize_output(text: str) -> str:
    return '\n'.join(line.rstrip() for line in text.replace('\r\n', '\n').strip().splitlines())


def evaluate_task(task: CTask, actual_stdout: str) -> tuple[bool, str]:
    if task.expected_stdout == '':
        return True, 'Freeform task executed (no expected test output configured).'
    actual_norm = normalize_output(actual_stdout)
    expected_norm = normalize_output(task.expected_stdout)
    if actual_norm == expected_norm:
        return True, f'Test passed! Expected: {expected_norm!r} | Got: {actual_norm!r}'
    return False, f'Test mismatch. Expected: {expected_norm!r} | Got: {actual_norm!r}'