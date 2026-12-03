"""Tests for C task bank, multi-test runner, and rule-based gcc explainer."""
from c_core.c_runner import compile_and_test, normalize_output
from c_core.gcc_explainer import explain_compile, explain_result
from c_core.tasks import TASKS, tasks_in_set


def test_task_sets_complete() -> None:
    assert "practice_larger" in TASKS
    for set_name in ("A", "B", "C"):
        items = tasks_in_set(set_name)
        assert len(items) == 2, f"Expected 2 tasks in set {set_name}"
        for t in items:
            assert t.starter_code.strip(), f"{t.task_id} starter.c is empty"
            assert t.focus_line is not None
            assert 1 <= t.focus_line <= len(t.starter_code.splitlines())
            assert len(t.tests) >= 3, f"{t.task_id} should have visible + hidden tests"
            assert t.tests[0]["visible"] is True
            assert all(not tc["visible"] for tc in t.tests[1:])


def test_every_study_starter_fails_and_solution_passes() -> None:
    for tid, task in TASKS.items():
        if task.task_set == "sandbox":
            continue
        r_start = compile_and_test(task.starter_code, list(task.tests))
        assert r_start["outcome"] != "pass", f"{tid} starter should contain seeded bugs"

        sol_path = task.folder / "solution.c"
        assert sol_path.exists(), f"{tid} missing solution.c"
        r_sol = compile_and_test(sol_path.read_text(encoding="utf-8"), list(task.tests))
        assert r_sol["outcome"] == "pass", f"{tid} solution failed: {r_sol}"
        assert r_sol["tests_passed"] == len(task.tests)


def test_gcc_explainer_previous_line_semicolon() -> None:
    task = TASKS["A1_array_sum"]
    res = compile_and_test(task.starter_code, list(task.tests))
    assert res["outcome"] == "compile_error"
    assert res["error_line"] == 8  # gcc blames scanf on line 8
    exp = explain_result(res, task.starter_code, task.focus_line)
    assert exp is not None
    assert exp.error_type == "missing_semicolon"
    assert exp.target_line == 6  # corrected back to `int sum = 0` on line 6


def test_gcc_explainer_common_patterns() -> None:
    e1 = explain_compile("program.c:11:13: error: 'maxx' undeclared (first use in this function); did you mean 'max'?")
    assert e1 and e1.error_type == "undeclared_identifier" and "max" in e1.plain

    e2 = explain_compile("program.c:15:18: error: expected ')' before 'evens'")
    assert e2 and e2.error_type == "missing_paren" and e2.target_line == 15

    e3 = explain_compile("program.c:9:5: error: 'else' without a previous 'if'")
    assert e3 and e3.error_type == "else_without_if"


def test_timeout_and_output_cap() -> None:
    infinite = '#include <stdio.h>\nint main(void){ while(1){} return 0; }\n'
    res = compile_and_test(infinite, [{"name": "sample", "stdin": "", "expected": "1\n", "visible": True}], timeout_sec=0.5)
    assert res["outcome"] == "timeout"

    noisy = '#include <stdio.h>\nint main(void){ for(int i=0;i<30000;i++) putchar(\'A\'); return 0; }\n'
    res2 = compile_and_test(noisy, [], timeout_sec=2.0)
    assert res2["outcome"] == "pass"
    assert "truncated" in res2["tests"][0]["actual"]


def test_normalize_output() -> None:
    assert normalize_output("100  \r\n") == "100"
