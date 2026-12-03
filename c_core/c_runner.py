"""Compile C code once with gcc -Wall and run it against one or more test inputs."""
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

PREFERRED_GCC_PATHS = [
    Path(r"C:\msys64\ucrt64\bin\gcc.exe"),
    Path(r"C:\msys64\mingw64\bin\gcc.exe"),
    Path(r"C:\Program Files\mingw64\bin\gcc.exe"),
    Path(r"C:\MinGW\bin\gcc.exe"),
    Path(r"C:\Dev-Cpp\bin\gcc.exe"),
]
SOURCE_NAME = "program.c"
MAX_OUTPUT_CHARS = 10_000
COMPILE_TIMEOUT_SEC = 15.0


def find_gcc() -> str | None:
    on_path = shutil.which("gcc")
    if on_path:
        return on_path
    for candidate in PREFERRED_GCC_PATHS:
        if candidate.exists():
            return str(candidate)
    return None


def _build_gcc_env(gcc_exe: str) -> dict[str, str]:
    env = os.environ.copy()
    gcc_dir = str(Path(gcc_exe).resolve().parent)
    current_path = env.get("PATH", "")
    if gcc_dir.lower() not in current_path.lower():
        env["PATH"] = f"{gcc_dir}{os.pathsep}{current_path}" if current_path else gcc_dir
    return env


def _cap(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... [output truncated after {MAX_OUTPUT_CHARS} characters]"


def normalize_output(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").strip().splitlines())


def _first_line(pattern: str, text: str) -> int | None:
    m = re.search(pattern, text)
    return int(m.group(1)) if m else None


def compile_and_test(code: str, tests: list[dict], timeout_sec: float = 2.0) -> dict:
    """Compile `code` and run it on each test ({'name','stdin','expected','visible'}).

    Tests run in order and stop at the first failure (the visible sample test is first),
    so an infinite loop costs one timeout instead of several.

    `outcome` is one of: compile_error, runtime_error, timeout, mismatch, pass.
    With no tests, the program runs once on empty stdin ("sandbox") and passes if it exits 0.
    """
    result = {
        "outcome": "compile_error",
        "compiled": False,
        "compile_output": "",
        "warnings": "",
        "error_line": None,
        "warning_line": None,
        "compile_ms": 0.0,
        "run_ms": 0.0,
        "tests": [],
        "tests_passed": 0,
        "tests_total": len(tests),
        "failed_test": None,
    }
    gcc_exe = find_gcc()
    if not gcc_exe:
        result["compile_output"] = "Compiler error: gcc was not found in PATH or known install directories."
        return result

    env = _build_gcc_env(gcc_exe)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src = tmp / SOURCE_NAME
        exe = tmp / ("program.exe" if os.name == "nt" else "program")
        src.write_text(code, encoding="utf-8")

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [gcc_exe, "-Wall", str(src), "-o", str(exe)],
                capture_output=True, text=True, env=env, timeout=COMPILE_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            result["compile_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            result["compile_output"] = f"Compilation timed out after {COMPILE_TIMEOUT_SEC:.0f}s."
            return result
        result["compile_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        # Show paths relative to the temp dir so learners see "program.c:6:5: error: ..."
        compile_out = ((proc.stderr or "") + (proc.stdout or "")).replace(str(src), SOURCE_NAME)
        compile_out = compile_out.replace(tmpdir + os.sep, "")
        result["compile_output"] = _cap(compile_out.strip())
        result["error_line"] = _first_line(rf"{re.escape(SOURCE_NAME)}:(\d+):\d+:\s*(?:fatal )?error:", compile_out)
        result["warning_line"] = _first_line(rf"{re.escape(SOURCE_NAME)}:(\d+):\d+:\s*warning:", compile_out)

        if proc.returncode != 0:
            return result

        result["compiled"] = True
        result["warnings"] = result["compile_output"]
        run_cases = tests or [{"name": "run", "stdin": "", "expected": None, "visible": True}]

        for case in run_cases:
            t1 = time.perf_counter()
            entry = {"name": case["name"], "visible": case.get("visible", False),
                     "stdin": case.get("stdin", ""), "expected": case.get("expected"),
                     "actual": "", "returncode": None, "timed_out": False, "passed": False}
            try:
                rp = subprocess.run(
                    [str(exe)], input=case.get("stdin", ""), capture_output=True, text=True,
                    env=env, timeout=timeout_sec, cwd=tmpdir,
                )
                entry["returncode"] = rp.returncode
                entry["actual"] = _cap((rp.stdout or "") + (rp.stderr or ""))
            except subprocess.TimeoutExpired as exc:
                entry["timed_out"] = True
                partial = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                entry["actual"] = _cap(partial)
            entry["run_ms"] = round((time.perf_counter() - t1) * 1000, 1)
            result["run_ms"] = round(result["run_ms"] + entry["run_ms"], 1)

            if entry["timed_out"]:
                result["outcome"] = "timeout"
            elif entry["returncode"] != 0:
                result["outcome"] = "runtime_error"
            elif entry["expected"] is not None and normalize_output(entry["actual"]) != normalize_output(entry["expected"]):
                result["outcome"] = "mismatch"
            else:
                entry["passed"] = True
                result["tests_passed"] += 1
            result["tests"].append(entry)
            if not entry["passed"]:
                result["failed_test"] = entry
                return result

        result["outcome"] = "pass"
        return result
