import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

PREFERRED_GCC_PATHS = [
    Path(r"C:\msys64\ucrt64\bin\gcc.exe"),
    Path(r"C:\MinGW\bin\gcc.exe"),
    Path(r"C:\Dev-Cpp\bin\gcc.exe"),
]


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
        env["PATH"] = f"{gcc_dir};{current_path}" if current_path else gcc_dir
    return env


def compile_and_run_c(
    code: str,
    stdin_data: str = "",
    timeout_sec: float = 3.0,
    filename_stem: str = "program",
) -> dict:
    """Compile with `gcc -Wall <file>.c -o <exe>` and run the resulting binary."""
    gcc_exe = find_gcc()
    if not gcc_exe:
        return {
            "stage": "compile",
            "ok": False,
            "returncode": -1,
            "line": None,
            "warnings": "",
            "compile_ms": 0.0,
            "run_ms": 0.0,
            "total_ms": 0.0,
            "output": "Compiler error: gcc.exe was not found in PATH or known install directories.",
        }

    env = _build_gcc_env(gcc_exe)
    safe_stem = Path(filename_stem).stem or "program"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src_file = tmp / f"{safe_stem}.c"
        exe_name = f"{safe_stem}.exe" if os.name == "nt" else safe_stem
        exe_file = tmp / exe_name
        src_file.write_text(code, encoding="utf-8")

        compile_start = time.perf_counter()
        compile_proc = subprocess.run(
            [gcc_exe, "-Wall", str(src_file), "-o", str(exe_file)],
            capture_output=True,
            text=True,
            env=env,
            timeout=10.0,
        )
        compile_ms = round((time.perf_counter() - compile_start) * 1000, 2)
        compile_output = (compile_proc.stderr or "") + (compile_proc.stdout or "")

        if compile_proc.returncode != 0:
            line_match = re.search(rf"{re.escape(src_file.name)}:(\d+):", compile_output)
            detail = compile_output.strip() or "(no stdout/stderr emitted by compiler)"
            return {
                "stage": "compile",
                "ok": False,
                "returncode": compile_proc.returncode,
                "line": int(line_match.group(1)) if line_match else None,
                "warnings": "",
                "compile_ms": compile_ms,
                "run_ms": 0.0,
                "total_ms": compile_ms,
                "output": f"gcc: {gcc_exe} (exit {compile_proc.returncode})\n{detail}",
            }

        warning_match = re.search(rf"{re.escape(src_file.name)}:(\d+):\s*warning:", compile_output)
        warning_line = int(warning_match.group(1)) if warning_match else None

        run_start = time.perf_counter()
        try:
            run_proc = subprocess.run(
                [str(exe_file)],
                input=stdin_data,
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout_sec,
            )
            run_ms = round((time.perf_counter() - run_start) * 1000, 2)
            return {
                "stage": "run",
                "ok": run_proc.returncode == 0,
                "returncode": run_proc.returncode,
                "line": warning_line,
                "warnings": compile_output.strip(),
                "compile_ms": compile_ms,
                "run_ms": run_ms,
                "total_ms": round(compile_ms + run_ms, 2),
                "output": (run_proc.stdout or "") + (run_proc.stderr or ""),
            }
        except subprocess.TimeoutExpired:
            run_ms = round((time.perf_counter() - run_start) * 1000, 2)
            return {
                "stage": "run",
                "ok": False,
                "returncode": -1,
                "line": warning_line,
                "warnings": compile_output.strip(),
                "compile_ms": compile_ms,
                "run_ms": run_ms,
                "total_ms": round(compile_ms + run_ms, 2),
                "output": f"Execution timed out after {timeout_sec}s.",
            }