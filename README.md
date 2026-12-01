# Empathy Multimodal Project — C Debugging Prototype

A local desktop-framed NiceGUI application for C programming and debugging tasks that compiles user code with `gcc -Wall`, evaluates program output against task test cases, logs behavioral struggle indicators, and delivers adaptive feedback across experimental conditions (`Verbal Sympathy` vs. `Readability Adaptation`).

---

## 1. System Overview & Architecture

The application is split into three core Python modules:

| File | Responsibility |
| :--- | :--- |
| `app.py` | NiceGUI desktop-framed interface (`port=8081`), task selector, editor keybindings (`Tab` 4-space indent, `Ctrl+Z` / `Cmd+Z` tracking), struggle detection timers/triggers, and JSONL telemetry writer. |
| `c_runner.py` | Locates `gcc` (checking `PATH` and `C:\msys64\ucrt64\bin\gcc.exe`), compiles source code via `gcc -Wall <file>.c -o <exe>` inside an isolated `TemporaryDirectory`, captures `-Wall` warnings and compiler errors, and runs the executable with `stdin` and timeout protection. |
| `tasks.py` | Defines the `CTask` dataclass (`task_id`, `title`, `difficulty`, `prompt`, `starter_code`, `stdin_data`, `expected_stdout`, `focus_line`), task catalog (starting with `0. Blank C Sandbox`), and normalized output comparison (`evaluate_task`). |

---

## 2. Prerequisites & Setup

### Prerequisites
* **Python 3.10+**
* **GCC Compiler** (e.g., MSYS2 UCRT64 installed at `C:\msys64\ucrt64\bin\gcc.exe`, MinGW, or Dev-C++).

### Installation & Launch
1. Install Python dependencies:
   ```cmd
   install.bat
   ```
   *(Runs `pip install -r requirements.txt`)*
2. Launch the workspace:
   ```cmd
   start.bat
   ```
   *(Runs `python app.py` and serves the UI on `http://localhost:8081`)*

---

## 3. Workspace Features

* **Window-Framed Layout:** Dark title bar (`C Debugging Workspace`), main left column with task prompt, sample I/O, code editor, action controls, and bottom `Compiler / Program Output` card, paired with a right-side `Assistant / Adaptation` panel.
* **Editor Ergonomics:**
  * Browser spellcheck, autocomplete, and autocorrect are disabled (`spellcheck="false"`) to eliminate false red underlines on C keywords and headers.
  * Pressing `Tab` inserts 4 spaces without shifting focus away from the textarea.
* **Compiler & Test Grading:**
  * Executes `gcc -Wall` and surfaces both compiler errors and `-Wall` warnings alongside program `stdout`/`stderr`.
  * Grades program output against `expected_stdout` (ignoring trailing whitespace and CRLF differences); tasks with empty `expected_stdout` (such as `0. Blank C Sandbox`) pass on clean exit (`returncode == 0`).

---

## 4. Struggle Detection & Experimental Conditions

The workspace monitors three behavioral signals and adapts the right-side assistant message based on the selected mode:

| Struggle Signal | Trigger Rule | Verbal Sympathy Mode | Readability Adaptation Mode |
| :--- | :--- | :--- | :--- |
| **Failure Streak** | `fail_streak >= 2` consecutive compile errors, runtime failures, or test mismatches | Encouraging, empathetic reassurance | Directs attention to compiler/runtime output and the target line |
| **Rapid Undos** | `>= 3` undo keystrokes (`Ctrl+Z` / `Cmd+Z`) within `5.0s` (`8.0s` cooldown) | Normalizes rewinding edits while debugging | Prompts pausing rapid edits and inspecting logic around `focus_line` |
| **Idle Time** | `>= 15.0s` without editor edits, undo presses, or runs | Reassures user to take their time | Prompts reviewing task I/O and inspecting `focus_line` |

---

## 5. Telemetry Log Schema (`telemetry_log.jsonl`)

Every interaction is appended as a single JSON object per line to `telemetry_log.jsonl` (ignored by Git via `.gitignore`):

### Common Fields (All Events)
* `ts_utc` (string): ISO-8601 UTC timestamp.
* `event` (string): Event identifier (`task_start`, `run_success`, `run_failure`, `test_mismatch`, `task_solved`, `undo_key`, `struggle_trigger`, `mode_change`).
* `task_id` (string): Active task identifier (e.g., `task_0_blank`, `task_1_off_by_one`).
* `mode` (string): Active condition (`"sympathy"` or `"readability"`).
* `fail_streak` (int): Current consecutive failure count at the time of the event.

### Event-Specific Payloads
* `task_start`: `difficulty`
* `run_failure`: `stage` (`"compile"` or `"run"`), `returncode`, `line`
* `test_mismatch`: `elapsed_sec`
* `task_solved`: `elapsed_sec`, `first_solve` (bool)
* `undo_key`: `undos_in_window`, `window_sec`
* `struggle_trigger`: `trigger` (`"fail_streak"`, `"rapid_undo"`, or `"idle"`), `line`, plus `undos_in_window`/`window_sec` or `idle_sec`
* `mode_change`: `new_mode`