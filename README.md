# Empathy Multimodal Project — C Debugging Prototype

A local desktop-framed NiceGUI application for C programming and debugging tasks that compiles user code with `gcc -Wall`, evaluates program output against task test cases, tracks visual focus/gaze/head pose via `VisionTracker` and microphone voice/RMS activity via `AudioTracker`, logs behavioral and multimodal telemetry, and delivers adaptive feedback across experimental conditions (`Verbal Sympathy` vs. `Readability Adaptation`).

---

## 1. System Overview & Architecture

The application separates the UI, C execution/task domain, multimodal trackers, and tests:

| Path | Responsibility |
| :--- | :--- |
| `main.py` | Root entry point that imports `view.app` and launches the workspace (`start.bat` runs `python main.py`). |
| `view/app.py` | NiceGUI desktop-framed interface (`port=8081`), wider container (`max-w-[1600px]`), task selector with fallback sandbox support, editor keybindings (`Tab` 4-space indent, `Ctrl+Z` / `Cmd+Z` tracking), vertical `Sensors` status card (Vision and Audio), struggle detection timers/triggers, tracker startup/shutdown hooks, and JSONL telemetry writer. |
| `c_core/c_runner.py` | Locates `gcc` (checking `PATH` and fallback directories such as `C:\msys64\ucrt64\bin\gcc.exe`), compiles source code via `gcc -Wall <file>.c -o <exe>` inside an isolated `TemporaryDirectory`, captures `-Wall` warnings/errors, measures `compile_ms` and `run_ms`, and runs the executable with `stdin` and timeout protection. |
| `c_core/tasks.py` | Defines the `CTask` dataclass and `FALLBACK_TASKS`, resolves `tasks/` relative to the project root, loads task folders dynamically (`active_tasks()`), and performs normalized output comparison (`evaluate_task`). |
| `modalities/vision_tracker.py` | Background webcam + MediaPipe `FaceLandmarker` (`assets/face_landmarker.task`) sampler with graceful fallback when dependencies, camera, or model file are unavailable, tracking `camera_ok`, `face_detected`, `looking_at_screen`, `head_yaw`, `head_pitch`, cumulative `gaze_away_sec`, `current_gaze_away_sec`, `longest_gaze_away_sec`, and `gaze_away_streak_count`. |
| `modalities/audio_tracker.py` | Background microphone sampler (`sounddevice` + `numpy`) with graceful fallback when audio packages or input devices are unavailable, tracking `mic_ok`, `speaking`, `rms_level`, `speech_sec`, and `silence_sec`. |
| `tests/test_vision.py` | Standalone lifecycle and gaze/head-pose check for `VisionTracker`. |
| `tests/test_audio.py` | Standalone lifecycle and RMS/voice-activity check for `AudioTracker`. |
| `tasks/` | Directory containing individual task subfolders (`00_blank_sandbox`, `01_array_sum_off_by_one`, `02_integer_division_average`) defined with plain `.txt` files. |

---

## 2. Task Directory Structure (`tasks/`)

Tasks are loaded in alphabetical folder order from `tasks/` without modifying Python code. If no valid task folders are found, the app safely falls back to `0. Blank C Sandbox` (`FALLBACK_TASKS`). Each task folder uses plain `.txt` files:

```text
tasks/
  00_blank_sandbox/
    meta.txt
    prompt.txt
    starter.txt
    stdin.txt
    expected.txt
  01_array_sum_off_by_one/
    meta.txt
    prompt.txt
    starter.txt
    stdin.txt
    expected.txt
  02_integer_division_average/
    meta.txt
    prompt.txt
    starter.txt
    stdin.txt
    expected.txt
```

### Task File Reference
* `meta.txt`: Key-value configuration lines (`task_id`, `title`, `difficulty`, `focus_line`).
* `prompt.txt`: Task instructions displayed above the code editor.
* `starter.txt`: Optional initial C code loaded into the editor (can be left empty).
* `stdin.txt`: Optional standard input fed to the compiled binary during execution.
* `expected.txt`: Optional expected `stdout` used for grading (if empty, the task runs as a freeform sandbox).

---

## 3. Prerequisites & Setup

### Prerequisites
* **Python 3.10+**
* **GCC Compiler** (e.g., MSYS2 UCRT64 installed at `C:\msys64\ucrt64\bin\gcc.exe`, MinGW, or Dev-C++).
* **Microphone Input Device (Optional):** Supported via `sounddevice` (defaults to the system input device when `device=None`; degrades cleanly with `mic_ok=False` if unavailable).
* **Optional MediaPipe Face Landmarker Model:** Place `face_landmarker.task` at `assets/face_landmarker.task` for facial landmark, head yaw/pitch, and screen-gaze estimation (`VisionTracker` still runs with a camera fallback if the model file is absent).

### Installation & Launch
1. Install Python dependencies:
   ```cmd
   install.bat
   ```
   *(Runs `pip install -r requirements.txt`)*
2. Optionally test `VisionTracker` and `AudioTracker` standalone:
   ```cmd
   python tests/test_vision.py
   python tests/test_audio.py
   ```
3. Launch the workspace:
   ```cmd
   start.bat
   ```
   *(Runs `python main.py` and serves the UI on `http://localhost:8081`)*

---

## 4. Workspace Features

* **Window-Framed Layout:** Dark title bar (`C Debugging Workspace`), main left column with task prompt, sample I/O, code editor, action controls, and bottom `Compiler / Program Output` card, paired with a right-side column containing the vertical live `Sensors` card (Vision and Audio metrics stacked line-by-line) and `Assistant / Adaptation` panel.
* **Editor Ergonomics:**
  * Browser spellcheck, autocomplete, and autocorrect are disabled (`spellcheck="false"`) to prevent false underlines on C syntax.
  * Pressing `Tab` inserts 4 spaces without shifting focus away from the textarea.
* **Compiler & Execution Timing:**
  * Executes `gcc -Wall` and surfaces both compiler errors and `-Wall` warnings alongside program `stdout`/`stderr`.
  * Measures and displays real compilation and execution durations (`compile_ms` and `run_ms`).

---

## 5. Struggle Detection & Experimental Conditions

The workspace monitors three behavioral signals and adapts the right-side assistant message based on the selected mode:

| Struggle Signal | Trigger Rule | Verbal Sympathy Mode | Readability Adaptation Mode |
| :--- | :--- | :--- | :--- |
| **Failure Streak** | `fail_streak >= 2` consecutive compile errors, runtime failures, or test mismatches | Encouraging, empathetic reassurance | Directs attention to compiler/runtime output and the target line |
| **Rapid Undos** | `>= 3` undo keystrokes (`Ctrl+Z` / `Cmd+Z`) within `5.0s` (`8.0s` cooldown) | Normalizes rewinding edits while debugging | Prompts pausing rapid edits and inspecting logic around `focus_line` |
| **Idle Time** | `>= 15.0s` without editor edits, undo presses, or runs | Reassures user to take their time (with a gaze-aware prompt if looking away while face is detected in sympathy mode) | Prompts reviewing task I/O and inspecting `focus_line` |

---

## 6. Telemetry Log Schema (`telemetry_log.jsonl`)

Every interaction is appended as a single JSON object per line to `telemetry_log.jsonl` (ignored by Git via `.gitignore`):

### Common Fields (All Events)
* `ts_utc` (string): ISO-8601 UTC timestamp.
* `event` (string): Event identifier (`task_start`, `sandbox_run`, `run_failure`, `test_mismatch`, `task_solved`, `undo_key`, `struggle_trigger`, `mode_change`).
* `task_id` (string): Active task identifier (e.g., `task_0_blank`, `task_1_off_by_one`).
* `mode` (string): Active condition (`"sympathy"` or `"readability"`).
* `fail_streak` (int): Current consecutive failure count at the time of the event.
* `vision_camera_ok` (bool): Whether the webcam stream is active.
* `face_detected` (bool): Whether a face is currently detected.
* `looking_at_screen` (bool): Whether gaze/head pose is estimated as looking toward the screen.
* `head_yaw` (float): Normalized horizontal head yaw offset from facial landmarks.
* `head_pitch` (float): Normalized vertical head pitch offset from facial landmarks.
* `gaze_away_sec` (float): Cumulative seconds spent looking away or without focus.
* `current_gaze_away_sec` (float): Duration in seconds of the active gaze-away streak (`0.0` when looking at screen).
* `longest_gaze_away_sec` (float): Longest gaze-away streak duration recorded so far in seconds.
* `gaze_away_streak_count` (int): Count of gaze-away periods reaching `min_away_streak_sec`.
* `mic_ok` (bool): Whether the audio input stream is active.
* `speaking` (bool): Whether RMS energy meets or exceeds `speech_rms_threshold`.
* `rms_level` (float): Latest sampled audio root-mean-square amplitude.
* `speech_sec` (float): Cumulative seconds classified as speaking.
* `silence_sec` (float): Cumulative seconds classified as quiet/silence.

### Event-Specific Payloads
* `task_start`: `difficulty`
* `sandbox_run`: `compile_ms`, `run_ms`
* `run_failure`: `stage` (`"compile"` or `"run"`), `returncode`, `line`, `compile_ms`, `run_ms`
* `test_mismatch`: `compile_ms`, `run_ms`
* `task_solved`: `first_solve` (bool), `compile_ms`, `run_ms`
* `undo_key`: `undos_in_window`, `window_sec`
* `struggle_trigger`: `trigger` (`"fail_streak"`, `"rapid_undo"`, or `"idle"`), `line`, plus `undos_in_window`/`window_sec` or `idle_sec`
* `mode_change`: `new_mode`