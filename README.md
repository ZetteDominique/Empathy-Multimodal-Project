# Empathy Multimodal Project — *When Empathy Annoys*

An experimental C debugging workbench (NiceGUI + offline Monaco Editor + `gcc -Wall` + opt-in MediaPipe gaze sensing) built for the **EMPATHY** term project at De La Salle University (AY 2026–2027, Term 1).

It tests a **2 (Expertise: Novice vs. Intermediate) × 3 (Condition: Control vs. Verbal Sympathy vs. Implicit Readability Adaptation)** mixed experimental design:

- **Control (Neutral):** Named assistant (*Debbie*) gives a brief factual line pointer with no affective language and no UI adaptation.
- **Verbal Sympathy:** Same assistant delivers explicit empathic encouragement paired with the same factual line pointer (length-matched, pre-validated variants in `config.yaml`).
- **Implicit Readability Adaptation:** Zero assistant chat messages. Escalating silent UI changes driven by detected struggle severity:
  - **Severity 1:** Highlights the target/error line in Monaco + gutter marker and scrolls it into view.
  - **Severity 2:** Replaces raw `gcc` output with a single plain-language explanation (`c_core/gcc_explainer.py`) or a character-level expected-vs-actual diff, tucking full compiler output into a collapsed drawer.
  - **Severity 3:** Activates Focus Mode — dims code outside ±3 lines of the error, increases editor font/line-height, and hides non-essential chrome.

---

## 1. Architecture & File Layout

| Path | Responsibility |
| :--- | :--- |
| `main.py` | Entry point (`start.bat` launches `.venv\Scripts\python.exe main.py`). |
| `config.yaml` | Single configuration file: study timing, counterbalancing orders, struggle thresholds, scheduler cooldown/caps, and frozen Control/Verbal message bank. SHA-256 hash is logged in every session. |
| `c_core/c_runner.py` | Compiles C once via `gcc -Wall` (with compile timeout handling), runs visible + hidden test cases with output truncation and runtime timeout protection. |
| `c_core/tasks.py` | Loads tasks (`practice`, matched sets `A`/`B`/`C`, `sandbox`) from `tasks/`. |
| `c_core/gcc_explainer.py` | Deterministic ~20-rule regex explainer mapping common `gcc` diagnostics and runtime crashes to plain language (including correcting missing-`;` line numbers back to the offending line). |
| `modalities/behavior.py` | Pure, unit-testable `BehaviorMonitor` computing failure streaks, Jadud (2006) Error Quotient, editor-level undo bursts, deletion bursts, and gaze-gated idle with a unified intervention scheduler (cooldown, per-task cap, guaranteed first-failure exposure, mute handling). |
| `modalities/vision_tracker.py` | Opt-in webcam + MediaPipe `FaceLandmarker` sampler (never opened before consent; never saves frames). Tracks yaw + pitch with 5s calibration, per-session `reset()`, exploratory blendshapes (`browDown`, `mouthPress`), and reports `None` (unknown) when unavailable. |
| `study/session.py` | Isolated per-participant `SessionState` (persisted across refreshes), 18-way counterbalancing (`AssignmentCounter`), flow state machine, non-repeating message picker, and per-session JSONL telemetry v2 writer. |
| `study/questionnaires.py` | RA 10173 consent copy, 6-item C diagnostic pre-test & expertise classifier, self-efficacy, SAM mood check, PETS short form, intrusiveness/annoyance scale, NASA-TLX/cognitive load, manipulation checks, ranking, and debrief. |
| `view/editor.py` | Offline Monaco Editor component (vendored in `static/monaco/vs/`) with C highlighting, line/focus decorations, `Ctrl+Enter` run shortcut, and editor-level undo/redo/paste/blur telemetry. |
| `view/adaptations.py` | Maps scheduled struggle decisions to Control, Verbal, or Implicit UI adaptations plus safe HTML diff rendering. |
| `view/app.py` | Blinded participant study flow (`/`), Live Demo Mode (`/?demo=1`), and password-gated Researcher Console (`/admin`). |
| `analysis/analyze.py` | Flattens `data/raw/*.jsonl` into `trials.csv`, `blocks.csv`, `interventions.csv`, fits linear mixed-effects models (`statsmodels`), runs Holm-corrected paired contrasts + RQ3 detector validation, and saves publication plots. |
| `tasks/` | 1 practice task + 6 seeded-bug tasks in 3 matched sets (`A`, `B`, `C`), each with `starter.c`, `solution.c`, and 3–4 visible/hidden test cases, plus a freeform `sandbox`. |
| `tests/` | Automated `pytest` suite covering tasks, runner, explainer, behavior rules, counterbalancing, vision safety, and analysis pipeline. |

---

## 2. Setup & Running

### Prerequisites
* **Python 3.10+** (project `.venv` uses Python 3.13)
* **GCC Compiler** (`gcc` on `PATH`, MSYS2, or MinGW)
* **Optional MediaPipe Model:** `assets/face_landmarker.task` (for opt-in webcam gaze/blendshapes)

### Install & Launch
```cmd
install.bat
start.bat
```
Open **`http://localhost:8081`** in a browser.

### Environment Variables (Optional)
* `EMPATHY_ADMIN_KEY`: Password for `/admin` (default: `empathy-admin`).
* `EMPATHY_STORAGE_SECRET`: Session cookie signing secret (default: local dev string).

---

## 3. Running a Study Session vs. Live Demo

### Study Session (Blinded)
1. Researcher opens **`http://localhost:8081/admin`** and unlocks with `EMPATHY_ADMIN_KEY`.
2. Enter a pseudonymous `Participant ID` (e.g., `P001`) and select `Auto (classify from pre-test)` or explicitly assign `Novice` / `Intermediate`.
3. Click **Create Session** and open the generated `/?sid=<code >` link on the participant's browser.
4. The app walks the participant end-to-end without restarts:
   `Consent (+ optional webcam)` → `Background & 6-item C Pre-Test` → `(5s Webcam Calibration)` → `Practice Task (no assistant)` → `3 Counterbalanced Blocks (2 tasks each + 1-item frustration check + block survey)` → `Final Assistant Ranking` → `Debrief`.
5. Per-session telemetry is saved to `data/raw/<participant>_<timestamp>_<sid>.jsonl` (ignored by Git).

### Week 14 Live Presentation Demo Mode
Open **`http://localhost:8081/?demo=1`** (or click **Open Live Demo Mode** in `/admin`). Demo mode unlocks a top control bar to switch tasks, toggle `Control` / `Verbal Sympathy` / `Implicit Adaptation`, and trigger Severity 1 / 2 / 3 on demand. Demo logs are tagged `demo_mode: true` and excluded from `analysis/analyze.py` automatically.

---

## 4. Running Tests & Statistical Analysis

```cmd
:: Run all unit & integration tests
.venv\Scripts\python.exe -m pytest -v tests/

:: Analyze collected study logs in data/raw/ -> data/processed/
.venv\Scripts\python.exe analysis\analyze.py

:: Test the analysis & plotting pipeline on 24 synthetic participants (writes to data/synthetic_test/)
.venv\Scripts\python.exe analysis\analyze.py --demo-synthetic 24
```

Outputs generated in `data/processed/`:
* `trials.csv`, `blocks.csv`, `interventions.csv`
* `summary_report.txt` (descriptives, Linear Mixed-Effects Models, Holm-corrected contrasts, RQ3 detector precision/recall/Spearman ρ)
* `figures/interaction_annoyance_empathy.png`, `figures/manipulation_check.png`, `figures/behavioral_outcomes.png`

---

## 5. Telemetry v2 Data Dictionary (`data/raw/*.jsonl`)

Every line is one JSON event containing common context fields:
`ts_utc`, `t_session_ms`, `participant_id`, `session_id`, `expertise_group`, `condition_order`, `task_set_order`, `block` (`0` = practice, `1..3` = study), `condition`, `task_id`, `task_set`, `trial_index`, `struggle_severity`, `event`, plus nullable vision fields (`vision_available`, `vision_camera_ok`, `face_detected`, `looking_at_screen`, `gaze_away_sec`, `away_streak_sec`, `brow_down_score`, `mouth_press_score`).

Key events: `session_start`, `consent`, `pretest_submitted`, `vision_calibration`, `task_start`, `edit`, `undo`, `redo`, `paste`, `window_blur`, `window_focus`, `run` (includes full `code` snapshot, `outcome`, `error_type`, `error_quotient`, timings), `struggle_detected`, `intervention_shown`, `intervention_dismissed` (`dismiss_latency_ms`), `assistant_muted` / `assistant_unmuted`, `adaptation_relaxed`, `focus_view_exited`, `task_end`, `questionnaire`, `preference`, `session_end`.
