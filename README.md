# Empathy Multimodal Project — *When Empathy Annoys*

An experimental C debugging workbench (NiceGUI + offline Monaco Editor + `gcc -Wall` + browser Text-to-Speech + opt-in Vision & RMS-only Audio sensors) built for the **EMPATHY** term project at De La Salle University (AY 2026–2027, Term 1).

It tests a **2 (Expertise: Novice vs. Intermediate) × 3 (Condition: Control vs. Verbal Sympathy vs. Implicit Readability Adaptation)** mixed experimental design:

- **Control (Neutral):** Assistant (*Debbie*) displays a brief factual line pointer in text only — no emotional language, no spoken voice, no UI changes.
- **Verbal Sympathy:** Same assistant displays empathetic encouragement paired with the same line pointer **and speaks it aloud** via browser Text-to-Speech (`window.speechSynthesis`), with a Mute/Voice toggle.
- **Implicit Readability Adaptation:** Zero assistant chat or voice. Silent UI changes escalate with consecutive errors:
  - **Severity 1:** Highlights the broken line in Monaco + gutter dot and scrolls it into view.
  - **Severity 2:** Replaces raw `gcc` output with a plain-language diagnostic (`c_core/gcc_explainer.py`) or expected-vs-actual character diff, collapsing full output into a drawer.
  - **Severity 3:** Activates Focus Mode — dims code outside ±3 lines of the error, bumps font/line-height, and hides non-essential chrome.

Surveys (Consent, Pre-Test, Post-Block Ratings, Final Ranking) are handled via **Google Forms** so the prototype stays focused on the debugging workspace and behavioral/multimodal telemetry.

---

## 1. Architecture & File Layout

| Path | Responsibility |
| :--- | :--- |
| `main.py` | Entry point (`start.bat` launches `.venv\Scripts\python.exe main.py`). |
| `config.yaml` | Central configuration: Google Form URLs, timing, counterbalancing, struggle rules (responds on every failed run with 3s anti-spam guard), and frozen Control/Verbal message bank. |
| `c_core/c_runner.py` | Compiles C once via `gcc -Wall` (with compile-timeout protection), runs visible + hidden tests, caps output at 10 KB. |
| `c_core/tasks.py` | Loads tasks (`practice`, matched sets `A`/`B`/`C`, `sandbox`) from `tasks/`. |
| `c_core/gcc_explainer.py` | Deterministic ~20-rule regex explainer mapping common `gcc` diagnostics and runtime crashes to plain language (correcting missing-`;` lines back to the offending line). |
| `modalities/behavior.py` | Pure, unit-testable `BehaviorMonitor` computing failure streaks, Jadud (2006) Error Quotient, editor-level undo bursts, deletion bursts, gaze-gated idle, and uniform intervention scheduling. |
| `modalities/vision_tracker.py` | Opt-in webcam + MediaPipe `FaceLandmarker` tracker (no frames stored): away total, current/longest streak, streak count, head yaw/pitch, exploratory blendshapes, and `None` (unknown) fallback. |
| `modalities/audio_tracker.py` | Opt-in RMS-only microphone sampler (never records or saves audio): status, RMS level, speech time, silence time. |
| `study/session.py` | Isolated per-participant `SessionState` (persisted across refreshes), 18-way counterbalancing, Google Form checkpoint transitions, and per-session JSONL telemetry v2 writer. |
| `view/editor.py` | Offline Monaco Editor (`static/monaco/vs/`) with C highlighting, line/focus decorations, `Ctrl+Enter`, undo/redo/paste/blur events, and browser TTS (`window.EmpathyTTS`). |
| `view/adaptations.py` | Maps struggle decisions to Control, Verbal Sympathy, or Implicit Readability Adaptation + HTML diff builder. |
| `view/app.py` | Direct single-screen workspace (`/`), blinded study blocks (`/?sid=...`), live `SENSORS` card, and `/admin` Researcher Console with one-click CSV downloads. |
| `analysis/analyze.py` | Flattens `data/raw/*.jsonl` into CSVs, optionally merges exported Google Forms CSV (`--survey-csv`), fits `statsmodels` Linear Mixed-Effects Models, runs Holm-corrected contrasts, and saves publication plots. |
| `tasks/` | 1 practice task + 6 seeded-bug tasks in 3 matched sets (`A`, `B`, `C`), each with verified `starter.c`, `solution.c`, and 3–4 visible/hidden test cases, plus a freeform `sandbox`. |
| `tests/` | Automated `pytest` suite (`18` tests). |

---

## 2. Quick Start

```cmd
install.bat
start.bat
```

- **Direct Workspace / Live Demo:** http://localhost:8081/
  - Opens straight into the C Debugging Workspace with task dropdown, `Control` / `Verbal Sympathy` / `Readability Adaptation` toggle, live `SENSORS` card (opt-in Camera & Mic switches), and Debbie's spoken TTS in Verbal Sympathy mode.
- **Researcher Console (`/admin`):** http://localhost:8081/admin (default key: `empathy-admin`, override via `EMPATHY_ADMIN_KEY`)
  - Create a blinded participant session (`Participant ID` + `Novice` / `Intermediate` + sensor options) to get a counterbalanced `/?sid=...` link.
  - Between blocks, the app pauses with the participant's ID + Block number and a link to your **Google Form** (configured in `config.yaml`).
  - Download `trials.csv` and `interventions.csv` directly from `/admin`.

---

## 3. Running Tests & Statistical Analysis

```cmd
:: Run automated tests
.venv\Scripts\python.exe -m pytest -v tests/

:: Analyze behavioral telemetry + merge Google Forms CSV responses
.venv\Scripts\python.exe analysis\analyze.py --survey-csv path\to\google_forms_export.csv

:: Test the full analysis & plotting pipeline on 24 synthetic participants
.venv\Scripts\python.exe analysis\analyze.py --demo-synthetic 24
```
