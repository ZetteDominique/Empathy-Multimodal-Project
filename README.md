---
title: EMPATHY C Debugging Study
emoji: 💻
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Empathy Multimodal Project — *When Empathy Annoys*

An experimental C debugging workbench (NiceGUI + offline Monaco Editor + `gcc -Wall` + natural female neural TTS + opt-in Vision & RMS-only Audio frustration sensors) built for the **EMPATHY** term project at De La Salle University (AY 2026–2027, Term 1).

It tests a **2 (Expertise: Novice vs. Intermediate) × 3 (Condition: Control vs. Verbal Sympathy vs. Implicit Readability Adaptation)** mixed experimental design:

- **Control (Neutral):** Assistant (*Debbie*) displays a brief factual line pointer (and neutral pass confirmation) in text only — no emotional language, no spoken voice, no UI changes.
- **Verbal Sympathy:** Same assistant displays empathetic encouragement (plus celebratory congrats on passing, and explicit reactions to facial/vocal frustration cues) **and speaks aloud in a natural neural female voice** (`edge-tts` `en-US-AvaNeural` / `en-PH-RosaNeural`, cached locally for instant offline playback), with a speaking pulse and Mute/Voice toggle.
- **Implicit Readability Adaptation:** Zero assistant chat or voice. Silent UI changes escalate with struggle severity:
  - **Severity 1:** Highlights the broken line in Monaco + gutter marker and scrolls it into view.
  - **Severity 2:** Adds an **inline error squiggle + hover tooltip** directly on the broken line, replaces raw `gcc` output with a plain-language explanation (`c_core/gcc_explainer.py`) or expected-vs-actual character diff, and collapses full output into a drawer.
  - **Severity 3:** Activates Focus Mode — dims code outside ±3 lines of the error, bumps font/line-height, and hides non-essential chrome.

Surveys (Consent, Pre-Test, Post-Block Ratings, Final Ranking) are administered via **Google Forms**, keeping the prototype focused on the debugging workspace and multimodal telemetry.

---

## 1. Architecture & File Layout

| Path | Responsibility |
| :--- | :--- |
| `main.py` | Entry point (`start.bat` launches `.venv\Scripts\python.exe main.py`). |
| `config.yaml` | Central configuration: female neural voice, Google Form URLs, timing, counterbalancing, per-error & multimodal struggle thresholds, and frozen message banks (including congrats + facial/vocal frustration). |
| `c_core/c_runner.py` | Compiles C once via `gcc -Wall` (with compile-timeout protection), runs visible + hidden test cases, caps output at 10 KB. |
| `c_core/tasks.py` | Loads tasks (`practice`, matched sets `A`/`B`/`C`, `sandbox`) from `tasks/`. |
| `c_core/gcc_explainer.py` | Deterministic ~20-rule regex explainer mapping common `gcc` errors and runtime crashes to plain language (correcting missing-`;` lines back to the offending line). |
| `modalities/tts_engine.py` | Natural female neural TTS (`edge-tts`: Ava, Aria, Jenny, Rosa) cached as MP3s in `static/tts_cache/` for 0ms offline lab playback, with female-filtered browser fallback. |
| `modalities/behavior.py` | Pure, unit-testable `BehaviorMonitor` computing failure streaks, Jadud (2006) Error Quotient, editor-level undo bursts, deletion bursts, gaze-gated idle, and facial/vocal frustration triggers with uniform scheduling. |
| `modalities/vision_tracker.py` | Opt-in webcam + MediaPipe `FaceLandmarker` tracker (zero video stored): away total, current/longest streak, streak count, head yaw/pitch with 1-click 3s calibration, AU4 brow-lowering facial frustration (`browDown`), and `None` fallback. |
| `modalities/audio_tracker.py` | Opt-in RMS/ZCR microphone sampler (zero audio recorded): adaptive room-noise floor, speech/silence timers, and vocal sigh/outburst burst cues. |
| `study/session.py` | Isolated per-participant `SessionState` (persisted across refreshes), 18-way counterbalancing, Google Form checkpoints, and per-session Telemetry v2 JSONL writer. |
| `view/editor.py` | Offline Monaco Editor (`static/monaco/vs/`) with C syntax highlighting, line decorations, inline error markers (`setModelMarkers`), Focus Mode dimming, `Ctrl+Enter`, and HTML5 `<audio>` female TTS player. |
| `view/adaptations.py` | Maps struggle decisions to Control, Verbal Sympathy, or Implicit Readability Adaptation + HTML diff builder. |
| `view/app.py` | Direct single-screen workspace (`/`), blinded study blocks (`/?sid=...`), live `SENSORS` card + Struggle Engine demo meter, and `/admin` Researcher Console with CSV export. |
| `analysis/analyze.py` | Flattens `data/raw/*.jsonl` into `trials.csv` (including post-intervention recovery latency, gaze-away, and brow furrow), `blocks.csv`, and `interventions.csv`, merges Google Forms CSV (`--survey-csv`), fits `statsmodels` Linear Mixed-Effects Models, and saves plots. |
| `tasks/` | 1 practice task + 6 seeded-bug tasks in 3 matched sets (`A`, `B`, `C`), each with verified `starter.c`, `solution.c`, and 3–4 visible/hidden test cases, plus `sandbox`. |
| `tests/` | Automated `pytest` suite + manual hardware checks (`test_vision.py`, `test_audio.py`). |

---

## 2. Quick Start

```cmd
install.bat
start.bat        :: Local only (http://localhost:8081)
start_live.bat   :: Live HTTPS via Cloudflare Tunnel (https://...trycloudflare.com)
```

- **Direct Workspace / Live Demo:** http://localhost:8081/
  - Opens straight into the C Debugging Workspace with task dropdown, `Control` / `Verbal Sympathy` / `Readability Adaptation` toggle, female neural voice selector (`Ava`, `Aria`, `Jenny`, `Rosa`), live `SENSORS` card (opt-in Cam/Mic + `Calibrate (3s)`), and live Struggle Engine meter.
- **Researcher Console (`/admin`):** http://localhost:8081/admin (default key: `empathy-admin`, override via `EMPATHY_ADMIN_KEY`)
  - Create blinded participant sessions (`Participant ID` + `Novice`/`Intermediate` + sensor options) to get a counterbalanced `/?sid=...` link with Google Form checkpoints between blocks.
  - Download `trials.csv` and `interventions.csv` directly in the browser.

---

## 3. Running Tests & Statistical Analysis

```cmd
:: Run automated tests (excluding 5s hardware mic test, or omit -k to run all)
.venv\Scripts\python.exe -m pytest -v tests/

:: Analyze behavioral telemetry + merge Google Forms CSV responses
.venv\Scripts\python.exe analysis\analyze.py --survey-csv path\to\google_forms_export.csv

:: Test the full analysis & plotting pipeline on 24 synthetic participants
.venv\Scripts\python.exe analysis\analyze.py --demo-synthetic 24
```
