"""Validated study instruments, consent text, C diagnostic pre-test, and debrief copy.

All instruments use plain Python dicts so the UI renders them with one generic builder
and telemetry logs every item by stable key.
"""

CONSENT_SECTIONS = [
    (
        "Purpose of the Study",
        "You are invited to participate in an academic study conducted by students of the "
        "College of Computer Studies, De La Salle University (EMPATHY course). We are studying "
        "how different programming assistant interfaces support learners while debugging short C programs.",
    ),
    (
        "What You Will Do (~50–60 minutes)",
        "You will complete a brief background & C pre-test, one short practice task, and three "
        "debugging blocks (2 short C tasks each, up to 7 minutes per task) with a brief "
        "questionnaire after each block, followed by a short preference ranking.",
    ),
    (
        "Data Collected & Privacy (RA 10173 — Data Privacy Act of 2012)",
        "The system logs your code runs, editing activity (keystroke counts, undo events, timings), "
        "and questionnaire answers under a pseudonymous participant ID (never your name). "
        "Data is stored securely on the research team's access-controlled storage and used only "
        "for academic analysis and anonymized reporting.",
    ),
    (
        "Optional Webcam Sensing",
        "You may optionally allow the local webcam to estimate whether you are looking at the screen "
        "and coarse facial landmark features. NO video or camera frames are ever recorded or saved — "
        "only derived numeric indicators are logged. You may decline the webcam and still participate fully.",
    ),
    (
        "Voluntary Participation & Right to Withdraw",
        "Participation is completely voluntary and has NO effect on your course grades. "
        "You may skip any task or stop participating at any time without penalty.",
    ),
]

COURSE_LEVEL_OPTIONS = {
    "ccprog1_current": "Currently taking CCPROG1 (or equivalent introductory C)",
    "ccprog2_current": "Completed CCPROG1 / currently taking CCPROG2",
    "ccprog2_done": "Completed CCPROG2 or higher CS programming courses",
    "other_novice": "Self-taught / other (beginner in C)",
    "other_inter": "Self-taught / other (comfortable writing C programs)",
}

# 6 short diagnostic C questions to objectively separate Novice vs. Intermediate learners.
PRETEST_ITEMS: list[dict] = [
    {
        "id": "pt_1_array_index",
        "prompt": "1. Given `int a[4] = {10, 20, 30, 40};`, what is the valid index range for `a` in C?",
        "options": {
            "a": "1 to 4",
            "b": "0 to 3",
            "c": "0 to 4",
            "d": "1 to 3",
        },
        "answer": "b",
    },
    {
        "id": "pt_2_int_div",
        "prompt": "2. What value is stored in `float r;` after running `int a = 5, b = 2; float r = a / b;`?",
        "options": {
            "a": "2.5",
            "b": "2.0",
            "c": "3.0",
            "d": "Compile error",
        },
        "answer": "b",
    },
    {
        "id": "pt_3_scanf_amp",
        "prompt": "3. Which statement correctly reads an integer into `int x;`?",
        "options": {
            "a": 'scanf("%d", x);',
            "b": 'scanf("%f", &x);',
            "c": 'scanf("%d", &x);',
            "d": 'scanf(&x, "%d");',
        },
        "answer": "c",
    },
    {
        "id": "pt_4_modulo",
        "prompt": "4. Which expression evaluates to true ONLY when integer `n` is even?",
        "options": {
            "a": "n / 2 == 0",
            "b": "n % 2 == 0",
            "c": "n % 2 == 1",
            "d": "n == 2",
        },
        "answer": "b",
    },
    {
        "id": "pt_5_switch",
        "prompt": "5. In a C `switch` statement, what happens if a matching `case` has no `break;`?",
        "options": {
            "a": "The program crashes at runtime",
            "b": "The compiler refuses to compile it",
            "c": "Execution falls through and runs the next case block too",
            "d": "The switch exits immediately after the case",
        },
        "answer": "c",
    },
    {
        "id": "pt_6_loop_trace",
        "prompt": "6. What does `int n = 123, s = 0; while (n > 0) { s += n % 10; n /= 10; }` leave in `s`?",
        "options": {
            "a": "123",
            "b": "3",
            "c": "6",
            "d": "Infinite loop",
        },
        "answer": "c",
    },
]

SELF_EFFICACY_ITEMS: list[dict] = [
    {"id": "se_1", "text": "I feel confident finding and fixing compiler errors in C."},
    {"id": "se_2", "text": "I can usually trace a C loop to find a logic bug on my own."},
    {"id": "se_3", "text": "When my C code outputs the wrong answer, I know how to debug it systematically."},
]

# Quick 2-item SAM affect rating (pre-block and post-block).
SAM_ITEMS: list[dict] = [
    {
        "id": "sam_valence",
        "text": "How positive or negative do you feel right now?",
        "low": "1 — Very negative / unhappy",
        "high": "7 — Very positive / happy",
    },
    {
        "id": "sam_arousal",
        "text": "How calm or tense/activated do you feel right now?",
        "low": "1 — Very calm / relaxed",
        "high": "7 — Very tense / worked up",
    },
]

# Per-block post-condition questionnaire (all 7-point Likert, 1..7).
BLOCK_SURVEY_SECTIONS: list[dict] = [
    {
        "title": "Current Mood (Post-Block)",
        "scale_low": "1 (Low)",
        "scale_high": "7 (High)",
        "items": [
            {"id": "post_valence", "text": "How positive or negative do you feel right now? (1 = Very negative, 7 = Very positive)"},
            {"id": "post_arousal", "text": "How calm or tense do you feel right now? (1 = Very calm, 7 = Very tense)"},
        ],
    },
    {
        "title": "Perceived Empathy (PETS — Short Form)",
        "scale_low": "1 — Strongly Disagree",
        "scale_high": "7 — Strongly Agree",
        "items": [
            {"id": "pets_1", "text": "The assistant seemed to understand how I was feeling while debugging."},
            {"id": "pets_2", "text": "The assistant responded in a way that felt supportive of my situation."},
            {"id": "pets_3", "text": "The assistant seemed aware when I was getting stuck or frustrated."},
            {"id": "pets_4", "text": "Overall, the assistant felt empathetic."},
        ],
    },
    {
        "title": "Perceived Annoyance & Intrusiveness",
        "scale_low": "1 — Strongly Disagree",
        "scale_high": "7 — Strongly Agree",
        "items": [
            {"id": "intrus_1", "text": "The assistant's feedback was distracting."},
            {"id": "intrus_2", "text": "The assistant's feedback felt intrusive."},
            {"id": "intrus_3", "text": "The assistant's feedback interfered with my thinking."},
            {"id": "annoy_1", "text": "The assistant's feedback annoyed me."},
        ],
    },
    {
        "title": "Cognitive Load & Frustration (NASA-TLX / Cognitive Load)",
        "scale_low": "1 — Very Low / Strongly Disagree",
        "scale_high": "7 — Very High / Strongly Agree",
        "items": [
            {"id": "tlx_mental", "text": "How mentally demanding were the debugging tasks in this block?"},
            {"id": "tlx_effort", "text": "How hard did you have to work to solve the tasks in this block?"},
            {"id": "tlx_frustration", "text": "How frustrated, irritated, or stressed did you feel during this block?"},
            {"id": "cl_extraneous", "text": "The assistant's behavior made it harder to focus on the code."},
        ],
    },
    {
        "title": "Usefulness & Willingness to Continue",
        "scale_low": "1 — Strongly Disagree",
        "scale_high": "7 — Strongly Agree",
        "items": [
            {"id": "useful_1", "text": "The assistant helped me find and fix bugs faster."},
            {"id": "wtc_1", "text": "I would want to use this assistant in my next C programming session."},
        ],
    },
    {
        "title": "System Behavior Check",
        "scale_low": "1 — Strongly Disagree",
        "scale_high": "7 — Strongly Agree",
        "items": [
            {"id": "mc_verbal", "text": "The assistant expressed emotional encouragement or sympathy in words."},
            {"id": "mc_implicit", "text": "The interface visually changed (highlighting, simplified errors, or dimming) to help me read the code."},
        ],
    },
]

CONDITION_DEBRIEF_LABELS = {
    "control": "Neutral Control — brief factual line pointer without emotional language or UI changes",
    "verbal": "Verbal Sympathy — explicit empathic encouragement paired with the same line pointer",
    "implicit": "Implicit Readability Adaptation — no chat message; silent line highlighting, simplified error output, and focus mode",
}


def score_pretest(answers: dict[str, str]) -> int:
    return sum(1 for item in PRETEST_ITEMS if answers.get(item["id"]) == item["answer"])


def classify_expertise(pretest_score: int, course_level: str, min_score: int = 4) -> str:
    """Objective expertise classification rule (pre-registered in config.yaml)."""
    advanced_course = course_level in {"ccprog2_current", "ccprog2_done", "other_inter"}
    if pretest_score >= min_score and advanced_course:
        return "intermediate"
    return "novice"
