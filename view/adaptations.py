"""Condition-specific adaptation strategies (Control, Verbal Sympathy, Implicit Readability Adaptation).

Core construct-validity invariant:
  - Control & Verbal deliver the SAME factual pointer in the assistant chat panel;
    only the affective framing differs. Neither modifies the editor or collapses output.
  - Implicit delivers ZERO assistant chat messages; instead it escalates silent UI
    readability adaptations (Sev 1: line highlight + scroll, Sev 2: simplified plain-language
    error / expected-vs-actual diff + collapsed raw gcc output, Sev 3: focus mode dimming
    outside +/-3 lines + hiding non-essential chrome).
"""
from dataclasses import dataclass
import difflib
import html

from c_core.gcc_explainer import Explanation
from modalities.behavior import StruggleDecision


@dataclass
class AdaptationOutcome:
    condition: str
    trigger: str
    severity: int
    target_line: int | None
    message_id: str | None = None
    message_text: str | None = None
    clue_text: str = ""
    adaptation_level: int = 0


def build_concrete_clue(
    run_result: dict | None,
    explanation: Explanation | None,
    task_hint: str = "",
) -> str:
    """Return a concrete, non-spoiling plain-language clue (matched across all 3 conditions)."""
    if run_result and run_result.get("outcome") in ("compile_error", "runtime_error", "timeout"):
        if explanation and explanation.plain:
            return explanation.plain
    if task_hint.strip():
        return task_hint.strip()
    if explanation and explanation.plain:
        return explanation.plain
    return "Compare your program's output carefully with the expected sample output."


def short_factual_reason(run_result: dict | None) -> str:
    """Short neutral error summary held constant between Control and Verbal conditions."""
    if not run_result:
        return "Review the current logic."
    outcome = run_result.get("outcome")
    if outcome == "compile_error":
        return "Compile error detected."
    if outcome == "timeout":
        return "Program timed out before finishing."
    if outcome == "runtime_error":
        return "Program crashed at runtime."
    if outcome == "mismatch":
        failed = run_result.get("failed_test") or {}
        if failed.get("visible"):
            return "Output does not match the sample expected output."
        return "Sample passed, but another test case did not match."
    return "Review the program output."


def build_diff_html(expected: str, actual: str) -> str:
    """Return safe HTML highlighting the first/character differences between expected and actual output."""
    exp_s = expected.replace("\r\n", "\n").strip()
    act_s = actual.replace("\r\n", "\n").strip()
    matcher = difflib.SequenceMatcher(None, exp_s, act_s)

    exp_parts: list[str] = []
    act_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        e_chunk = html.escape(exp_s[i1:i2])
        a_chunk = html.escape(act_s[j1:j2])
        if tag == "equal":
            exp_parts.append(e_chunk)
            act_parts.append(a_chunk)
        elif tag == "replace":
            exp_parts.append(f'<mark style="background:#bbf7d0;padding:0 2px;border-radius:3px;">{e_chunk}</mark>')
            act_parts.append(f'<mark style="background:#fecaca;padding:0 2px;border-radius:3px;">{a_chunk}</mark>')
        elif tag == "delete":
            exp_parts.append(f'<mark style="background:#bbf7d0;padding:0 2px;border-radius:3px;">{e_chunk}</mark>')
        elif tag == "insert":
            act_parts.append(f'<mark style="background:#fecaca;padding:0 2px;border-radius:3px;">{a_chunk}</mark>')

    exp_rendered = "".join(exp_parts) or "<em>(empty)</em>"
    act_rendered = "".join(act_parts) or "<em>(empty)</em>"
    return (
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;font-family:monospace;font-size:13px;">'
        '<div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:6px;padding:8px;">'
        '<div style="font-size:11px;font-weight:700;color:#166534;margin-bottom:4px;">EXPECTED OUTPUT</div>'
        f'<pre style="margin:0;white-space:pre-wrap;">{exp_rendered}</pre></div>'
        '<div style="background:#fef2f2;border:1px solid #fecaca;border-radius:6px;padding:8px;">'
        '<div style="font-size:11px;font-weight:700;color:#991b1b;margin-bottom:4px;">YOUR OUTPUT</div>'
        f'<pre style="margin:0;white-space:pre-wrap;">{act_rendered}</pre></div>'
        '</div>'
    )


def compute_adaptation(
    session,
    decision: StruggleDecision,
    run_result: dict | None,
    explanation: Explanation | None,
    task_hint: str = "",
    task_deep_hint: str = "",
) -> AdaptationOutcome:
    """Map a scheduled StruggleDecision to a condition-appropriate intervention."""
    cond = session.active_condition
    target_line = decision.target_line
    if target_line is None and explanation is not None:
        target_line = explanation.target_line
    clue = build_concrete_clue(run_result, explanation, task_hint=task_hint)
    deep_clue = task_deep_hint.strip() if task_deep_hint.strip() else clue

    if cond in ("control", "verbal"):
        reason = short_factual_reason(run_result)
        msg_id, text = session.pick_message(
            cond, decision.trigger, reason, target_line, clue=clue, deep_clue=deep_clue
        )
        return AdaptationOutcome(
            condition=cond,
            trigger=decision.trigger,
            severity=decision.severity,
            target_line=target_line,
            message_id=msg_id,
            message_text=text,
            clue_text=deep_clue if decision.trigger == "deep_stuck_clues" else clue,
            adaptation_level=0,
        )

    if cond == "implicit":
        level = max(1, min(3, decision.severity))
        level = max(level, session.active_adaptation_level)
        return AdaptationOutcome(
            condition=cond,
            trigger=decision.trigger,
            severity=decision.severity,
            target_line=target_line,
            message_id=None,
            message_text=None,
            clue_text=deep_clue if decision.trigger == "deep_stuck_clues" else clue,
            adaptation_level=level,
        )

    return AdaptationOutcome(cond, decision.trigger, decision.severity, target_line, clue_text=clue)
