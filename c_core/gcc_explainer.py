"""Rule-based translation of gcc errors / runtime failures into short plain-language explanations.

Deterministic on purpose: every participant sees the same explanation for the same error,
so explanation quality is not a confound between conditions (no LLM at runtime).
"""
import re
from dataclasses import dataclass

DIAG_RE = re.compile(r"program\.c:(\d+):(\d+):\s*(?:fatal )?(error|warning):\s*(.+)")


@dataclass
class Explanation:
    error_type: str           # short code, used for Error Quotient + logs
    line: int | None          # line gcc reported
    target_line: int | None   # line the learner should actually look at
    plain: str                # one-sentence plain-language explanation
    raw: str = ""             # the original first diagnostic line


# (error_type, regex on gcc message, template). Templates can use {name}, {token}, {line}.
RULES: list[tuple[str, str, str]] = [
    ("missing_semicolon", r"expected ';' before '(?P<token>[^']+)'",
     "A semicolon ';' is missing at the end of line {line}."),
    ("missing_semicolon", r"expected ',' or ';' before '(?P<token>[^']+)'",
     "A semicolon ';' is probably missing at the end of line {line}."),
    ("missing_semicolon", r"expected ';' at end of (declaration|input)",
     "A semicolon ';' is missing at the end of line {line}."),
    ("undeclared_identifier", r"'(?P<name>\w+)' undeclared.*did you mean '(?P<hint>\w+)'",
     "'{name}' was never declared on line {line}. Did you mean '{hint}'?"),
    ("undeclared_identifier", r"'(?P<name>\w+)' undeclared",
     "'{name}' is used on line {line} but was never declared. Check the spelling or declare it first."),
    ("missing_paren", r"expected '\)' before",
     "Line {line} is missing a ')' or a ',' between arguments."),
    ("missing_paren", r"expected '\(' before",
     "Line {line} is missing a '('."),
    ("missing_brace", r"expected '\}' before|expected declaration or statement at end of input",
     "A closing brace '}}' is missing. Check that every '{{' has a matching '}}'."),
    ("missing_brace", r"expected '\{' before",
     "Line {line} is missing an opening brace '{{'."),
    ("implicit_function", r"implicit declaration of function '(?P<name>\w+)'",
     "'{name}' is not a known function on line {line}. Check the spelling or the #include at the top."),
    ("lvalue_assignment", r"lvalue required as left operand of assignment",
     "Line {line} assigns to something that cannot be assigned. Did you mean '==' (compare) instead of '='?"),
    ("else_without_if", r"'else' without a previous 'if'",
     "The 'else' on line {line} has no matching 'if'. Check for a stray ';' or a missing brace before it."),
    ("format_mismatch", r"format '%(?P<spec>\w+)' expects argument of type '(?P<want>[^']+)', but argument \d+ has type '(?P<got>[^']+)'",
     "On line {line}, the format '%{spec}' expects {want}, but the value is {got}."),
    ("format_missing_arg", r"format '%(?P<spec>\w+)' expects a matching",
     "On line {line}, a '%{spec}' in the format string has no matching value."),
    ("undefined_reference", r"undefined reference to `(?P<name>\w+)'",
     "The function '{name}' is used but never defined. Check its spelling."),
    ("redefinition", r"redefinition of '(?P<name>\w+)'|redeclaration of '(?P<name2>\w+)'",
     "Something on line {line} is declared twice. Remove or rename the duplicate."),
    ("incompatible_types", r"incompatible types",
     "Line {line} mixes values of incompatible types."),
    ("missing_return_type", r"return type defaults to 'int'",
     "The function on line {line} is missing its return type (e.g. 'int')."),
    ("stray_char", r"stray '(?P<token>.+?)' in program",
     "Line {line} contains an unexpected character ({token}). Delete or retype it."),
    ("expected_expression", r"expected expression before",
     "Line {line} has an incomplete expression. Something is missing before the reported symbol."),
]

RUNTIME_CODES = {
    3221225477: ("access_violation",
                 "The program crashed while reading or writing memory it does not own "
                 "(often a missing '&' in scanf or an array index out of range)."),
    3221225725: ("stack_overflow", "The program crashed from a stack overflow (often endless recursion)."),
    3221225620: ("divide_by_zero", "The program crashed because it divided by zero."),
    139: ("access_violation", "The program crashed reading invalid memory (segmentation fault)."),
}


def _previous_code_line(code_lines: list[str], line: int) -> int:
    """For 'expected ;' errors gcc points at the NEXT token; walk back to the line missing the ';'."""
    i = line - 2
    while i >= 0 and not code_lines[i].strip():
        i -= 1
    return i + 1 if i >= 0 else line


def explain_compile(compile_output: str, code: str = "") -> Explanation | None:
    first = None
    for raw_line in compile_output.splitlines():
        m = DIAG_RE.search(raw_line)
        if m and m.group(3) == "error":
            first = m
            break
    if first is None:
        if "undefined reference" in compile_output:
            m = re.search(r"undefined reference to `(\w+)'", compile_output)
            name = m.group(1) if m else "?"
            return Explanation("undefined_reference", None, None,
                               f"The function '{name}' is used but never defined. Check its spelling.",
                               raw=m.group(0) if m else "")
        return None

    line, col, msg = int(first.group(1)), int(first.group(2)), first.group(4).strip()
    code_lines = code.replace("\r\n", "\n").split("\n") if code else []
    target = line
    for error_type, pattern, template in RULES:
        rm = re.search(pattern, msg)
        if not rm:
            continue
        if error_type == "missing_semicolon" and code_lines and 0 < line <= len(code_lines):
            src = code_lines[line - 1]
            indent = len(src) - len(src.lstrip())
            if col <= indent + 1:  # error is at the start of the line -> ';' missing on previous line
                target = _previous_code_line(code_lines, line)
        fields = {k: v for k, v in rm.groupdict().items() if v}
        fields.setdefault("name", fields.get("name2", "?"))
        fields["line"] = target
        try:
            plain = template.format(**fields)
        except (KeyError, IndexError):
            plain = template
        return Explanation(error_type, line, target, plain, raw=first.group(0))
    return Explanation("other_error", line, line, f"The compiler found a problem on line {line}: {msg}",
                       raw=first.group(0))


def explain_result(result: dict, code: str, focus_line: int | None) -> Explanation | None:
    """Explain the outcome of c_runner.compile_and_test for the adaptive UI and the logs."""
    outcome = result.get("outcome")
    if outcome == "compile_error":
        return explain_compile(result.get("compile_output", ""), code) or Explanation(
            "compile_other", None, None, "The program did not compile. See the compiler output.")
    failed = result.get("failed_test") or {}
    which = "the sample input" if failed.get("visible") else "another test input"
    if outcome == "timeout":
        return Explanation("timeout", None, focus_line,
                           f"The program never finished on {which}. A loop is probably not making progress "
                           "towards its exit condition.")
    if outcome == "runtime_error":
        rc = failed.get("returncode")
        etype, plain = RUNTIME_CODES.get(rc, ("runtime_error", f"The program crashed (exit code {rc})."))
        return Explanation(etype, None, result.get("warning_line") or focus_line, plain)
    if outcome == "mismatch":
        if failed.get("visible"):
            plain = "The program runs, but its output does not match the expected output for the sample input."
        else:
            plain = "The program passes the sample input but gives a wrong answer for another input."
        return Explanation("wrong_output", None, focus_line, plain)
    return None
