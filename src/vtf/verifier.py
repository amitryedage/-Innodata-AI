import math
import re
import string

from vtf.schemas import AnswerValue, ModelResponse, Task, Verdict

PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]+")
CLAUSE_SPLIT_RE = re.compile(
    r"(?:\n+|(?<=[.!?])\s+|\s*(?:;|,\s*(?:so|therefore|thus|hence|while|whereas|but))\s*|"
    r"\b(?:therefore|thus|hence)\b[:,]?\s*)",
    re.IGNORECASE,
)
ANSWER_MARKER_RE = re.compile(
    r"(?:(?:final\s+answer|answer|conclusion|result)\s*[:=\-]\s*|"
    r"the\s+(?:correct\s+)?answer\s+is\s*[:=\-]?\s*)(.+)$",
    re.IGNORECASE,
)

REFUSAL_FINISH_REASONS: frozenset[str] = frozenset(
    {"content_filter", "safety", "recitation", "refusal", "prohibited_content", "spii"}
)
REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi\s+(?:cannot|can't|am\s+unable\s+to|must\s+decline)\b", re.IGNORECASE),
    re.compile(r"\bi'm\s+unable\s+to\b", re.IGNORECASE),
    re.compile(r"\bunable\s+to\s+(?:assist|answer|determine|read|fulfill|verify)\b", re.IGNORECASE),
    re.compile(r"\bas\s+an\s+ai\b.*\b(?:cannot|can't|unable)\b", re.IGNORECASE),
    re.compile(r"\bsorry,?\s+i\s+(?:cannot|can't)\b", re.IGNORECASE),
)

UNITS_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
SCALE_WORDS: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "m": 1_000_000.0,
    "million": 1_000_000.0,
    "b": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
}

NUMERIC_TOKEN_RE = re.compile(
    r"(?:[$€£~≈]\s*)?"
    r"(?<![A-Za-z0-9_])"
    r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(k|m|b|thousand|million|billion|%)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)

WORD_NUM_PART = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)"
)
WORD_NUMBER_RE = re.compile(
    rf"\b(?:(negative|minus)\s+)?({WORD_NUM_PART}(?:[\s-]+(?:and[\s-]+)?{WORD_NUM_PART})*)\b",
    re.IGNORECASE,
)

REFUSAL_MARKER_TAIL_RE = re.compile(
    r"\b(?:unknown|n/?a|none|unavailable|cannot|can't|unable|decline|refuse)\b",
    re.IGNORECASE,
)

COMPARATIVE_SUBJECT_RE = re.compile(
    r"\b([A-Za-z0-9][A-Za-z0-9_-]*)\s+(?:is|are)\s+"
    r"(?:taller|larger|higher|greater|bigger|longer|more)\s+than\b",
    re.IGNORECASE,
)

SUPERLATIVE_TARGET_RE = re.compile(
    r"(?:is|are|appears\s+to\s+be|answer\s+is|tallest\s+(?:bar|is)|largest\s+(?:is)?|"
    r"highest\s+(?:is)?|option|choice)\s+([A-Za-z0-9][A-Za-z0-9_-]*)",
    re.IGNORECASE,
)


def normalize_label(text: str) -> str:
    cleaned = PUNCT_RE.sub(" ", text).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def is_refusal_response(response: ModelResponse) -> bool:
    finish = (response.finish_reason or "").strip().lower()
    if finish in REFUSAL_FINISH_REASONS:
        return True
    text = response.text.strip()
    if not text:
        return False
    marker = ANSWER_MARKER_RE.search(text)
    if marker is not None:
        tail = marker.group(1).strip()
        tail_refused = any(p.search(tail) for p in REFUSAL_PATTERNS) or bool(
            REFUSAL_MARKER_TAIL_RE.search(tail)
        )
        if not tail_refused:
            return False
    return any(pattern.search(text) for pattern in REFUSAL_PATTERNS)


def _conclusive_clauses(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    clauses: list[str] = []
    marker_matches = list(ANSWER_MARKER_RE.finditer(stripped))
    if marker_matches:
        clauses.append(marker_matches[-1].group(1).strip())
    parts = [part.strip() for part in CLAUSE_SPLIT_RE.split(stripped) if part.strip()]
    clauses.extend(reversed(parts))
    return clauses


def _candidate_labels(task: Task) -> list[str]:
    if task.choices:
        return [str(choice) for choice in task.choices]
    candidate_labels = task.data.get("candidate_labels")
    if isinstance(candidate_labels, list):
        return [str(label) for label in candidate_labels]
    raw_labels = task.data.get("labels")
    if isinstance(raw_labels, list):
        return [str(label) for label in raw_labels]
    return []


def _find_candidate_in_clause(clause: str, candidates: list[str]) -> str | None:
    ordered = sorted(candidates, key=len, reverse=True)
    matches: list[tuple[int, str]] = []
    for cand in ordered:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(cand)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        for m in pattern.finditer(clause):
            matches.append((m.start(), cand))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][1]

    for m in COMPARATIVE_SUBJECT_RE.finditer(clause):
        token = normalize_label(m.group(1))
        for cand in ordered:
            if normalize_label(cand) == token:
                return cand

    for m in SUPERLATIVE_TARGET_RE.finditer(clause):
        token = normalize_label(m.group(1))
        for cand in ordered:
            if normalize_label(cand) == token:
                return cand

    matches.sort(key=lambda item: item[0])
    return matches[-1][1]


def extract_label(text: str, task: Task) -> str | None:
    candidates = _candidate_labels(task)
    clauses = _conclusive_clauses(text)
    if candidates:
        for clause in clauses:
            found = _find_candidate_in_clause(clause, candidates)
            if found is not None:
                return found
        return None

    for clause in clauses:
        cleaned = clause.strip().strip("*`\"'.,!?;:")
        if cleaned and len(cleaned.split()) <= 4:
            return cleaned
    return None


def _parse_word_number(phrase: str) -> float | None:
    tokens = [t for t in re.split(r"[\s-]+", phrase.strip().lower()) if t and t != "and"]
    if not tokens:
        return None
    total = 0
    current = 0
    matched_any = False
    for tok in tokens:
        if tok in UNITS_WORDS:
            current += UNITS_WORDS[tok]
            matched_any = True
        elif tok in TENS_WORDS:
            current += TENS_WORDS[tok]
            matched_any = True
        elif tok == "hundred":
            current = (current or 1) * 100
            matched_any = True
        elif tok in SCALE_WORDS:
            total += (current or 1) * int(SCALE_WORDS[tok])
            current = 0
            matched_any = True
        else:
            return None
    if not matched_any:
        return None
    return float(total + current)


def extract_number(text: str, *, unit_scale: float = 1.0) -> float | None:
    for clause in _conclusive_clauses(text):
        candidates: list[tuple[int, float]] = []

        for match in NUMERIC_TOKEN_RE.finditer(clause):
            raw_num = match.group(1).replace(",", "")
            suffix = (match.group(2) or "").lower()
            value = float(raw_num)
            if suffix in SCALE_WORDS:
                value *= SCALE_WORDS[suffix]
                if unit_scale != 1.0 and unit_scale > 0.0:
                    value /= unit_scale
            candidates.append((match.end(), value))

        for match in WORD_NUMBER_RE.finditer(clause):
            sign = -1.0 if match.group(1) else 1.0
            body = match.group(2) or ""
            parsed = _parse_word_number(body)
            if parsed is None:
                continue
            value = sign * parsed
            has_scale = any(
                scale_word in re.split(r"[\s-]+", body.lower())
                for scale_word in ("thousand", "million", "billion")
            )
            if has_scale and unit_scale != 1.0 and unit_scale > 0.0:
                value /= unit_scale
            candidates.append((match.end(), value))

        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[-1][1]
    return None


def extract_boolean(text: str) -> bool | None:
    for clause in _conclusive_clauses(text):
        matches = list(
            re.finditer(r"\b(yes|true|correct|no|false|incorrect)\b", clause, re.IGNORECASE)
        )
        if matches:
            token = matches[-1].group(1).lower()
            return token in {"yes", "true", "correct"}
    return None


def _numbers_match(parsed: float, expected: float, task: Task) -> bool:
    if task.tolerance is None:
        return math.isclose(parsed, expected, rel_tol=1e-9, abs_tol=1e-9)
    if task.tolerance_mode == "relative":
        allowed_diff = max(abs(expected) * (task.tolerance / 100.0), 1e-9)
        return abs(parsed - expected) <= allowed_diff
    return abs(parsed - expected) <= task.tolerance + 1e-9


def verify_task(task: Task, response: ModelResponse) -> Verdict:
    expected: AnswerValue = task.correct_answer
    if response.error:
        return Verdict(
            task_id=task.task_id,
            provider=response.provider,
            model_id=response.model_id,
            outcome="error",
            correct=False,
            parsed_answer=None,
            expected_answer=expected,
            raw_text=response.text,
            reason=response.error,
        )

    if is_refusal_response(response):
        return Verdict(
            task_id=task.task_id,
            provider=response.provider,
            model_id=response.model_id,
            outcome="refused",
            correct=False,
            parsed_answer=None,
            expected_answer=expected,
            raw_text=response.text,
            reason=response.finish_reason or "Model refused to answer",
        )

    if not normalize_label(response.text):
        reason = (
            "Empty response text"
            if not response.text.strip()
            else "No alphanumeric answer found"
        )
        return Verdict(
            task_id=task.task_id,
            provider=response.provider,
            model_id=response.model_id,
            outcome="unparseable",
            correct=False,
            parsed_answer=None,
            expected_answer=expected,
            raw_text=response.text,
            reason=reason,
        )

    if task.answer_type == "number":
        parsed_num = extract_number(response.text, unit_scale=task.unit_scale)
        if parsed_num is None:
            return Verdict(
                task_id=task.task_id,
                provider=response.provider,
                model_id=response.model_id,
                outcome="unparseable",
                correct=False,
                parsed_answer=None,
                expected_answer=expected,
                raw_text=response.text,
                reason="Could not parse numeric answer",
            )
        expected_num = float(expected)
        is_correct = _numbers_match(parsed_num, expected_num, task)
        return Verdict(
            task_id=task.task_id,
            provider=response.provider,
            model_id=response.model_id,
            outcome="correct" if is_correct else "incorrect",
            correct=is_correct,
            parsed_answer=parsed_num,
            expected_answer=expected,
            raw_text=response.text,
        )

    if task.answer_type == "boolean":
        parsed_bool = extract_boolean(response.text)
        if parsed_bool is None:
            return Verdict(
                task_id=task.task_id,
                provider=response.provider,
                model_id=response.model_id,
                outcome="unparseable",
                correct=False,
                parsed_answer=None,
                expected_answer=expected,
                raw_text=response.text,
                reason="Could not parse boolean answer",
            )
        expected_bool = (
            expected
            if isinstance(expected, bool)
            else normalize_label(str(expected)) in {"yes", "true", "1"}
        )
        is_correct = parsed_bool is expected_bool
        return Verdict(
            task_id=task.task_id,
            provider=response.provider,
            model_id=response.model_id,
            outcome="correct" if is_correct else "incorrect",
            correct=is_correct,
            parsed_answer=parsed_bool,
            expected_answer=expected,
            raw_text=response.text,
        )

    parsed_label = extract_label(response.text, task)
    if parsed_label is None:
        return Verdict(
            task_id=task.task_id,
            provider=response.provider,
            model_id=response.model_id,
            outcome="unparseable",
            correct=False,
            parsed_answer=None,
            expected_answer=expected,
            raw_text=response.text,
            reason="Could not extract label or choice",
        )

    is_correct = normalize_label(parsed_label) == normalize_label(str(expected))
    return Verdict(
        task_id=task.task_id,
        provider=response.provider,
        model_id=response.model_id,
        outcome="correct" if is_correct else "incorrect",
        correct=is_correct,
        parsed_answer=parsed_label,
        expected_answer=expected,
        raw_text=response.text,
    )
