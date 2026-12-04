import re
import string

from vtf.schemas import ModelResponse, Task, Verdict

PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]+")


def normalize_label(text: str) -> str:
    cleaned = PUNCT_RE.sub(" ", text).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def verify_task(task: Task, response: ModelResponse) -> Verdict:
    expected = str(task.correct_answer)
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

    normalized_response = normalize_label(response.text)
    if not normalized_response:
        reason = (
            "Empty response text"
            if not response.text.strip()
            else "No alphanumeric label found"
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

    normalized_expected = normalize_label(expected)
    is_correct = normalized_response == normalized_expected
    return Verdict(
        task_id=task.task_id,
        provider=response.provider,
        model_id=response.model_id,
        outcome="correct" if is_correct else "incorrect",
        correct=is_correct,
        parsed_answer=response.text.strip(),
        expected_answer=expected,
        raw_text=response.text,
    )
