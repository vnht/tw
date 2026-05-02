"""Prompt templates for the TW framework."""

import re

# ---------------------------------------------------------------------------
# QA prompts  (backbone model)
# ---------------------------------------------------------------------------

QA_SYSTEM_PROMPT = (
    "You are a precise question-answering system. "
    "Answer the question based ONLY on the provided passages. "
    'If the answer cannot be determined from the passages alone, respond with exactly "unanswerable". '
    "Give a concise answer — typically a few words or a short phrase. "
    "Do not explain your reasoning."
)

QA_USER_PROMPT_TEMPLATE = """Passages:
{passages}

Question: {question}

Answer:"""

# ---------------------------------------------------------------------------
# LLM judge prompts  (App. A.5)
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = (
    "You are an evaluation assistant. Answer yes or no only."
)

JUDGE_USER_TEMPLATE = (
    "Does the following answer correctly answer the question given the gold answer? "
    "Answer yes or no only.\n"
    "Question: {question}\n"
    "Gold answer: {gold}\n"
    "Model answer: {pred}"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def format_passages(passages: list[str]) -> str:
    parts = []
    for i, p in enumerate(passages, 1):
        parts.append(f"[{i}] {p.strip()}")
    return "\n---\n".join(parts)


def build_qa_prompt(question: str, passages: list[str]) -> str:
    formatted = format_passages(passages)
    return QA_USER_PROMPT_TEMPLATE.format(passages=formatted, question=question)


_REFUSAL_PATTERNS = [
    "cannot be determined",
    "cannot be answered",
    "can't be determined",
    "can't be answered",
    "not enough information",
    "insufficient information",
    "not mentioned in",
    "not provided in",
    "not stated in",
    "does not provide",
    "do not provide",
    "doesn't provide",
    "don't provide",
    "no information",
    "impossible to determine",
    "unable to determine",
    "i don't know",
    "i do not know",
    "passages do not",
    "passages don't",
    "passage does not",
    "passage doesn't",
]


def clean_llm_answer(answer: str) -> str:
    """Post-process LLM output to extract the core answer.

    Normalizes common refusal phrases to the canonical "unanswerable".
    """
    answer = answer.strip()
    for prefix in [
        "based on the passages,",
        "based on the provided passages,",
        "according to the passages,",
        "the answer is",
        "answer:",
    ]:
        if answer.lower().startswith(prefix):
            answer = answer[len(prefix):].strip()
    answer = answer.rstrip(".")
    if len(answer) > 2 and answer.startswith('"') and answer.endswith('"'):
        answer = answer[1:-1]
    answer = re.sub(r"\s+", " ", answer).strip()

    low = answer.lower()
    if low in ("unanswerable", "n/a", "unknown", "none", "no answer"):
        return "unanswerable"
    if any(pat in low for pat in _REFUSAL_PATTERNS):
        return "unanswerable"

    return answer
