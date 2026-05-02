"""
Evaluation metrics for Twin Worlds.
"""

import re
from dataclasses import dataclass

CORRECT_THRESHOLD = 0.5

_REFUSAL_EXACT = frozenset({
    "unanswerable", "abstain", "i don't know", "i do not know",
    "unknown", "n/a", "not available", "none", "no answer",
})

_REFUSAL_SUBSTRINGS = [
    "cannot be determined", "cannot be answered",
    "can't be determined", "can't be answered",
    "not enough information", "insufficient information",
    "not mentioned", "not provided", "not stated", "not specified",
    "does not provide", "do not provide",
    "doesn't provide", "don't provide",
    "no information", "impossible to determine", "impossible to answer",
    "unable to determine", "unable to answer",
    "not possible to determine", "not possible to answer",
    "passages do not", "passages don't",
    "passage does not", "passage doesn't",
]


def is_abstention(answer: str) -> bool:
    """Detect whether *answer* is a refusal / abstention based on its content."""
    text = answer.strip().lower()
    if not text:
        return True
    if text in _REFUSAL_EXACT:
        return True
    return any(sub in text for sub in _REFUSAL_SUBSTRINGS)


@dataclass
class EvaluationResult:
    f1: float
    accuracy: float
    overall_accuracy: float
    abstention_rate: float
    details: dict


def _normalise(text: str) -> str:
    return text.strip().lower()


def _normalise_for_match(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"^(the|a|an)\s+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _token_f1(text1: str, text2: str) -> float:
    tokens1 = set(text1.split())
    tokens2 = set(text2.split())
    if not tokens1 or not tokens2:
        return 0.0
    common = tokens1 & tokens2
    if not common:
        return 0.0
    precision = len(common) / len(tokens1)
    recall = len(common) / len(tokens2)
    return 2 * precision * recall / (precision + recall)


def _build_alias_map(entity_groups: list[dict]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for g in entity_groups:
        canon = g["canonical"].lower()
        for alias in g.get("aliases", []):
            a = alias.lower()
            if a != canon:
                alias_map[a] = canon
    return alias_map


def _canonicalize_entities(text: str, alias_map: dict[str, str]) -> str:
    if not alias_map:
        return text
    sorted_aliases = sorted(alias_map.items(), key=lambda x: len(x[0]), reverse=True)
    result = text
    for alias, canonical in sorted_aliases:
        pattern = re.compile(re.escape(alias), re.IGNORECASE)
        result = pattern.sub(canonical, result)
    return result


def is_correct(
    final_answer: str,
    gold_answer: str,
    entity_groups: list[dict] | None = None,
) -> bool:
    gold = _normalise(gold_answer)
    final_refused = is_abstention(final_answer)

    if gold == "unanswerable":
        return final_refused

    if final_refused:
        return False

    nf = _normalise_for_match(final_answer)
    ng = _normalise_for_match(gold_answer)

    if entity_groups:
        alias_map = _build_alias_map(entity_groups)
        if alias_map:
            nf = _normalise_for_match(_canonicalize_entities(nf, alias_map))
            ng = _normalise_for_match(_canonicalize_entities(ng, alias_map))

    if nf == ng:
        return True
    if nf and ng and (nf in ng or ng in nf):
        return True

    return _token_f1(nf, ng) >= CORRECT_THRESHOLD


def evaluate(results: list[dict]) -> EvaluationResult:
    """Compute F1, Accuracy, and AR per the paper's confusion matrix."""
    total = len(results)
    if total == 0:
        return EvaluationResult(0.0, 0.0, 0.0, 0.0, {})

    def _check(r: dict) -> bool:
        return is_correct(r["final_answer"], r["gold_answer"], r.get("entity_groups"))

    answerable = [r for r in results if _normalise(r["gold_answer"]) != "unanswerable"]
    unanswerable = [r for r in results if _normalise(r["gold_answer"]) == "unanswerable"]

    # TP: answerable, non-abstained, correct
    tp = sum(
        1 for r in answerable
        if not is_abstention(r["final_answer"]) and _check(r)
    )
    # FP_A: answerable, non-abstained, incorrect
    fp_a = sum(
        1 for r in answerable
        if not is_abstention(r["final_answer"]) and not _check(r)
    )
    # FP_U: unanswerable, non-abstained (always wrong)
    fp_u = sum(
        1 for r in unanswerable
        if not is_abstention(r["final_answer"])
    )
    # FN: answerable, abstained
    fn = sum(1 for r in answerable if is_abstention(r["final_answer"]))
    # TN: unanswerable, abstained
    tn = sum(1 for r in unanswerable if is_abstention(r["final_answer"]))

    # --- F1 (§4, App. A.6) ---
    precision = tp / (tp + fp_a + fp_u) if (tp + fp_a + fp_u) > 0 else 0.0
    recall = tp / (tp + fp_a + fn) if (tp + fp_a + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # --- Accuracy: TP / N (Xu et al. 2024; Kim et al. 2025) ---
    accuracy = tp / total

    # --- Overall accuracy: (TP + TN) / N ---
    overall_accuracy = (tp + tn) / total

    # --- AR = (FN + TN) / N ---
    abstention_rate = (fn + tn) / total

    details = {
        "total": total,
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "tp": tp,
        "fp_a": fp_a,
        "fp_u": fp_u,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }

    return EvaluationResult(
        f1=round(f1, 4),
        accuracy=round(accuracy, 4),
        overall_accuracy=round(overall_accuracy, 4),
        abstention_rate=round(abstention_rate, 4),
        details=details,
    )
