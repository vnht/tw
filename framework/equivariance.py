"""
Core equivariance testing and abstention logic for Twin Worlds (TW).

Per the paper (§3):
- k twin worlds are generated via typed bijective substitutions.
- The Agree function uses an independent LLM judge (LLaMA-3-70B).
- Equivariance score s(q,C) = mean S_π across twin worlds.
- Abstain when s(q,C) < τ  (single threshold, default 0.60).
"""

import logging
import os

from .entity_extraction import delexicalize
from .prompts import (
    QA_SYSTEM_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    JUDGE_USER_TEMPLATE,
    build_qa_prompt,
    clean_llm_answer,
)
from .world_substitution import (
    WorldSubstitution,
    generate_substitutions,
    inverse_map_answer,
    relexicalize_text,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Agreement via LLM judge  (App. A.5)
# ---------------------------------------------------------------------------

_judge_backbone = None


def _get_judge():
    """Lazy-initialise the LLM judge (independent of evaluation backbones)."""
    global _judge_backbone
    if _judge_backbone is None:
        from llm_backbones.together_backbone import TogetherBackbone
        model = os.getenv(
            "TW_JUDGE_MODEL",
            "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        )
        _judge_backbone = TogetherBackbone(model=model, temperature=0.0)
        logger.info("LLM judge initialised: %s", model)
    return _judge_backbone


def llm_judge_agree(question: str, answer1: str, answer2: str) -> float:
    """Use the LLM judge to determine if *answer2* agrees with *answer1*.

    Returns 1.0 for agreement, 0.0 for disagreement.
    """
    a1 = answer1.strip().lower()
    a2 = answer2.strip().lower()
    if a1 == a2:
        return 1.0
    if a1 in ("unanswerable", "abstain") and a2 in ("unanswerable", "abstain"):
        return 1.0
    if (a1 in ("unanswerable", "abstain")) != (a2 in ("unanswerable", "abstain")):
        return 0.0

    judge = _get_judge()
    prompt = JUDGE_USER_TEMPLATE.format(
        question=question, gold=answer1, pred=answer2
    )
    try:
        response = judge.generate(
            system_prompt=JUDGE_SYSTEM_PROMPT, user_prompt=prompt
        )
        return 1.0 if response.strip().lower().startswith("yes") else 0.0
    except Exception as exc:
        logger.warning("Judge call failed, falling back to exact match: %s", exc)
        return 1.0 if a1 == a2 else 0.0


# ---------------------------------------------------------------------------
# Framework
# ---------------------------------------------------------------------------


class TwinWorldsFramework:
    """End-to-end Twin Worlds equivariance-based abstention framework.

    Parameters
    ----------
    llm_backbone : LLMBackbone
        Language model used for QA inference.
    k : int
        Number of twin worlds (paper default: 3).
    tau : float
        Equivariance threshold (paper default: 0.60).
    """

    def __init__(
        self,
        llm_backbone,
        k: int = 3,
        tau: float = 0.60,
    ):
        self.llm = llm_backbone
        self.k = k
        self.tau = tau

    def query_llm(self, question: str, passages: list[str]) -> str:
        prompt = build_qa_prompt(question, passages)
        raw = self.llm.generate(
            system_prompt=QA_SYSTEM_PROMPT,
            user_prompt=prompt,
        )
        return clean_llm_answer(raw)

    def _evaluate_substitution(
        self,
        question: str,
        delex_q: str,
        delex_passages: list[str],
        substitution: WorldSubstitution,
        ref_answer: str,
    ) -> tuple[float, dict]:
        sub_q = relexicalize_text(delex_q, substitution)
        sub_passages = [relexicalize_text(p, substitution) for p in delex_passages]

        sub_answer = self.query_llm(sub_q, sub_passages)
        mapped_answer = inverse_map_answer(sub_answer, substitution)
        score = llm_judge_agree(question, ref_answer, mapped_answer)

        detail = {
            "substituted_question": sub_q,
            "raw_answer": sub_answer,
            "mapped_answer": mapped_answer,
            "agreement": score,
            "mapping_sample": dict(list(substitution.forward.items())[:5]),
        }

        logger.info(
            "  [TW] raw='%s'  mapped='%s'  ref='%s'  agree=%.2f",
            sub_answer,
            mapped_answer,
            ref_answer,
            score,
        )
        return score, detail

    def evaluate_sample(
        self,
        question: str,
        passages: list[str],
    ) -> dict:
        """Run the full TW pipeline on one (question, passages) pair."""
        ref_answer = self.query_llm(question, passages)
        logger.info("Reference answer: %s", ref_answer)

        delex_q, delex_passages, entity_map = delexicalize(question, passages)
        logger.info("Detected %d entity groups", len(entity_map.groups))

        subs = generate_substitutions(entity_map, k=self.k)

        scores, details = [], []
        for sub in subs:
            score, detail = self._evaluate_substitution(
                question, delex_q, delex_passages, sub, ref_answer
            )
            scores.append(score)
            details.append(detail)

        s = sum(scores) / len(scores) if scores else 1.0

        should_answer = s >= self.tau
        final_answer = ref_answer if should_answer else "abstain"

        return {
            "question": question,
            "ref_answer": ref_answer,
            "final_answer": final_answer,
            "equivariance_score": s,
            "should_answer": should_answer,
            "tw_details": details,
            "entity_groups": [
                {
                    "canonical": g.canonical,
                    "type": g.entity_type,
                    "placeholder": g.placeholder,
                    "aliases": g.aliases,
                }
                for g in entity_map.groups
            ],
        }
