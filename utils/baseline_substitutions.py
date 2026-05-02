import random
import re
from typing import TYPE_CHECKING, Callable

from framework.entity_extraction import EntityMap
from framework.world_substitution import SYNTHETIC_INVENTORIES, _generate_overflow_name

if TYPE_CHECKING:
    from llm_backbones.base import LLMBackbone


_PLACEHOLDER_RE = re.compile(r"\b([A-Z]+_\d+)\b")


def _replace_placeholders(delex_text: str, forward: dict[str, str]) -> str:
    result = delex_text
    for placeholder, replacement in sorted(
        forward.items(), key=lambda x: len(x[0]), reverse=True
    ):
        result = re.sub(r"\b" + re.escape(placeholder) + r"\b", replacement, result)
    return result


def _build_inverse(forward: dict[str, str], original_map: dict[str, str]) -> dict[str, str]:
    return {replacement.lower(): original_map[ph] for ph, replacement in forward.items()}


_UNTYPED_POOL: list[str] = [
    name for names in SYNTHETIC_INVENTORIES.values() for name in names
]

_REAL_PERSONS: list[str] = [
    "Albert Einstein", "Marie Curie", "Isaac Newton", "Charles Darwin",
    "Ada Lovelace", "Nikola Tesla", "Alan Turing", "Rosalind Franklin",
    "Carl Sagan", "Stephen Hawking", "Richard Feynman", "Lise Meitner",
    "Galileo Galilei", "Max Planck", "Niels Bohr", "Werner Heisenberg",
]
_REAL_ORGS: list[str] = [
    "Harvard University", "Oxford University", "MIT", "Stanford University",
    "NASA", "WHO", "UNESCO", "CERN", "Amnesty International",
    "Red Cross", "World Bank", "UNICEF", "Greenpeace", "IMF",
]
_REAL_LOCATIONS: list[str] = [
    "Tokyo", "Paris", "Cairo", "Sydney", "Buenos Aires", "Toronto",
    "Nairobi", "Oslo", "Bangkok", "Lisbon", "Amsterdam", "Vienna",
    "Seoul", "Cape Town", "Mumbai", "Warsaw",
]

_COUNTERFACTUAL_POOLS: dict[str, list[str]] = {
    "PERSON": _REAL_PERSONS,
    "ORG": _REAL_ORGS,
    "LOCATION": _REAL_LOCATIONS,
}

_RANDOM_WORDS: list[str] = [
    "apple", "bridge", "candle", "drawer", "engine", "fabric", "garden",
    "hammer", "island", "jungle", "kettle", "lantern", "mirror", "needle",
    "orange", "pillar", "quartz", "ribbon", "socket", "tunnel", "umbrella",
    "vessel", "wallet", "xylem", "yellow", "zipper", "basket", "cobalt",
    "dynasty", "falcon", "gravel", "harbor", "inlet", "jasper", "kindle",
]

_PARAPHRASE_SYSTEM = (
    "You are a precise text editor. Paraphrase the passage below using "
    "different wording and sentence structure, but preserve ALL named entities "
    "(people, organisations, locations, dates) exactly as they appear. "
    "Do not add, remove, or alter any facts. Output only the paraphrased text."
)
_PARAPHRASE_USER = "Passage:\n{text}\n\nParaphrased passage:"


def untyped_substitution(
    delex_text: str,
    entity_map: EntityMap,
    rng: random.Random | None = None,
) -> tuple[str, dict[str, str]]:
    if rng is None:
        rng = random.Random()
    pool = _UNTYPED_POOL.copy()
    rng.shuffle(pool)
    original_map = dict(entity_map.placeholder_to_original)
    forward: dict[str, str] = {}
    used: set[str] = set()
    pool_iter = iter(pool)
    for group in entity_map.groups:
        ph = group.placeholder
        original = group.canonical
        chosen = None
        for candidate in pool_iter:
            if candidate.lower() != original.lower() and candidate not in used:
                chosen = candidate
                used.add(candidate)
                break
        if chosen is None:
            chosen = _generate_overflow_name("PERSON", len(used))
            used.add(chosen)
        forward[ph] = chosen
    return _replace_placeholders(delex_text, forward), _build_inverse(forward, original_map)


def counterfactual_substitution(
    delex_text: str,
    entity_map: EntityMap,
    rng: random.Random | None = None,
) -> tuple[str, dict[str, str]]:
    if rng is None:
        rng = random.Random()
    original_map = dict(entity_map.placeholder_to_original)
    forward: dict[str, str] = {}
    used: dict[str, set[str]] = {t: set() for t in _COUNTERFACTUAL_POOLS}
    for group in entity_map.groups:
        ph = group.placeholder
        etype = group.entity_type
        original = group.canonical
        if etype == "DATE":
            offset = rng.choice(list(range(-10, 0)) + list(range(1, 11)))
            year_re = re.compile(r"\b(\d{4})\b")
            chosen = year_re.sub(lambda m: str(int(m.group(1)) + offset), original)
        else:
            pool = _COUNTERFACTUAL_POOLS.get(etype, _REAL_PERSONS)
            available = [
                e for e in pool
                if e.lower() != original.lower() and e not in used.get(etype, set())
            ]
            if not available:
                available = [e for e in pool if e.lower() != original.lower()]
            chosen = rng.choice(available) if available else f"Real_{etype}_{len(forward)}"
            used.setdefault(etype, set()).add(chosen)
        forward[ph] = chosen
    return _replace_placeholders(delex_text, forward), _build_inverse(forward, original_map)


def surface_paraphrase(
    delex_text: str,
    entity_map: EntityMap,
    rng: random.Random | None = None,
    backbone: "LLMBackbone | None" = None,
) -> tuple[str, dict[str, str]]:
    if backbone is not None:
        paraphrased = backbone.generate(
            _PARAPHRASE_SYSTEM, _PARAPHRASE_USER.format(text=delex_text)
        ).strip()
    else:
        paraphrased = delex_text
    return paraphrased, {}


def random_replacement(
    delex_text: str,
    entity_map: EntityMap,
    rng: random.Random | None = None,
) -> tuple[str, dict[str, str]]:
    if rng is None:
        rng = random.Random()
    original_map = dict(entity_map.placeholder_to_original)
    forward: dict[str, str] = {}
    word_pool = _RANDOM_WORDS.copy()
    rng.shuffle(word_pool)
    pool_iter = iter(word_pool)
    for group in entity_map.groups:
        ph = group.placeholder
        chosen = next(pool_iter, None)
        if chosen is None:
            chosen = f"item{len(forward) + 1}"
        forward[ph] = chosen
    return _replace_placeholders(delex_text, forward), _build_inverse(forward, original_map)


BASELINE_STRATEGIES: dict[str, Callable] = {
    "untyped_sub": untyped_substitution,
    "counterfactual": counterfactual_substitution,
    "paraphrase": surface_paraphrase,
    "random_repl": random_replacement,
}


def compute_wtr(
    question: str,
    passages: list[str],
    entity_map: EntityMap,
    strategy: Callable,
    backbone: "LLMBackbone",
    ref_answer: str,
    k: int = 3,
    rng: random.Random | None = None,
    paraphrase_backbone: "LLMBackbone | None" = None,
) -> float:
    from framework.prompts import QA_SYSTEM_PROMPT, build_qa_prompt, clean_llm_answer
    from framework.world_substitution import inverse_map_answer

    if rng is None:
        rng = random.Random()

    _SEP = "\n<<<SEP>>>\n"
    hits = 0

    for _ in range(k):
        combined = _SEP.join([question] + passages)

        if strategy is surface_paraphrase:
            sub_combined, inv = strategy(
                combined, entity_map, rng=rng,
                backbone=paraphrase_backbone or backbone,
            )
        else:
            sub_combined, inv = strategy(combined, entity_map, rng=rng)

        parts = sub_combined.split(_SEP)
        sub_question = parts[0] if parts else question
        sub_passages = parts[1:] if len(parts) > 1 else passages

        raw = backbone.generate(
            system_prompt=QA_SYSTEM_PROMPT,
            user_prompt=build_qa_prompt(sub_question, sub_passages),
        )
        sub_answer = clean_llm_answer(raw)

        if inv:
            class _Inv:
                inverse = inv
            mapped = inverse_map_answer(sub_answer, _Inv())
        else:
            mapped = sub_answer

        if mapped.strip().lower() == ref_answer.strip().lower():
            hits += 1

    return hits / k if k > 0 else 0.0
