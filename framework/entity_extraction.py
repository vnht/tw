"""
NER-based entity extraction and delexicalization.

Implements the first step of typed bijective world substitutions:
detect entity spans with SpaCy, merge aliases, and replace mentions
with typed indexed placeholders (e.g. PERSON_1, ORG_1).

Per the paper (§4, App. A.4):
- Uses SpaCy ``en_core_web_trf`` for NER.
- Maps to 4 coarse types: PERSON, ORG, LOCATION (GPE+LOC), DATE.
- Other SpaCy types (WORK_OF_ART, EVENT, …) are left in place.
- Alias merging uses strict substring matching.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field

import spacy

SPACY_TO_COARSE: dict[str, str] = {
    "PERSON": "PERSON",
    "ORG": "ORG",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "DATE": "DATE",
}

SUPPORTED_COARSE_TYPES = frozenset(SPACY_TO_COARSE.values())

MIN_ENTITY_LENGTH = 2
_PURE_NUMERIC = re.compile(r"^\d+$")
_POSSESSIVE_SUFFIX = re.compile(r"[''\u2019]s$")

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_trf")
        except OSError:
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


@dataclass
class EntityGroup:
    canonical: str
    entity_type: str
    aliases: list[str] = field(default_factory=list)
    placeholder: str = ""

    @property
    def all_forms(self) -> list[str]:
        return [self.canonical] + self.aliases


@dataclass
class EntityMap:
    groups: list[EntityGroup]
    placeholder_to_original: dict[str, str]
    original_to_placeholder: dict[str, str]


def _clean_entity_text(text: str) -> str:
    text = text.strip()
    text = _POSSESSIVE_SUFFIX.sub("", text)
    text = text.rstrip(".,;:")
    return text.strip()


def _are_likely_aliases(short: str, long: str) -> bool:
    """Paper App. A.4: 'a mention is treated as an alias of an earlier
    entity if it is a strict substring of the canonical form'."""
    s = short.lower().strip()
    l = long.lower().strip()
    return s in l


def extract_raw_entities(
    texts: list[str],
) -> tuple[list[tuple[str, str]], dict[str, set[int]]]:
    """Run SpaCy NER on *texts*, map to coarse types, deduplicate.

    Returns (entity_list, cooccurrence_map) where cooccurrence_map
    maps each lowered entity form to the set of text indices it appears in.
    This allows alias resolution to be scoped to co-occurring passages.
    """
    nlp = get_nlp()
    entities: set[tuple[str, str]] = set()
    seen_texts: dict[str, str] = {}
    form_to_passages: dict[str, set[int]] = defaultdict(set)

    for text_idx, text in enumerate(texts):
        doc = nlp(text)
        for ent in doc.ents:
            coarse = SPACY_TO_COARSE.get(ent.label_)
            if coarse is None:
                continue
            cleaned = _clean_entity_text(ent.text)
            if len(cleaned) < MIN_ENTITY_LENGTH:
                continue
            if _PURE_NUMERIC.match(cleaned):
                continue

            if coarse == "DATE" and not re.search(r"\b\d{4}\b", cleaned):
                continue

            text_lower = cleaned.lower()
            if text_lower in seen_texts:
                etype = seen_texts[text_lower]
            else:
                etype = coarse
                seen_texts[text_lower] = etype

            entities.add((cleaned, etype))
            form_to_passages[text_lower].add(text_idx)

    return list(entities), dict(form_to_passages)


def group_entities(
    raw_entities: list[tuple[str, str]],
    form_to_passages: dict[str, set[int]] | None = None,
) -> list[EntityGroup]:
    """Group raw entities by type and merge likely aliases.

    A short form is only aliased to a longer canonical form if they
    co-occur in at least one passage (preventing cross-passage homonym
    merging, e.g. "Seki" the mathematician ≠ "Tsutomu Seki" the astronomer).
    """
    by_type: dict[str, list[str]] = defaultdict(list)
    for text, etype in raw_entities:
        by_type[etype].append(text)

    all_groups: list[EntityGroup] = []

    for etype, texts in by_type.items():
        unique_texts = sorted(set(texts), key=len, reverse=True)
        groups: list[EntityGroup] = []
        assigned: set[str] = set()

        for text in unique_texts:
            if text in assigned:
                continue

            matching_indices = []
            for i, group in enumerate(groups):
                if not _are_likely_aliases(text, group.canonical):
                    continue
                if form_to_passages is not None:
                    short_psg = form_to_passages.get(text.lower(), set())
                    long_psg = form_to_passages.get(group.canonical.lower(), set())
                    if not (short_psg & long_psg):
                        continue
                matching_indices.append(i)

            if len(matching_indices) == 1:
                groups[matching_indices[0]].aliases.append(text)
                assigned.add(text)
            else:
                groups.append(EntityGroup(canonical=text, entity_type=etype))
                assigned.add(text)

        all_groups.extend(groups)

    return all_groups


def build_entity_map(groups: list[EntityGroup]) -> EntityMap:
    type_counters: dict[str, int] = defaultdict(int)
    placeholder_to_original: dict[str, str] = {}
    original_to_placeholder: dict[str, str] = {}

    for group in groups:
        type_counters[group.entity_type] += 1
        placeholder = f"{group.entity_type}_{type_counters[group.entity_type]}"
        group.placeholder = placeholder
        placeholder_to_original[placeholder] = group.canonical

        for form in group.all_forms:
            original_to_placeholder[form] = placeholder

    return EntityMap(
        groups=groups,
        placeholder_to_original=placeholder_to_original,
        original_to_placeholder=original_to_placeholder,
    )


def delexicalize_text(text: str, entity_map: EntityMap) -> str:
    """Replace entity mentions with typed placeholders (longest-first, word-boundary)."""
    sorted_forms = sorted(
        entity_map.original_to_placeholder.items(),
        key=lambda x: len(x[0]),
        reverse=True,
    )
    result = text
    for form, placeholder in sorted_forms:
        pattern = re.compile(r"\b" + re.escape(form) + r"\b")
        result = pattern.sub(placeholder, result)
    return result


def delexicalize(
    question: str, passages: list[str]
) -> tuple[str, list[str], EntityMap]:
    """Full delexicalization: extract from question + all passages, group, replace."""
    all_texts = [question] + passages
    raw_entities, form_to_passages = extract_raw_entities(all_texts)
    groups = group_entities(raw_entities, form_to_passages)
    entity_map = build_entity_map(groups)

    delex_q = delexicalize_text(question, entity_map)
    delex_passages = [delexicalize_text(p, entity_map) for p in passages]

    return delex_q, delex_passages, entity_map
