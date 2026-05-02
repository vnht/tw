"""
Typed bijective world substitutions using synthetic entities.

Per the paper (§3.1, App. A.2):
- Only 4 coarse types are substituted: PERSON, ORG, LOCATION, DATE.
- PERSON/ORG/LOCATION use procedurally generated synthetic values
  with no attested referent in standard English.
- DATE values are shifted by a fixed offset ±[1,10] years.
- Each substitution π is a typed bijection (injective + surjective).
"""

import random
import re
from dataclasses import dataclass

from .entity_extraction import EntityMap

# ---------------------------------------------------------------------------
# Synthetic entity inventories  (App. A.2)
# ---------------------------------------------------------------------------

SYNTHETIC_INVENTORIES: dict[str, list[str]] = {
    "PERSON": [
        "Elian Voss", "Orin Vael", "Casen Drel", "Lysara Benning",
        "Theron Wrightley", "Miren Castellane", "Cadmus Fellworth",
        "Seraphina Goldbranch", "Aldric Velthorn", "Brielle Stormgate",
        "Avaline Clearwater", "Percival Nighthaven", "Isadora Moonridge",
        "Corinna Sundale", "Leander Emberwild", "Verity Brightholm",
        "Rowan Greymantle", "Selene Ashcroft", "Caspian Redmoor",
        "Liora Windfell", "Tobias Dawnforge", "Isolde Ravenhill",
        "Finnian Coldspring", "Aurelia Blackthorn", "Edmund Holloway",
        "Vivienne Starling", "Gideon Foxhallow", "Oleander Duskwood",
        "Balthazar Frostwick", "Cassiel Thornbrook",
    ],
    "ORG": [
        "Verathen Group", "Novalink Industries", "Zephyra Corporation",
        "Luminos Institute", "Arctura Foundation", "Helixon Labs",
        "Prismata Group", "Vericore Technologies", "Solstice Ventures",
        "Crystalline Alliance", "Meridian Collective", "Axiom Research",
        "Pinnacle Network", "Starweave Dynamics", "Ironbark Holdings",
        "Aethon Partners", "Caliber Systems", "Obelisk Enterprises",
        "Casen Group", "Orven Group",
    ],
    "LOCATION": [
        "Nova", "Valdecor", "Mirevan", "Aldenmere", "Thornwick",
        "Brickvale", "Sablecrest", "Frosthollow", "Dawnmere", "Irondale",
        "Silvermarsh", "Oakenspire", "Stonehaven", "Glimmervale",
        "Nightpeak", "Ravenscroft", "Willowmist", "Stormreach",
        "Brightwater", "Goldcrest", "Moonshadow", "Verdantvale",
    ],
}

# Procedural overflow pools for large entity sets
_OVERFLOW_FIRST = [
    "Kael", "Elira", "Dorin", "Syla", "Brecht", "Mavi", "Toren", "Ashi",
    "Nev", "Zuri", "Priya", "Rune", "Dane", "Orin", "Vex", "Quynn",
    "Eska", "Wren", "Jael", "Cleo",
]
_OVERFLOW_LAST = [
    "Morvaine", "Ashwick", "Crestmark", "Dunbar", "Fellwick", "Greythorn",
    "Hollowmere", "Ironside", "Kelmoor", "Larkwell", "Mossridge",
    "Northvale", "Oakmere", "Pennwick", "Ravenshade", "Stonehelm",
    "Thatch", "Underhill", "Westmark", "Yarrow",
]
_OVERFLOW_PLACE = [
    "Valenhurst", "Crestmoor", "Dunhollow", "Ashmore", "Briarwick",
    "Copperfield", "Deepmark", "Elmhaven", "Foxglove", "Greyport",
    "Hawthorn", "Ivywood", "Juniper", "Kettlebrook", "Lochvale",
    "Millhaven", "Northmere", "Oakwatch", "Pinecrest", "Quarryhill",
]
_OVERFLOW_ORG = [
    "Altus Corp", "Brevio Inc", "Centris Group", "Delphi Labs",
    "Envion Holdings", "Fortis Networks", "Galen Research",
    "Helix Solutions", "Icarus Ventures", "Juno Systems",
    "Kestra Foundation", "Lumen Analytics", "Mantis Technologies",
    "Nexis Partners", "Opus Dynamics", "Polaris Institute",
    "Quorum Media", "Rivox Engineering", "Stelara Biotech",
    "Triton Collective",
]


def _generate_overflow_name(entity_type: str, idx: int) -> str:
    if entity_type == "PERSON":
        f = _OVERFLOW_FIRST[idx % len(_OVERFLOW_FIRST)]
        l = _OVERFLOW_LAST[idx % len(_OVERFLOW_LAST)]
        cycle = idx // max(len(_OVERFLOW_FIRST), len(_OVERFLOW_LAST))
        suffix = f" {cycle + 2}" if cycle > 0 else ""
        return f"{f} {l}{suffix}"
    if entity_type == "LOCATION":
        base = _OVERFLOW_PLACE[idx % len(_OVERFLOW_PLACE)]
        cycle = idx // len(_OVERFLOW_PLACE)
        return f"{base} {cycle + 2}" if cycle > 0 else base
    if entity_type == "ORG":
        base = _OVERFLOW_ORG[idx % len(_OVERFLOW_ORG)]
        cycle = idx // len(_OVERFLOW_ORG)
        return f"{base} {cycle + 2}" if cycle > 0 else base
    return f"Synthetic_{entity_type}_{idx + 1}"


# ---------------------------------------------------------------------------
# Date shifting (App. A.2)
# ---------------------------------------------------------------------------

_DATE_YEAR_RE = re.compile(r"\b(\d{4})\b")


def _shift_date(date_str: str, offset: int) -> str:
    """Shift 4-digit years in *date_str* by *offset*."""

    def _shift(m: re.Match) -> str:
        return str(int(m.group(1)) + offset)

    return _DATE_YEAR_RE.sub(_shift, date_str)


# ---------------------------------------------------------------------------
# Substitution data structure
# ---------------------------------------------------------------------------


@dataclass
class WorldSubstitution:
    """A typed bijective world substitution π."""
    forward: dict[str, str]
    inverse: dict[str, str]
    original_map: dict[str, str]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_substitution(
    entity_map: EntityMap,
    used_across_subs: set[str] | None = None,
) -> WorldSubstitution:
    """Sample one typed bijective substitution using synthetic entities."""
    if used_across_subs is None:
        used_across_subs = set()

    forward: dict[str, str] = {}
    inverse: dict[str, str] = {}
    original_map = dict(entity_map.placeholder_to_original)

    used_in_this_sub: set[str] = set()
    overflow_counters: dict[str, int] = {}
    date_offset = random.choice(list(range(-10, 0)) + list(range(1, 11)))

    for group in entity_map.groups:
        placeholder = group.placeholder
        etype = group.entity_type
        original_text = group.canonical

        if etype == "DATE":
            chosen = _shift_date(original_text, date_offset)
        else:
            candidates = SYNTHETIC_INVENTORIES.get(etype, [])
            available = [
                c for c in candidates
                if c.lower() not in used_in_this_sub
                and c.lower() != original_text.lower()
            ]

            if available:
                preferred = [c for c in available if c not in used_across_subs]
                chosen = random.choice(preferred) if preferred else random.choice(available)
            else:
                counter = overflow_counters.get(etype, 0)
                while True:
                    candidate = _generate_overflow_name(etype, counter)
                    counter += 1
                    if (
                        candidate.lower() not in used_in_this_sub
                        and candidate.lower() != original_text.lower()
                    ):
                        chosen = candidate
                        break
                overflow_counters[etype] = counter

        used_in_this_sub.add(chosen.lower())
        used_across_subs.add(chosen)
        forward[placeholder] = chosen
        inverse[chosen.lower()] = original_text

    return WorldSubstitution(
        forward=forward,
        inverse=inverse,
        original_map=original_map,
    )


def generate_substitutions(
    entity_map: EntityMap,
    k: int = 3,
) -> list[WorldSubstitution]:
    """Sample *k* typed bijective world substitutions."""
    used: set[str] = set()
    subs = []
    for _ in range(k):
        sub = generate_substitution(entity_map, used)
        subs.append(sub)
    return subs


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


def relexicalize_text(delex_text: str, substitution: WorldSubstitution) -> str:
    """Replace typed placeholders with substituted entities."""
    result = delex_text
    sorted_placeholders = sorted(
        substitution.forward.items(),
        key=lambda x: len(x[0]),
        reverse=True,
    )
    for placeholder, new_text in sorted_placeholders:
        pattern = re.compile(r"\b" + re.escape(placeholder) + r"\b")
        result = pattern.sub(new_text, result)
    return result


def inverse_map_answer(answer: str, substitution: WorldSubstitution) -> str:
    """Map an answer from the substituted world back through π⁻¹."""
    normalized = answer.strip().lower()
    if normalized in ("unanswerable", "abstain", ""):
        return answer

    result = answer
    sorted_inverse = sorted(
        substitution.inverse.items(),
        key=lambda x: len(x[0]),
        reverse=True,
    )
    for new_text_lower, original_text in sorted_inverse:
        pattern = re.compile(r"\b" + re.escape(new_text_lower) + r"\b", re.IGNORECASE)
        result = pattern.sub(original_text, result)
    return result
