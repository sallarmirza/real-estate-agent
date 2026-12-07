"""Retrieval helpers on top of the Chroma vector store.

This is the piece that guarantees RAG runs *before* the model answers:
conversation_layer/tools.py's search_knowledge_base tool calls
retrieve_documents() and returns the result as tool output, which the
agent must read before it is allowed to produce a final answer
(enforced by the system prompt in conversation_layer/system_prompt.py).
"""

import logging
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional

from langchain_core.documents import Document

from knowledge_base.company_data import (
    CATEGORIZED_INFO,
    PROPERTY_TYPE_AREAS,
    PROJECTS_BY_STAGE,
    RESIDENTIAL_PROJECTS,
    get_company_documents,
    get_project_stage_documents,
    get_property_type_areas,
    get_residential_documents,
)
from knowledge_base.vector_store import load_vector_store

logger = logging.getLogger(__name__)

# Loaded once per process. refresh() swaps this out after a reindex.
_store = load_vector_store()

_QUERY_STOP_WORDS = {
    "a", "an", "and", "are", "about", "all", "alternative", "alternatives",
    "area", "areas", "available", "availability", "can", "cheaper", "city",
    "cheap", "cities", "could",
    "company", "details", "do", "does", "estate", "every", "for", "have",
    "how", "many", "much", "where", "why", "would",
    "i", "in", "information", "is", "it", "list", "location", "locations",
    "me", "of", "on", "options", "or", "other", "please", "project",
    "projects", "property", "properties", "real", "show", "similar", "tanveer",
    "associates", "tell", "the", "there", "to", "types", "want", "we",
    "societies", "society", "stage", "type", "what", "which", "with", "you", "your",
    "aap", "ap", "apko", "bata", "batao", "bataye", "chahiye", "hai",
    "hain", "ka", "kahaan", "kahan", "kar", "karo", "ke", "ki", "kis",
    "ko", "kya", "mein", "me", "mujhe", "se", "toh", "ye", "yeh", "woh",
    "wo", "aik", "aur", "bhi", "kr", "kro", "mujhy", "please", "to",
    "koi", "option", "doosra", "doosri", "dusra", "dusri", "par", "tak",
    "sasti", "sasta", "saste",
    "budget", "within", "under", "upto", "up", "tak", "around", "approx",
    "marla", "kanal", "sqft", "bed", "beds", "bedroom", "bedrooms",
    "crore", "crores", "cr", "lakh", "lakhs", "lac", "lacs", "million",
}

_PROPERTY_TYPE_ALIASES = {
    "plot": {
        "plot": ("plot", "plots", "land", "zameen", "zamin"),
    },
    "residential": {
        "residential": (
            "residential", "residental", "resdentional", "rehaishi",
            "rehayishi", "rahaishi",
        ),
        "house": (
            "house", "houses", "home", "homes", "ghar", "makaan", "makan",
            "kothi", "bungalow", "bungalows",
        ),
        "apartment": ("apartment", "apartments", "flat", "flats"),
        "villa": ("villa", "villas"),
        "mixed_use": ("mixed use", "mixed-use"),
    },
    "commercial": {
        "commercial": ("commercial",),
        "shop": ("shop", "shops", "dukan", "dukaan", "dokan", "retail", "showroom"),
        "office": ("office", "offices", "office space", "warehouse", "plaza"),
        "mixed_use": ("mixed use", "mixed-use"),
    },
}

_ROMAN_URDU_ALIASES = {
    "zameen": "plot",
    "zamin": "plot",
    "ghar": "house",
    "makaan": "house",
    "makan": "house",
    "kothi": "house",
    "dukan": "shop",
    "dukaan": "shop",
    "dokan": "shop",
    "rehaishi": "residential",
    "rehayishi": "residential",
    "rahaishi": "residential",
    "qeemat": "price",
    "keemat": "price",
    "kimat": "price",
    "sahulat": "amenity",
    "sahoolat": "amenity",
    "sahuliyat": "amenity",
    "suvidha": "amenity",
    "kahan": "where",
    "kahaan": "where",
    "mujhy": "mujhe",
    "isb": "islamabad",
    "sasti": "cheaper",
    "sasta": "cheaper",
    "saste": "cheaper",
    "doosra": "other",
    "doosri": "other",
    "dusra": "other",
    "dusri": "other",
    "qist": "installment",
    "qiston": "installment",
    "qistein": "installment",
    "kist": "installment",
    "kiston": "installment",
}

_DETAIL_ALIASES = {
    "facility": "amenity",
    "facilities": "amenity",
    "amenities": "amenity",
    "features": "feature",
    "prices": "price",
    "pricing": "price",
    "cost": "price",
    "costs": "price",
    "rates": "price",
    "installments": "installment",
    "installment": "installment",
}

_NUMBER_WORDS = {
    "ek": 1.0,
    "aik": 1.0,
    "one": 1.0,
    "do": 2.0,
    "two": 2.0,
    "teen": 3.0,
    "three": 3.0,
    "chaar": 4.0,
    "char": 4.0,
    "four": 4.0,
    "paanch": 5.0,
    "panch": 5.0,
    "five": 5.0,
    "dhai": 2.5,
}

_NUMBER_WORD_PATTERN = "|".join(
    sorted(_NUMBER_WORDS, key=len, reverse=True)
)
_MONEY_NUMBER_PATTERN = (
    r"\d[\d,]*(?:\.\d+)?|(?<!\w)(?:" + _NUMBER_WORD_PATTERN + r")(?!\w)"
)
_MONEY_UNIT_PATTERN = (
    r"crores?|cr|karor(?:e)?|lakhs?|lacs?|million|arab|billion|thousand|k"
)

_MONEY_UNITS = {
    "thousand": 1_000,
    "k": 1_000,
    "lakh": 100_000,
    "lac": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "cr": 10_000_000,
    "karor": 10_000_000,
    "arab": 1_000_000_000,
    "billion": 1_000_000_000,
}

_MONEY_AMOUNT_RE = re.compile(
    r"(?P<amount>" + _MONEY_NUMBER_PATTERN + r")\s*"
    r"(?P<unit>" + _MONEY_UNIT_PATTERN + r")\b",
    re.IGNORECASE,
)
_MONEY_RANGE_RE = re.compile(
    r"(?P<lower>" + _MONEY_NUMBER_PATTERN + r")\s*"
    r"(?:-|to|through|and)\s*"
    r"(?P<upper>" + _MONEY_NUMBER_PATTERN + r")\s*"
    r"(?P<unit>" + _MONEY_UNIT_PATTERN + r")\b",
    re.IGNORECASE,
)
_CURRENCY_AMOUNT_RE = re.compile(
    r"(?<![a-z])(?:pkr|rs\.?|rupees?)(?![a-z])\s*"
    r"(?P<amount>\d[\d,]*(?:\.\d+)?)"
    r"|(?P<amount_after>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?<![a-z])(?:pkr|rs\.?|rupees?)(?![a-z])",
    re.IGNORECASE,
)
_SIZE_RE = re.compile(
    r"(?P<amount>\d+(?:\.\d+)?|(?<!\w)(?:"
    + _NUMBER_WORD_PATTERN
    + r")(?!\w))\s*[- ]?\s*(?P<unit>"
    r"square\s*(?:feet|foot|yards?)|sq\.?\s*(?:ft|feet|yd|yards?)|"
    r"sqft|sqyd|kanals?|marlas?|bedrooms?|beds?|kamray|kamra)"
    r"\b",
    re.IGNORECASE,
)
_EMAIL_LOG_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)
_PHONE_LOG_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)")


@dataclass(frozen=True)
class _QueryAnalysis:
    normalized_query: str
    terms: tuple[str, ...]
    cities: tuple[str, ...]
    areas: tuple[str, ...]
    projects: tuple[str, ...]
    property_types: tuple[str, ...]
    property_type_alias_groups: tuple[tuple[str, ...], ...]
    stages: tuple[str, ...]
    sizes: tuple[tuple[float, str], ...]
    budget_range: tuple[float, float] | None


def _normalize_location_codes(text: str) -> str:
    text = re.sub(r"\be\s*[- ]?\s*11\s*/\s*(\d+)\b", r"e-11 \1", text)
    return re.sub(r"\be\s*[- ]?\s*11\b", "e-11", text)


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = _normalize_location_codes(normalized)
    normalized = re.sub(
        r"(?<=[a-z])-(?=[a-z0-9])|(?<=\d)-(?=[a-z])",
        " ",
        normalized,
    )
    for alias, replacement in {**_ROMAN_URDU_ALIASES, **_DETAIL_ALIASES}.items():
        normalized = re.sub(
            r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
            replacement,
            normalized,
        )
    return normalized


def _query_for_log(query: str) -> str:
    """Redact contact details while retaining the user's query for diagnostics."""
    redacted = _EMAIL_LOG_RE.sub("[redacted email]", query)

    def redact_phone(match: re.Match[str]) -> str:
        candidate = match.group()
        return (
            "[redacted phone]"
            if len(re.sub(r"\D", "", candidate)) >= 10
            else candidate
        )

    return _PHONE_LOG_RE.sub(redact_phone, redacted)


def _normalize_source_text(document: Document) -> str:
    searchable_text = document.page_content + " " + " ".join(
        str(value) for value in document.metadata.values()
    )
    return " ".join(
        re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", _normalize_text(searchable_text))
    )


def _name_matches(name: str, text: str) -> bool:
    name_terms = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", _normalize_text(name))
    if not name_terms:
        return False
    pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, name_terms)) + r"(?!\w)"
    return re.search(pattern, _normalize_text(text)) is not None


def _known_location_names() -> tuple[set[str], set[str]]:
    areas = {
        area
        for area_names in PROPERTY_TYPE_AREAS.values()
        for area in area_names
    }
    cities = set()
    for category, entries in CATEGORIZED_INFO.items():
        if category.casefold().startswith("communities - "):
            areas.add(category.split(" - ", 1)[1].strip())
        if category.casefold() != "project locations & areas":
            continue
        for entry in entries:
            header = entry.split(":", 1)[0].strip()
            parts = [part.strip() for part in header.split(",")]
            if parts:
                areas.add(parts[0])
            if len(parts) > 1:
                cities.add(parts[-1])
    return areas, cities


def _known_project_names() -> set[str]:
    names = set(RESIDENTIAL_PROJECTS)
    for projects in PROJECTS_BY_STAGE.values():
        names.update(projects)
    return names


def _find_mentions(text: str, names: set[str]) -> tuple[str, ...]:
    matches = []
    for name in sorted(names, key=len, reverse=True):
        if _name_matches(name, text):
            if not any(_name_matches(name, _normalize_text(existing)) for existing in matches):
                matches.append(name)
    return tuple(matches)


def _contains_alias(text: str, aliases: tuple[str, ...]) -> bool:
    return any(_name_matches(alias, text) for alias in aliases)


def _is_broad_type_query(property_type: str, normalized_query: str) -> bool:
    aliases = _PROPERTY_TYPE_ALIASES.get(property_type, {}).get(property_type, ())
    return bool(aliases) and _contains_alias(normalized_query, aliases)


def _extract_property_type_filters(
    normalized_query: str,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    property_types = []
    alias_groups = []
    for canonical, groups in _PROPERTY_TYPE_ALIASES.items():
        if canonical not in PROPERTY_TYPE_AREAS:
            continue
        matched_groups = [
            aliases
            for aliases in groups.values()
            if _contains_alias(normalized_query, aliases)
        ]
        if matched_groups:
            property_types.append(canonical)
            if groups.get(canonical) in matched_groups:
                alias_groups.append(groups[canonical])
            else:
                alias_groups.extend(matched_groups)
    return tuple(property_types), tuple(alias_groups)


def _extract_sizes(text: str) -> tuple[tuple[float, str], ...]:
    unit_aliases = {
        "bed": "bedroom",
        "beds": "bedroom",
        "bedrooms": "bedroom",
        "kamra": "bedroom",
        "kamray": "bedroom",
        "kanal": "kanal",
        "kanals": "kanal",
        "marla": "marla",
        "marlas": "marla",
        "square feet": "sqft",
        "square foot": "sqft",
        "sq ft": "sqft",
        "sq. ft": "sqft",
        "sqft": "sqft",
        "square yard": "sqyd",
        "square yards": "sqyd",
        "sq yd": "sqyd",
        "sq. yd": "sqyd",
        "sqyd": "sqyd",
    }
    sizes = []
    for match in _SIZE_RE.finditer(_normalize_text(text)):
        unit = re.sub(r"\s+", " ", match.group("unit").replace(".", "")).strip()
        sizes.append((_number_value(match.group("amount")), unit_aliases.get(unit, unit)))
    return tuple(sizes)


def _number_value(raw: str) -> float:
    normalized = raw.casefold().replace(",", "").strip()
    return float(_NUMBER_WORDS.get(normalized, normalized))


def _extract_budget_range(text: str) -> tuple[float, float] | None:
    normalized = _normalize_text(text)
    matches = []
    range_matches = list(_MONEY_RANGE_RE.finditer(normalized))
    for match in range_matches:
        unit = match.group("unit").casefold()
        if unit.startswith("crore") or unit.startswith("karor"):
            unit = "crore" if unit.startswith("crore") else "karor"
        elif unit.startswith("lakh") or unit.startswith("lac"):
            unit = "lakh" if unit.startswith("lakh") else "lac"
        matches.extend(
            (
                _number_value(match.group("lower")) * _MONEY_UNITS[unit],
                _number_value(match.group("upper")) * _MONEY_UNITS[unit],
            )
        )
    for match in _MONEY_AMOUNT_RE.finditer(normalized):
        if any(
            match.start() < range_match.end()
            and match.end() > range_match.start()
            for range_match in range_matches
        ):
            continue
        amount = _number_value(match.group("amount"))
        unit = match.group("unit").casefold()
        if unit.startswith("crore") or unit.startswith("karor"):
            unit = "crore" if unit.startswith("crore") else "karor"
        elif unit.startswith("lakh") or unit.startswith("lac"):
            unit = "lakh" if unit.startswith("lakh") else "lac"
        matches.append(amount * _MONEY_UNITS[unit])
    if not matches:
        for match in _CURRENCY_AMOUNT_RE.finditer(normalized):
            amount = match.group("amount") or match.group("amount_after")
            matches.append(float(amount.replace(",", "")))
    if not matches:
        return None
    if len(matches) > 1:
        return min(matches), max(matches)
    value = matches[0]
    if re.search(
        r"\b(?:under|below|within|upto|up to|tak|max(?:imum)?|"
        r"less than|ke andar|se kam)\b",
        normalized,
    ):
        return 0.0, value
    if re.search(
        r"\b(?:above|over|at least|minimum|more than|se zyada)\b",
        normalized,
    ):
        return value, math.inf
    return value, value


def _extract_stages(normalized_query: str) -> tuple[str, ...]:
    stages = []
    if any(term in normalized_query for term in (
        "ongoing", "on going", "on-going", "underway", "under way",
        "under construction", "jaari", "jari", "chal raha",
    )):
        stages.append("ongoing")
    if any(term in normalized_query for term in (
        "finishing", "in finishing", "in-finishing", "takmeel",
    )):
        stages.append("finishing")
    if any(term in normalized_query for term in (
        "delivered", "completed", "complete", "mukammal",
    )):
        stages.append("delivered")
    if "current projects" in normalized_query:
        stages.extend(("ongoing", "finishing"))
    return tuple(dict.fromkeys(stages))


def _analyze_query(query: str) -> _QueryAnalysis:
    normalized_query = _normalize_text(query)
    known_areas, known_cities = _known_location_names()
    known_projects = _known_project_names()
    terms = tuple(
        term
        for term in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized_query)
        if term not in _QUERY_STOP_WORDS and len(term) > 1
    )
    property_types, type_alias_groups = _extract_property_type_filters(normalized_query)
    cities = _find_mentions(normalized_query, known_cities)
    areas = _find_mentions(normalized_query, known_areas)
    projects = _find_mentions(normalized_query, known_projects)
    return _QueryAnalysis(
        normalized_query=normalized_query,
        terms=terms,
        cities=cities,
        areas=areas,
        projects=projects,
        property_types=property_types,
        property_type_alias_groups=type_alias_groups,
        stages=_extract_stages(normalized_query),
        sizes=_extract_sizes(query),
        budget_range=_extract_budget_range(query),
    )


def _term_variants(term: str) -> set[str]:
    """Match simple singular/plural forms in source records."""
    variants = {term}
    if term.endswith("ies") and len(term) > 4:
        variants.add(term[:-3] + "y")
    elif term.endswith("s") and not term.endswith(("ss", "us")) and len(term) > 3:
        variants.add(term[:-1])
    elif term.endswith(("s", "x", "z", "ch", "sh")):
        variants.add(term + "es")
    else:
        variants.add(term + "s")
    return variants


def _normalized_source_text(document: Document) -> str:
    return _normalize_source_text(document)


def _contains_term(term: str, source_text: str) -> bool:
    return any(
        re.search(
            r"(?<!\w)" + re.escape(variant) + r"(?!\w)",
            source_text,
        )
        for variant in _term_variants(term)
    )


def refresh() -> None:
    """Reload the in-memory store reference after knowledge_base data changes."""
    global _store
    _store = load_vector_store()


def _record_key(document: Document) -> tuple:
    """Use source metadata to collapse vector chunks back to source records."""
    metadata = document.metadata
    source_fields = ("source", "category", "index")
    if all(field in metadata for field in source_fields):
        index = metadata["index"]
        if isinstance(index, str) and index.isdigit():
            index = int(index)
        return (
            str(metadata["source"]),
            str(metadata["category"]),
            index,
        )
    return (metadata.get("source"), metadata.get("category"), document.page_content)


def _source_records_for_chunk(
    chunk: Document,
    source_by_key: dict[tuple, Document],
    source_documents: List[Document],
) -> list[Document]:
    source_document = source_by_key.get(_record_key(chunk))
    if source_document is not None:
        return [source_document]

    chunk_text = chunk.page_content.strip().casefold()
    metadata = chunk.metadata
    candidates = [
        document
        for document in source_documents
        if (not metadata.get("source") or document.metadata.get("source") == metadata["source"])
        and (not metadata.get("category") or document.metadata.get("category") == metadata["category"])
        and chunk_text
        and chunk_text in document.page_content.casefold()
    ]
    if candidates:
        logger.debug(
            "Rehydrated semantic chunk by content: source=%s category=%s candidates=%d",
            metadata.get("source"),
            metadata.get("category"),
            len(candidates),
        )
        return candidates

    if metadata.get("source") == "company_knowledge_base":
        logger.warning(
            "Could not map semantic chunk to a full company source record: %s",
            metadata,
        )
        return []
    return [chunk]


def _known_area_city_map() -> dict[str, set[str]]:
    area_cities: dict[str, set[str]] = {}
    for entry in CATEGORIZED_INFO.get("Project Locations & Areas", []):
        header = entry.split(":", 1)[0].strip()
        parts = [part.strip() for part in header.split(",")]
        if len(parts) > 1:
            area_cities.setdefault(parts[0], set()).add(parts[-1])
    return area_cities


def _known_area_project_map() -> dict[str, set[str]]:
    area_projects: dict[str, set[str]] = {}
    project_names = _known_project_names()
    for entry in CATEGORIZED_INFO.get("Project Locations & Areas", []):
        header, separator, project_text = entry.partition(":")
        parts = [part.strip() for part in header.split(",")]
        if not separator or not parts:
            continue
        area = parts[0]
        matched_projects = {
            project
            for project in project_names
            if _name_matches(project, project_text)
        }
        if matched_projects:
            area_projects.setdefault(area, set()).update(matched_projects)
    return area_projects


def recommendation_exclusions(
    rejected_recommendations: str | None,
    current_query: str,
    current_area: str | None = None,
    customer_concerns: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve rejected source-backed project/area names for alternative searches."""
    rejection_text = " ".join(
        value.strip()
        for value in (rejected_recommendations, customer_concerns)
        if value and value.strip()
    )
    current_analysis = _analyze_query(current_query)
    rejected_projects = set(
        _find_mentions(rejection_text, _known_project_names())
    ) - set(current_analysis.projects)

    location_objection = bool(
        re.search(
            r"\b(?:wrong location|wrong area|different area|another area|"
            r"better location|far away|don't like (?:this )?(?:area|location)|"
            r"do not like (?:this )?(?:area|location)|area pasand nahi|"
            r"location pasand nahi|koi aur area)\b",
            _normalize_text(rejection_text + " " + current_query),
        )
    )
    rejected_areas: set[str] = set()
    if location_objection:
        known_areas, _ = _known_location_names()
        rejected_areas.update(_find_mentions(rejection_text, known_areas))
        if not rejected_areas and current_area:
            rejected_areas.update(_find_mentions(current_area, known_areas))

    return tuple(sorted(rejected_projects)), tuple(sorted(rejected_areas))


def _document_project_names(document: Document) -> tuple[str, ...]:
    category = str(document.metadata.get("category", "")).casefold()
    stage_by_category = {
        "on-going projects": "ongoing",
        "in-finishing phase projects": "finishing",
        "delivered projects": "delivered",
    }
    stage = stage_by_category.get(category)
    candidate_names = (
        PROJECTS_BY_STAGE[stage]
        if stage
        else tuple(RESIDENTIAL_PROJECTS)
    )
    source_text = _normalized_source_text(document)
    return tuple(
        name for name in candidate_names if _name_matches(name, source_text)
    )


def _document_matches_area(
    document: Document,
    areas: tuple[str, ...],
    area_projects: dict[str, set[str]],
) -> bool:
    source_text = _normalized_source_text(document)
    related_projects = {
        project
        for area, projects in area_projects.items()
        if any(_name_matches(requested_area, area) for requested_area in areas)
        for project in projects
    }
    record_projects = set(_document_project_names(document))
    if record_projects:
        return bool(related_projects & record_projects)
    if str(document.metadata.get("category", "")).casefold() in {
        "on-going projects",
        "in-finishing phase projects",
        "delivered projects",
    }:
        return False
    if any(_name_matches(area, source_text) for area in areas):
        return True
    return any(_name_matches(project, source_text) for project in related_projects)


def _is_general_company_record(document: Document) -> bool:
    category = str(document.metadata.get("category", "")).casefold()
    return category.startswith((
        "about tanveer associates",
        "company overview",
        "contact information",
        "key statistics",
        "miusam construction",
        "services - ",
        "website navigation",
        "why choose tanveer associates",
    ))


def _residential_record_matches_area(
    document: Document,
    areas: tuple[str, ...],
    residential_record_keys: set[tuple],
    property_type_areas: dict[str, tuple[str, ...]],
    area_projects: dict[str, set[str]],
) -> bool:
    if _record_key(document) not in residential_record_keys:
        return False
    if not areas:
        return True
    if _is_general_company_record(document):
        return False

    mapped_areas = property_type_areas.get("residential", ())
    if not any(
        _name_matches(requested_area, mapped_area)
        for requested_area in areas
        for mapped_area in mapped_areas
    ):
        return False

    target_projects = {
        project
        for area, projects in area_projects.items()
        if any(_name_matches(requested_area, area) for requested_area in areas)
        for project in projects
    }
    record_projects = set(_document_project_names(document))
    if target_projects and record_projects:
        return bool(target_projects & record_projects)
    if record_projects:
        return False
    return _document_matches_area(document, areas, area_projects)


def _document_matches_city(
    document: Document,
    cities: tuple[str, ...],
    area_cities: dict[str, set[str]],
    area_projects: dict[str, set[str]],
) -> bool:
    source_text = _normalized_source_text(document)
    if any(_name_matches(city, source_text) for city in cities):
        return True

    associated_areas = tuple(
        area
        for area, known_cities in area_cities.items()
        if any(
            _normalize_text(city) == _normalize_text(known_city)
            for city in cities
            for known_city in known_cities
        )
    )
    return bool(associated_areas) and _document_matches_area(
        document, associated_areas, area_projects
    )


def _document_matches_type(
    document: Document,
    analysis: _QueryAnalysis,
    residential_record_keys: set[tuple],
    property_type_areas: dict[str, tuple[str, ...]],
    area_projects: dict[str, set[str]],
) -> bool:
    source_text = _normalized_source_text(document)
    specific_alias_groups = [
        aliases
        for property_type in analysis.property_types
        for group_name, aliases in _PROPERTY_TYPE_ALIASES[property_type].items()
        if group_name != property_type
        and _contains_alias(analysis.normalized_query, aliases)
    ]
    if "residential" in analysis.property_types:
        residential_alias_groups = [
            aliases
            for group_name, aliases in _PROPERTY_TYPE_ALIASES["residential"].items()
            if group_name != "residential"
            and _contains_alias(analysis.normalized_query, aliases)
        ]
        if not _residential_record_matches_area(
            document,
            analysis.areas,
            residential_record_keys,
            property_type_areas,
            area_projects,
        ):
            return False
        if residential_alias_groups and not any(
            _contains_alias(source_text, aliases)
            for aliases in residential_alias_groups
        ):
            return False

    if analysis.areas:
        for property_type in analysis.property_types:
            mapped_areas = property_type_areas.get(property_type, ())
            if not mapped_areas or not any(
                _name_matches(requested_area, mapped_area)
                for requested_area in analysis.areas
                for mapped_area in mapped_areas
            ):
                return False

    if "commercial" in analysis.property_types:
        commercial_aliases = [
            aliases
            for group_name, aliases in _PROPERTY_TYPE_ALIASES["commercial"].items()
            if group_name != "commercial"
            and _contains_alias(analysis.normalized_query, aliases)
        ]
        commercial_terms = (
            _PROPERTY_TYPE_ALIASES["commercial"]["commercial"]
            if not commercial_aliases
            else tuple(alias for group in commercial_aliases for alias in group)
        )
        return (
            bool(_document_project_names(document))
            and not _is_general_company_record(document)
            and _contains_alias(source_text, commercial_terms)
        )

    if specific_alias_groups:
        return any(
            _contains_alias(source_text, aliases)
            for aliases in specific_alias_groups
        )

    broad_types = {
        property_type
        for property_type in analysis.property_types
        if _is_broad_type_query(property_type, analysis.normalized_query)
    }
    if analysis.areas and broad_types:
        for property_type in broad_types:
            mapped_areas = property_type_areas.get(property_type, ())
            if mapped_areas and not any(
                _name_matches(requested_area, mapped_area)
                for requested_area in analysis.areas
                for mapped_area in mapped_areas
            ):
                return False
    if "residential" in broad_types:
        return _record_key(document) in residential_record_keys
    return any(
        _contains_alias(source_text, alias_group)
        for alias_group in analysis.property_type_alias_groups
    )


def _document_matches_size(
    document: Document,
    requested_sizes: tuple[tuple[float, str], ...],
) -> bool:
    if not requested_sizes:
        return True
    source_sizes = _extract_sizes(document.page_content)
    return any(
        requested_amount == source_amount and requested_unit == source_unit
        for requested_amount, requested_unit in requested_sizes
        for source_amount, source_unit in source_sizes
    )


def _document_matches_budget(
    document: Document,
    budget_range: tuple[float, float] | None,
    has_other_constraints: bool,
) -> bool:
    # Kept for compatibility; unknown prices never count as budget matches.
    del has_other_constraints
    if budget_range is None:
        return True
    source_budget = _extract_budget_range(document.page_content)
    if source_budget is None:
        return False
    requested_min, requested_max = budget_range
    source_min, source_max = source_budget
    return source_min <= requested_max and source_max >= requested_min


def _budget_status(
    document: Document,
    budget_range: tuple[float, float] | None,
) -> str | None:
    if budget_range is None:
        return None
    source_budget = _extract_budget_range(document.page_content)
    if source_budget is None:
        return "not_available"
    return (
        "match"
        if _document_matches_budget(
            document,
            budget_range,
            has_other_constraints=True,
        )
        else "outside"
    )


def _mark_price_unavailable(document: Document) -> Document:
    return Document(
        page_content=document.page_content,
        metadata={
            **document.metadata,
            "retrieval_price_status": "not_available",
            "budget_match": False,
        },
    )


def _passes_structured_filters(
    document: Document,
    analysis: _QueryAnalysis,
    stage_record_keys: set[tuple],
    area_cities: dict[str, set[str]],
    area_projects: dict[str, set[str]],
    residential_record_keys: set[tuple],
    property_type_areas: dict[str, tuple[str, ...]],
    excluded_projects: tuple[str, ...] = (),
    excluded_areas: tuple[str, ...] = (),
) -> bool:
    key = _record_key(document)
    source_text = _normalized_source_text(document)
    return not (
        any(_name_matches(project, source_text) for project in excluded_projects)
        or any(
            _document_matches_area(document, (area,), area_projects)
            for area in excluded_areas
        )
        or (analysis.stages and key not in stage_record_keys)
        or (
            analysis.cities
            and not _document_matches_city(
                document, analysis.cities, area_cities, area_projects
            )
        )
        or (
            analysis.areas
            and not _document_matches_area(
                document, analysis.areas, area_projects
            )
        )
        or (
            analysis.projects
            and not any(
                _name_matches(project, source_text)
                for project in analysis.projects
            )
        )
        or (
            analysis.property_types
            and not _document_matches_type(
                document,
                analysis,
                residential_record_keys,
                property_type_areas,
                area_projects,
            )
        )
        or not _document_matches_size(document, analysis.sizes)
    )


def _semantic_search(
    query: str,
    top_k: int,
) -> list[tuple[Document, Optional[float]]]:
    semantic_limit = max(1, top_k)
    collection = getattr(_store, "_collection", None)
    count_method = getattr(collection, "count", None)
    if callable(count_method):
        try:
            semantic_limit = max(semantic_limit, int(count_method()))
        except Exception:
            logger.exception("Could not read the vector collection size")
    try:
        search_with_scores = getattr(
            _store, "similarity_search_with_relevance_scores", None
        )
        if search_with_scores:
            return search_with_scores(query, k=semantic_limit)
        retriever = _store.as_retriever(search_kwargs={"k": semantic_limit})
        return [(document, None) for document in retriever.invoke(query)]
    except Exception:
        logger.exception(
            "Semantic RAG retrieval failed for query %r",
            _query_for_log(query),
        )
        return []


def retrieve_documents(
    query: str,
    top_k: int = 5,
    exclude_projects: tuple[str, ...] = (),
    exclude_areas: tuple[str, ...] = (),
) -> List[Document]:
    """Merge complete structured source matching with semantic vector matches."""
    analysis = _analyze_query(query)
    source_documents = get_company_documents()
    normalized_sources = [
        _normalized_source_text(document)
        for document in source_documents
    ]
    source_by_key = {
        _record_key(document): document for document in source_documents
    }
    area_cities = _known_area_city_map()
    area_projects = _known_area_project_map()
    property_type_areas = {
        property_type: get_property_type_areas(property_type)
        for property_type in analysis.property_types
    }
    residential_record_keys = (
        {
            _record_key(document)
            for document in get_residential_documents()
        }
        if "residential" in analysis.property_types
        else set()
    )
    stage_record_keys = {
        _record_key(document)
        for stage in analysis.stages
        for document in get_project_stage_documents(stage)
    }

    has_other_constraints = bool(
        analysis.cities
        or analysis.areas
        or analysis.projects
        or analysis.property_types
        or analysis.stages
        or analysis.sizes
    )
    has_structured_constraints = bool(
        has_other_constraints or analysis.budget_range
    )
    exact_matches: dict[tuple, Document] = {}
    exact_term_scores = {}
    unpriced_exact_matches: dict[tuple, Document] = {}
    exact_rejected = 0
    for document, source_text in zip(source_documents, normalized_sources):
        key = _record_key(document)
        if not _passes_structured_filters(
            document,
            analysis,
            stage_record_keys,
            area_cities,
            area_projects,
            residential_record_keys,
            property_type_areas,
            exclude_projects,
            exclude_areas,
        ):
            exact_rejected += 1
            continue
        price_status = _budget_status(document, analysis.budget_range)
        if price_status == "outside" or (
            price_status == "not_available" and not has_other_constraints
        ):
            exact_rejected += 1
            continue

        matched_terms = sum(
            _contains_term(term, source_text) for term in analysis.terms
        )
        lexical_coverage = matched_terms / max(1, len(analysis.terms))
        if not has_structured_constraints and (
            not matched_terms or lexical_coverage < 0.5
        ):
            exact_rejected += 1
            continue
        if price_status == "not_available":
            unpriced_exact_matches[key] = _mark_price_unavailable(document)
            continue
        exact_matches[key] = document
        exact_term_scores[key] = lexical_coverage

    semantic_results = _semantic_search(analysis.normalized_query, top_k)
    semantic_scores: dict[tuple, float] = {}
    semantic_matches: dict[tuple, Document] = {}
    unpriced_semantic_matches: dict[tuple, Document] = {}
    semantic_rejected = 0
    accepted_semantic_keys = []
    for chunk, score in semantic_results:
        for document in _source_records_for_chunk(
            chunk, source_by_key, source_documents
        ):
            key = _record_key(document)
            source_text = _normalized_source_text(document)
            if not _passes_structured_filters(
                document,
                analysis,
                stage_record_keys,
                area_cities,
                area_projects,
                residential_record_keys,
                property_type_areas,
                exclude_projects,
                exclude_areas,
            ):
                semantic_rejected += 1
                continue

            price_status = _budget_status(document, analysis.budget_range)
            if price_status == "outside" or (
                price_status == "not_available" and not has_other_constraints
            ):
                semantic_rejected += 1
                continue
            if not has_structured_constraints and analysis.terms and score is not None:
                semantic_overlap = sum(
                    _contains_term(term, source_text)
                    for term in analysis.terms
                )
                semantic_coverage = semantic_overlap / len(analysis.terms)
                if score < 0.35 and semantic_coverage < 0.5:
                    semantic_rejected += 1
                    continue

            accepted_semantic_keys.append(key)
            if price_status == "not_available":
                unpriced_semantic_matches[key] = _mark_price_unavailable(document)
                continue
            semantic_matches[key] = document
            semantic_scores[key] = max(
                score or 0.0,
                semantic_scores.get(key, float("-inf")),
            )

    scored_documents = {}
    for key, document in exact_matches.items():
        scored_documents[key] = (
            document,
            1,
            exact_term_scores.get(key, 0.0),
            semantic_scores.get(key, float("-inf")),
        )
    for key, document in semantic_matches.items():
        existing = scored_documents.get(key)
        if existing:
            scored_documents[key] = (
                existing[0],
                existing[1],
                existing[2],
                max(existing[3], semantic_scores[key]),
            )
        else:
            scored_documents[key] = (
                document,
                0,
                0.0,
                semantic_scores.get(key, float("-inf")),
            )

    unpriced_matches = {**unpriced_exact_matches, **unpriced_semantic_matches}
    for key, document in unpriced_matches.items():
        if key not in scored_documents:
            scored_documents[key] = (
                document,
                -1,
                0.0,
                semantic_scores.get(key, float("-inf")),
            )

    documents = [
        item[0]
        for item in sorted(
            scored_documents.values(),
            key=lambda item: (-item[1], -item[3], -item[2]),
        )
    ]
    asks_about_lead_process = any(
        phrase in analysis.normalized_query
        for phrase in ("lead", "crm", "qualification", "contact details")
    )
    if not asks_about_lead_process:
        documents = [
            document
            for document in documents
            if str(document.metadata.get("category", "")).casefold()
            != "lead qualification questions"
        ]

    accepted_keys = (
        list(exact_matches)
        + list(unpriced_exact_matches)
        + accepted_semantic_keys
    )
    merged_duplicates = len(accepted_keys) - len(set(accepted_keys))
    logger.debug(
        "RAG retrieval: query=%r normalized=%r source_records=%d "
        "exact_found=%d semantic_found=%d semantic_unique=%d "
        "records_rejected=%d duplicates_removed=%d price_unavailable=%d "
        "final_unique=%d cities=%s areas=%s projects=%s property_types=%s "
        "stages=%s sizes=%s budget=%s",
        _query_for_log(query),
        _query_for_log(analysis.normalized_query),
        len(source_documents),
        len(exact_matches) + len(unpriced_exact_matches),
        len(semantic_results),
        len(set(accepted_semantic_keys)),
        exact_rejected + semantic_rejected,
        merged_duplicates,
        len(unpriced_matches),
        len(documents),
        analysis.cities,
        analysis.areas,
        analysis.projects,
        analysis.property_types,
        analysis.stages,
        analysis.sizes,
        analysis.budget_range,
    )
    return documents


def format_context(documents: List[Document]) -> str:
    """Flatten retrieved documents while retaining their source metadata."""
    if not documents:
        return "No relevant information found in the knowledge base."
    formatted = []
    for document in documents:
        metadata = "; ".join(
            f"{key}={value}"
            for key, value in sorted(document.metadata.items())
        )
        formatted.append(
            f"[{metadata or 'category=Company information'}]\n{document.page_content}"
        )
    return "\n\n".join(formatted)
