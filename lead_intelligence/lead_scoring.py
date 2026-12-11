"""Stages and explicit detail extraction for Tashfeen inquiries."""

import re
from typing import Optional

STAGE_NEW = "new"
STAGE_READY_FOR_CALL_MISSING_CONTACT = "follow_up_missing_contact"
STAGE_QUALIFIED_MISSING_CALL_TIME = "follow_up_missing_time"
STAGE_QUALIFIED_READY_FOR_CALL = "qualified_ready_for_call"
STAGE_QUALIFIED = "qualified"
STAGE_NOT_INTERESTED = "engaged"
GENERAL_INQUIRY = "General immigration inquiry"
SUPPORT_REQUEST = "Support request"
REQUIRED_CONTACT_FIELDS = {
    "whatsapp": ["name", "phone"],
    "messenger": ["name", "phone"],
    "web": ["name", "phone"],
}

_FOLLOW_UP_MARKERS = (
    "book a consultation", "book consultation", "request a consultation",
    "i want a consultation", "i'd like a consultation",
    "i would like a consultation", "book an appointment",
    "book a call", "contact me", "please contact", "call me",
    "speak with a lawyer", "talk to a lawyer", "free immigration assessment",
    "i want an assessment", "i'd like an assessment",
)
_IMMIGRATION_ROUTES = (
    ("c11", "C11 work permit"),
    ("express entry", "Express Entry"),
    ("provincial nominee", "Provincial Nominee Program"),
    ("pnp", "Provincial Nominee Program"),
    ("study permit", "Study permit"),
    ("student visa", "Study visa"),
    ("study visa", "Study visa"),
    ("work permit", "Work permit"),
    ("super visa", "Super Visa"),
    ("visit visa", "Visitor visa"),
    ("visitor visa", "Visitor visa"),
    ("tourist visa", "Visitor visa"),
    ("work visa", "Work visa"),
    ("b1/b2", "US B1/B2 visitor visa"),
    ("b-1/b-2", "US B1/B2 visitor visa"),
    ("f-1", "US F-1 student visa"),
    ("h-1b", "US H-1B work visa"),
    ("spouse sponsorship", "Spouse sponsorship"),
    ("family sponsorship", "Family sponsorship"),
    ("judicial review", "Judicial review"),
    ("gcms", "GCMS notes and refusal review"),
    ("start-up denmark", "Start-up Denmark"),
    ("schengen", "Schengen visit visa"),
    ("permanent residence", "Permanent residence"),
    ("permanent resident", "Permanent residence"),
    ("citizenship", "Citizenship"),
)
_COUNTRIES = (
    "saudi arabia", "united arab emirates", "uae", "qatar", "bahrain",
    "pakistan", "canada", "india", "oman", "united states", "usa",
    "united kingdom", "uk", "australia", "germany", "france",
)
_DESTINATIONS = (
    ("united states", "United States"),
    ("usa", "United States"),
    ("u.s.", "United States"),
    ("united kingdom", "United Kingdom"),
    ("uk", "United Kingdom"),
    ("canada", "Canada"),
    ("denmark", "Denmark"),
    ("schengen", "Europe / Schengen"),
    ("europe", "Europe / Schengen"),
    ("germany", "Germany"),
    ("austria", "Austria"),
    ("france", "France"),
    ("ireland", "Ireland"),
    ("australia", "Australia"),
    ("netherlands", "Netherlands"),
    ("sweden", "Sweden"),
    ("norway", "Norway"),
    ("switzerland", "Switzerland"),
    ("italy", "Italy"),
    ("spain", "Spain"),
    ("portugal", "Portugal"),
)


def has_product_interest(product_interest: Optional[str]) -> bool:
    """Return whether the value identifies an immigration pathway."""
    non_product_values = {GENERAL_INQUIRY.casefold(), SUPPORT_REQUEST.casefold()}
    return bool(
        product_interest
        and product_interest.strip()
        and product_interest.strip().casefold() not in non_product_values
    )


def classify_lead(
    platform: str,
    name: Optional[str] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
    product_interest: Optional[str] = None,
    company_name: Optional[str] = None,
    country: Optional[str] = None,
    destination_country: Optional[str] = None,
    use_case: Optional[str] = None,
    expected_usage: Optional[str] = None,
    budget_range: Optional[str] = None,
    additional_info: Optional[str] = None,
    preferred_call_time: Optional[str] = None,
    message_count: int = 0,
    callback_requested: bool = False,
    **_legacy_fields: object,
) -> dict:
    """Classify inquiry completeness without requiring unrelated business metrics."""
    missing = []
    if not name:
        missing.append("name")
    if not phone:
        missing.append("phone")
    has_pathway_interest = has_product_interest(product_interest)
    if not has_pathway_interest:
        missing.append("visa or immigration type")
    if not destination_country:
        missing.append("destination country")
    if callback_requested and not preferred_call_time:
        missing.append("preferred_call_time")

    has_contact = bool(name and phone)
    has_complete_interest = bool(has_pathway_interest and destination_country)
    if callback_requested and not has_contact:
        stage = STAGE_READY_FOR_CALL_MISSING_CONTACT
    elif callback_requested and not preferred_call_time:
        stage = STAGE_QUALIFIED_MISSING_CALL_TIME
    elif callback_requested:
        stage = STAGE_QUALIFIED_READY_FOR_CALL
    elif has_contact and has_complete_interest:
        stage = STAGE_QUALIFIED
    else:
        stage = STAGE_NOT_INTERESTED

    score = 0
    score += 20 if name else 0
    score += 25 if phone else 0
    score += 10 if email else 0
    score += 15 if destination_country else 0
    score += 15 if has_pathway_interest else 0
    score += 5 if budget_range else 0
    score += 5 if (use_case or additional_info) else 0
    score += 5 if preferred_call_time else 0
    return {
        "stage": stage,
        "score": min(score, 100),
        "missing_fields": missing,
    }


def capture_explicit_tashfeen_lead_details(
    message: str,
    has_existing_lead: bool = False,
    awaiting_budget: bool = False,
    awaiting_call_time: bool = False,
    awaiting_additional_info: bool = False,
) -> dict:
    """Capture only immigration lead details explicitly provided in a message."""
    text = message.strip()
    lowered = text.casefold()
    email_match = re.search(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        text,
        re.I,
    )
    phone_match = re.search(
        r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s.-]?){3,5}\d{2,4}",
        text,
    )
    name_match = re.search(
        r"\b(?:my name is|this is|i am|i'm)\s+"
        r"(?!interested\b|looking\b|applying\b|planning\b|seeking\b|currently\b)"
        r"([A-Za-z][A-Za-z'-]*(?:\s+(?!(?:and|from|email|phone|budget|country|my)\b)"
        r"[A-Za-z][A-Za-z'-]*){0,2})"
        r"(?=[,.!?]|$|\s+(?:and|from|email|phone|budget|country|my)\b)",
        text,
        re.I,
    )
    explicitly_requests_follow_up = any(
        marker in lowered for marker in _FOLLOW_UP_MARKERS
    )

    captured = {}
    if explicitly_requests_follow_up:
        captured["callback_requested"] = True
    if email_match:
        captured["email"] = email_match.group(0)
    if phone_match:
        captured["phone"] = phone_match.group(0)
    if name_match:
        captured["name"] = name_match.group(1).strip()
    country_match = re.search(
        r"\b(?:from|based in|country(?:\s+is)?)\s*"
        r"(" + "|".join(re.escape(country) for country in _COUNTRIES) + r")\b",
        text,
        re.I,
    )
    if country_match:
        captured["country"] = country_match.group(1).strip()

    destination_matches = []
    for marker, label in _DESTINATIONS:
        pattern = r"(?<!\w)" + re.escape(marker) + r"(?!\w)"
        for match in re.finditer(pattern, lowered):
            destination_matches.append((match.start(), match.end(), label))

    destination = None
    if destination_matches:
        target_terms = [
            match.span()
            for match in re.finditer(
                r"\b(?:visa|permit|immigration|immigrate|residency|citizenship|"
                r"study|work|visit|move|to|for)\b",
                lowered,
            )
        ]
        if target_terms:
            ranked = sorted(
                (
                    min(
                        abs(start - term_end) if term_end <= start else
                        abs(term_start - end) if term_start >= end else 0
                        for term_start, term_end in target_terms
                    ),
                    start,
                    label,
                )
                for start, end, label in destination_matches
            )
            best_distance = ranked[0][0]
            best_labels = {
                label for distance, _, label in ranked
                if distance == best_distance
            }
            if len(best_labels) == 1:
                destination = best_labels.pop()
        elif len({label for _, _, label in destination_matches}) == 1:
            destination = destination_matches[0][2]
    if destination:
        captured["destination_country"] = destination

    route = next(
        (
            label
            for marker, label in _IMMIGRATION_ROUTES
            if re.search(r"(?<!\w)" + re.escape(marker) + r"(?!\w)", lowered)
        ),
        None,
    )
    if route:
        if destination == "United Kingdom" and route in {
            "Visitor visa", "Study visa", "Work permit", "Work visa",
        }:
            route = f"UK {route}"
        elif destination == "United States" and route in {
            "Visitor visa", "Study visa", "Work permit", "Work visa",
        }:
            route = f"US {route}"
        elif destination == "Canada" and route == "Visitor visa":
            route = "Canada visitor visa"
        captured["product_interest"] = route

    budget_match = re.search(
        r"\bbudget(?:\s+(?:is|of|around|about|approximately))?\s*[:=-]?\s*"
        r"([^;\n.!?]{1,100})",
        text,
        re.I,
    )
    budget_value = None
    if budget_match:
        candidate = budget_match.group(1).strip()
        if re.search(r"\d|[$£€]", candidate):
            budget_value = candidate
    if not budget_value and awaiting_budget and not re.search(
        r"\b(?:skip|prefer not|rather not|not comfortable|not sure|don't know|"
        r"dont know|no budget|none|decline)\b",
        lowered,
    ):
        amount = r"\d[\d,]*(?:\.\d+)?"
        budget_answer = re.search(
            rf"(?:[$£€]\s*{amount}(?:\s*(?:-|–|to)\s*[$£€]?\s*{amount})?"
            rf"|(?:CAD|USD|GBP|PKR|Rs\.?)\s*{amount}"
            rf"(?:\s*(?:-|–|to)\s*{amount})?"
            rf"|{amount}(?:\s*(?:-|–|to)\s*{amount})?\s*"
            rf"(?:CAD|USD|GBP|PKR|Rs\.?|rupees?|dollars?|pounds?|"
            rf"lakh(?:s)?|lac(?:s)?|crore(?:s)?|million|thousand|k)\b"
            rf"|^\s*{amount}(?:\s*(?:-|–|to)\s*{amount})?\s*$)",
            text[:100],
            re.I,
        )
        if budget_answer:
            candidate = budget_answer.group(0).strip()
            if len(re.sub(r"\D", "", candidate)) < 10:
                budget_value = candidate
    if budget_value:
        captured["budget_range"] = budget_value

    call_time_match = re.search(
        r"\b(?:preferred\s+(?:calling|call)\s+time|best\s+time\s+to\s+call|"
        r"good\s+time\s+to\s+call|time\s+for\s+(?:a\s+)?call|"
        r"call\s+me\s+(?:at|after|before)|phone\s+me\s+at)"
        r"\s*(?:(?:is|would\s+be|:|=)\s*)?([^;.!?\n]{1,80})",
        text,
        re.I,
    )
    if call_time_match:
        captured["preferred_call_time"] = call_time_match.group(1).strip()
    elif awaiting_call_time and (
        re.search(
            r"\b(?:morning|afternoon|evening|night|weekdays?|weekends?|"
            r"mondays?|tuesdays?|wednesdays?|thursdays?|fridays?|saturdays?|sundays?|"
            r"after|before|around|between|any\s*time|anytime)\b|"
            r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b",
            lowered,
        )
        or re.fullmatch(
            r"\s*\d{1,2}(?::\d{2})?\s*(?:-|–|to)\s*"
            r"\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*",
            lowered,
        )
    ):
        captured["preferred_call_time"] = text[:80].strip()

    additional_match = re.search(
        r"\b(?:additional information|additional info|case details|my situation|"
        r"my case is|extra details)\s*[:=-]\s*([^.!?\n]{1,500})",
        text,
        re.I,
    )
    if additional_match:
        captured["additional_info"] = additional_match.group(1).strip()
    elif awaiting_additional_info and text:
        normalized_additional = re.sub(r"[\W_]+", " ", lowered).strip()
        skipped_additional = normalized_additional in {
            "no",
            "no thanks",
            "no thank you",
            "nothing",
            "nothing else",
            "nothing else thank you",
            "nothing more",
            "thats all",
            "that is all",
            "skip",
            "prefer not",
            "prefer not to share",
            "id rather not",
            "i would rather not",
            "none",
            "yes",
            "yes please",
            "sure",
            "okay",
        }
        if not skipped_additional:
            captured["additional_info"] = text[:500].strip()

    if explicitly_requests_follow_up and not captured.get("product_interest"):
        captured["product_interest"] = GENERAL_INQUIRY
    elif (
        not captured.get("product_interest")
        and destination
        and re.search(r"\b(?:immigration|immigrate|visa|permit|residency)\b", lowered)
    ):
        captured["product_interest"] = GENERAL_INQUIRY

    if (
        destination
        and not has_existing_lead
        and not explicitly_requests_follow_up
        and not captured.get("product_interest")
        and not captured.get("budget_range")
        and not captured.get("additional_info")
        and not captured.get("name")
        and not captured.get("phone")
        and not captured.get("email")
        and not re.search(r"\b(?:immigration|immigrate|visa|permit|residency)\b", lowered)
    ):
        return {}

    has_lead_intent = any(
        captured.get(field)
        for field in (
            "destination_country",
            "product_interest",
            "budget_range",
            "preferred_call_time",
            "additional_info",
        )
    )
    if has_existing_lead and any(
        captured.get(field)
        for field in ("name", "phone", "email", "country", "preferred_call_time")
    ):
        has_lead_intent = True
    return captured if has_lead_intent else {}
