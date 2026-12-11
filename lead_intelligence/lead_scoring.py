"""Simple stages for NourDoc support and sales inquiries."""

from typing import Optional
import re

STAGE_NEW = "new"
STAGE_READY_FOR_CALL_MISSING_CONTACT = "follow_up_missing_contact"
STAGE_QUALIFIED_MISSING_CALL_TIME = "follow_up_missing_time"
STAGE_QUALIFIED_READY_FOR_CALL = "qualified_ready_for_call"
STAGE_QUALIFIED = "qualified"
STAGE_NOT_INTERESTED = "engaged"

# A name is enough to identify an inquiry; users may choose email or phone.
REQUIRED_CONTACT_FIELDS = {
    "whatsapp": ["name"],
    "messenger": ["name"],
    "web": ["name"],
}


def _missing_contact_fields(
    platform: str,
    name: Optional[str],
    phone: Optional[str],
    email: Optional[str],
) -> list[str]:
    values = {"name": name, "phone": phone, "email": email}
    return [
        field for field in REQUIRED_CONTACT_FIELDS.get(platform, ["name"])
        if not values.get(field)
    ]


def classify_lead(
    platform: str,
    name: Optional[str] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
    product_interest: Optional[str] = None,
    company_name: Optional[str] = None,
    country: Optional[str] = None,
    use_case: Optional[str] = None,
    expected_usage: Optional[str] = None,
    budget_range: Optional[str] = None,
    preferred_call_time: Optional[str] = None,
    message_count: int = 0,
    callback_requested: bool = False,
    **_legacy_fields: object,
) -> dict:
    """Classify NourDoc lead completeness and follow-up readiness."""
    missing = []
    if not name:
        missing.append("name")
    if not (phone or email):
        missing.append("phone or email")
    if not company_name:
        missing.append("clinic/hospital name")
    if not expected_usage:
        missing.append("expected_usage")
    if not budget_range:
        missing.append("budget_range")
    if callback_requested and not preferred_call_time:
        missing.append("preferred_call_time")

    has_contact = bool(name and (phone or email))
    core_complete = bool(
        name and has_contact and company_name and expected_usage and budget_range
    )
    if callback_requested and not has_contact:
        stage = STAGE_READY_FOR_CALL_MISSING_CONTACT
    elif callback_requested and core_complete and not preferred_call_time:
        stage = STAGE_QUALIFIED_MISSING_CALL_TIME
    elif callback_requested and core_complete:
        stage = STAGE_QUALIFIED_READY_FOR_CALL
    elif core_complete:
        stage = STAGE_QUALIFIED
    elif product_interest or company_name or country or use_case or expected_usage or budget_range:
        stage = STAGE_NOT_INTERESTED
    else:
        stage = STAGE_NOT_INTERESTED

    score = 0
    score += 15 if name else 0
    score += 15 if phone else 0
    score += 10 if email else 0
    score += 15 if company_name else 0
    score += 15 if expected_usage else 0
    score += 15 if budget_range else 0
    score += 5 if product_interest else 0
    score += 5 if use_case else 0
    score += 5 if preferred_call_time else 0
    score += min(max(message_count, 0), 10)
    return {
        "stage": stage,
        "score": min(score * 15, 100),
        "missing_fields": missing,
    }


def capture_explicit_nourdoc_lead_details(message: str) -> dict:
    """Capture only explicitly stated NourDoc sales qualification details."""
    text = message.strip()
    sales_markers = (
        "demo", "trial", "subscription", "pricing", "quote", "quotation",
        "enterprise", "clinic", "hospital", "physician", "doctor",
        "patient", "consultation", "encounter", "budget", "partnership",
        "buy", "purchase", "interested", "ios", "iphone", "ipad",
        "available for ios", "app availability",
        "compliance", "hipaa", "gdpr", "regulatory", "data residency",
        "security review", "deployment model",
        "why should i use", "why use nourdoc", "why choose nourdoc",
        "better than", "competitor", "comparison", "another service",
        "benefit", "convince",
        "starter", "growth", "professional", "enterprise",
        "pricing", "subscription",
    )
    if not any(marker in text.casefold() for marker in sales_markers):
        return {}
    captured = {}

    email_match = re.search(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        text,
        re.I,
    )
    if email_match:
        captured["email"] = email_match.group(0)

    phone_match = re.search(
        r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s.-]?){3,5}\d{2,4}",
        text,
    )
    if phone_match:
        captured["phone"] = phone_match.group(0)

    name_match = re.search(
        r"\b(?:my name is|i am|i'm|this is)\s+"
        r"([A-Z][A-Za-z '-]{1,40})(?=[,.]|$)",
        text,
        re.I,
    )
    if name_match:
        captured["name"] = name_match.group(1).strip()

    from_match = re.search(
        r"\b(?:i am|i'm|we are|from)\s+(?:from\s+)?"
        r"([A-Z][A-Za-z0-9 &'.-]{2,60}?)"
        r"\s+(hospital|clinic|medical\s+center|centre|practice)\b",
        text,
        re.I,
    )
    if from_match:
        captured["company_name"] = (
            from_match.group(1).strip() + " " + from_match.group(2).strip()
        )
    else:
        clinic_named_match = re.search(
            r"\b(?:clinic|hospital)\s+(?:name\s+is|is|named)\s+"
            r"([A-Z][A-Za-z0-9 &'.-]{2,60}?)(?=[,.]|$)",
            text,
            re.I,
        )
        if clinic_named_match:
            captured["company_name"] = clinic_named_match.group(1).strip()

    usage_match = re.search(
        r"\b\d[\d,.]*(?:\s*(?:to|-)\s*\d[\d,.]*)?"
        r"\s*(?:consultations?|patients?|encounters?|documents?|voices?|minutes?)"
        r"(?:\s*(?:per|/)\s*(?:day|month|year))?",
        text,
        re.I,
    )
    if usage_match:
        captured["expected_usage"] = usage_match.group(0).strip()

    budget_match = re.search(
        r"\b(?:pkr|pkrs|usd|rs\.?|rupees|\$)\s*[\d,.]+"
        r"(?:\s*(?:million|lac|lakh|crore|k|thousand|/-)?)"
        r"|budget(?:\s+is)?\s*:?\s*[A-Z]*\s*[\d][\d,.]*"
        r"(?:\s*(?:million|lac|lakh|crore|k|thousand|/-)?)",
        text,
        re.I,
    )
    if budget_match:
        captured["budget_range"] = budget_match.group(0).strip()

    deployment_match = re.search(
        r"\b(cloud|on[- ]premises|hybrid)\s*(?:deployment|model)?\b",
        text,
        re.I,
    )
    if deployment_match:
        captured["use_case"] = deployment_match.group(1).replace("-", " ").strip() + " deployment"

    country_match = re.search(
        r"\b(?:country|region|from|based in)\s*(?:is|in|:)?\s*"
        r"(pakistan|india|saudi arabia|united arab emirates|uae|canada|"
        r"united states|usa|united kingdom|uk|finland|oman|qatar|bahrain|"
        r"australia|germany|france)\b",
        text,
        re.I,
    )
    if country_match:
        captured["country"] = country_match.group(1).strip()

    interest_markers = {
        "starter": "Subscription plan evaluation",
        "growth": "Subscription plan evaluation",
        "professional": "Subscription plan evaluation",
        "enterprise": "Enterprise subscription evaluation",
        "pricing": "Subscription plan evaluation",
        "why should i use": "NourDoc product evaluation",
        "why use nourdoc": "NourDoc product evaluation",
        "why choose nourdoc": "NourDoc product evaluation",
        "why nourdoc": "NourDoc product evaluation",
        "benefit": "NourDoc product evaluation",
        "competitor": "NourDoc product comparison",
        "comparison": "NourDoc product comparison",
        "another service": "NourDoc product evaluation",
        "demo": "Demo request",
        "trial": "Trial request",
        "enterprise": "Enterprise deployment",
        "integration": "Healthcare system integration",
        "pricing": "Pricing and subscription",
        "subscription": "Subscription",
        "partnership": "Partnership",
        "ios": "iOS availability follow-up",
        "iphone": "iOS availability follow-up",
        "ipad": "iOS availability follow-up",
        "compliance": "Compliance and security review",
        "hipaa": "Compliance and security review",
        "gdpr": "Compliance and security review",
        "regulatory": "Compliance and security review",
        "data residency": "Compliance and security review",
    }
    captured["product_interest"] = next(
        (label for marker, label in interest_markers.items() if marker in text.casefold()),
        "NourDoc sales inquiry",
    )
    return captured
