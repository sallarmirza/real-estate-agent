"""Tools available to the agent, run through LangGraph's ToolNode.

1. search_knowledge_base  -> customer support (RAG, always runs before
                              the model answers a property/company question)
2. save_lead_info         -> lead management. This is the "intelligent"
                              one: it auto-fills the phone number on
                              WhatsApp, validates email/phone format,
                              merges with what's already known, classifies
                              the lead stage using the exact rules from
                              company_data.py's "Lead Qualification
                              Questions" section, and tells the model
                              precisely what's still missing so it asks
                              for the right thing next -- instead of
                              re-asking for info it already has.
3. escalate_to_human      -> handoff to a human agent.
"""

import re
from typing import Annotated, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from knowledge_base.retriever import format_context, retrieve_documents
from lead_intelligence.lead_scoring import REQUIRED_CONTACT_FIELDS, classify_lead
from memory.long_term_memory import mark_handoff, upsert_lead

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _looks_like_valid_phone(phone: str) -> bool:
    """Accept international numbers with 10 to 15 digits."""
    digits = re.sub(r"[^\d]", "", phone)
    return (
        re.fullmatch(r"\+?[\d\s().-]+", phone.strip()) is not None
        and 10 <= len(digits) <= 15
    )


def _merge_lead_notes(
    existing: Optional[str],
    notes: Optional[str],
    property_size: Optional[str],
    buying_selling_requirement: Optional[str],
    additional_requirements: Optional[str],
    purchase_purpose: Optional[str] = None,
    customer_priorities: Optional[str] = None,
    customer_concerns: Optional[str] = None,
    rejected_recommendations: Optional[str] = None,
    contact_sharing_declined: Optional[bool] = None,
) -> Optional[str]:
    """Keep non-schema qualification details in the existing CRM notes field."""
    values = existing.splitlines() if existing and existing.strip() else []
    for label, value in (
        ("Property size", property_size),
        ("Requirement", buying_selling_requirement),
        ("Purchase purpose", purchase_purpose),
        ("Priorities", customer_priorities),
        ("Concerns", customer_concerns),
        ("Rejected recommendations", rejected_recommendations),
        ("Additional requirements", additional_requirements),
        ("Notes", notes),
    ):
        if value and value.strip():
            values = [
                line for line in values
                if not line.casefold().startswith(f"{label.casefold()}:")
            ]
            values.append(f"{label}: {value.strip()}")
    if contact_sharing_declined is not None:
        values = [
            line for line in values
            if not line.casefold().startswith("contact sharing:")
        ]
        if contact_sharing_declined:
            values.append("Contact sharing: declined")
    return "\n".join(values) or None


def _merge_context_values(
    existing: Optional[str],
    updated: Optional[str],
) -> Optional[str]:
    """Retain distinct preference and objection details across turns."""
    if not updated or not updated.strip():
        return existing
    if not existing or not existing.strip():
        return updated.strip()
    existing_values = [value.strip() for value in existing.split(" | ")]
    merged_values = list(existing_values)
    known_values = {value.casefold() for value in existing_values}
    for value in updated.split(" | "):
        value = value.strip()
        if value and value.casefold() not in known_values:
            merged_values.append(value)
            known_values.add(value.casefold())
    return " | ".join(merged_values)


@tool
def search_knowledge_base(query: str) -> str:
    """Search Tanveer Associates' knowledge base for information about
    projects, pricing/payment plans, locations, amenities, company
    background, or any other company-related question. Current-turn RAG
    records are provided automatically; call this tool when that context is
    empty, incomplete, or needs a more focused lookup. Never answer from
    memory. When matching a property type to areas, search for both the
    requested type and its locations; report only explicit matches.
    Include the user's known city, area, property type, and budget in catalog
    or alternative searches. Exact matching scans all source records, so use
    every relevant result and retain its source/category metadata.
    A broad residential query returns the complete verified residential
    project facts, not only the highest-ranked search chunks. Status queries
    such as ongoing, finishing, or delivered return the complete facts for
    projects explicitly listed in that stage.
    """
    documents = retrieve_documents(query)
    return format_context(documents)


@tool
def save_lead_info(
    name: Optional[str] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
    property_type: Optional[str] = None,
    city_or_area: Optional[str] = None,
    property_size: Optional[str] = None,
    buying_selling_requirement: Optional[str] = None,
    purchase_purpose: Optional[str] = None,
    customer_priorities: Optional[str] = None,
    customer_concerns: Optional[str] = None,
    rejected_recommendations: Optional[str] = None,
    additional_requirements: Optional[str] = None,
    contact_sharing_declined: Optional[bool] = None,
    budget_range: Optional[str] = None,
    financing_method: Optional[str] = None,
    purchase_timeline: Optional[str] = None,
    preferred_call_time: Optional[str] = None,
    site_visit_requested: Optional[bool] = None,
    notes: Optional[str] = None,
    state: Annotated[dict, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = None,
) -> Command:
    """Save or update anything you've learned about this lead: contact
    details (name, phone, email), property interest (property_type,
    city_or_area, property_size, buying_selling_requirement,
    purchase_purpose, customer_priorities, customer_concerns,
    rejected_recommendations, additional_requirements), qualification info
    (budget_range, financing_method, purchase_timeline), scheduling
    (preferred_call_time, site_visit_requested), or the user's explicit
    refusal to share contact details. Call this as soon as the user shares
    relevant information during a genuine property inquiry, even before
    contact details are complete. It creates or updates the single existing
    CRM row for this user and merges with what's already known. Do not create
    a lead after a user rejects all property help unless they explicitly opt
    in to future contact.
    On WhatsApp you do not need to ask
    for a phone number; it is captured automatically from the sender. On
    Facebook Messenger and web chat you MUST ask for the phone number --
    it is never captured automatically on those platforms; never tell a
    Facebook or web user their number is already known.
    After calling this, only ask the user for whatever this tool reports
    as still missing -- never re-ask for something already saved.

    preferred_call_time: include both the day AND the time exactly as the
    user stated them, e.g. "Monday 3pm", "Thu 7am", "Saturday morning".
    Never save only the time without the day when the user mentioned one.
    """
    user_id = state["user_id"]
    platform = state["platform"]

    warnings = []

    # WhatsApp: the sender's phone number IS the user_id, so we never need
    # to ask for it -- auto-fill it the first time we save anything for them.
    if platform == "whatsapp" and not phone and not state.get("user_phone"):
        phone = user_id

    if email and not _EMAIL_RE.match(email):
        warnings.append(f"'{email}' doesn't look like a valid email, so it wasn't saved.")
        email = None

    if phone and not _looks_like_valid_phone(phone):
        warnings.append(f"'{phone}' doesn't look like a valid phone number, so it wasn't saved.")
        phone = None

    merged_property_size = property_size or state.get("property_size")
    merged_requirement = (
        buying_selling_requirement or state.get("buying_selling_requirement")
    )
    merged_purpose = purchase_purpose or state.get("purchase_purpose")
    merged_priorities = _merge_context_values(
        state.get("customer_priorities"), customer_priorities
    )
    merged_concerns = _merge_context_values(
        state.get("customer_concerns"), customer_concerns
    )
    merged_rejected_recommendations = _merge_context_values(
        state.get("rejected_recommendations"), rejected_recommendations
    )
    merged_additional_requirements = (
        additional_requirements or state.get("additional_requirements")
    )
    merged_contact_declined = (
        contact_sharing_declined
        if contact_sharing_declined is not None
        else (
            False
            if name or phone or email
            else state.get("contact_sharing_declined", False)
        )
    )
    merged = {
        "name": name or state.get("user_name"),
        "phone": phone or state.get("user_phone"),
        "email": email or state.get("user_email"),
        "property_type": property_type or state.get("property_type"),
        "city_or_area": city_or_area or state.get("city_or_area"),
        "budget_range": budget_range or state.get("budget_range"),
        "financing_method": financing_method or state.get("financing_method"),
        "purchase_timeline": purchase_timeline or state.get("purchase_timeline"),
        "preferred_call_time": preferred_call_time or state.get("preferred_call_time"),
        "site_visit_requested": (
            site_visit_requested if site_visit_requested is not None
            else state.get("site_visit_requested", False)
        ),
    }
    merged_notes = _merge_lead_notes(
        state.get("lead_notes"),
        notes,
        merged_property_size,
        merged_requirement,
        merged_additional_requirements,
        purchase_purpose=merged_purpose,
        customer_priorities=merged_priorities,
        customer_concerns=merged_concerns,
        rejected_recommendations=merged_rejected_recommendations,
        contact_sharing_declined=merged_contact_declined,
    )

    classification = classify_lead(
        platform=platform,
        message_count=len(state.get("messages", [])),
        **merged,
    )
    stage, score = classification["stage"], classification["score"]
    missing_fields = classification["missing_fields"]
    if merged_contact_declined:
        missing_fields = [
            field for field in missing_fields
            if field not in REQUIRED_CONTACT_FIELDS.get(platform, ["name", "phone"])
            and field != "preferred_call_time"
        ]

    lead = upsert_lead(
        user_id=user_id,
        platform=platform,
        stage=stage,
        score=score,
        message_count=sum(
            1 for message in state.get("messages", [])
            if getattr(message, "type", None) == "human"
        ),
        site_visit_answered=site_visit_requested is not None,
        notes=merged_notes,
        conversation_messages=state.get("messages", []),
        **merged,
    )

    missing_contact = [
        field
        for field in REQUIRED_CONTACT_FIELDS.get(platform, ["name", "phone"])
        if not merged.get(field)
    ]
    if lead is None:
        status_line = "The CRM did not confirm the lead save. Do not say it was created."
    elif merged_contact_declined:
        status_line = (
            "Property inquiry saved in the CRM. The user declined contact sharing; "
            "continue helping without asking for contact details again."
        )
    elif missing_contact:
        status_line = (
            "Property inquiry saved in the CRM. Contact information is still "
            "needed: " + " and ".join(missing_contact) + "."
        )
    else:
        status_line = f"Lead saved. stage={stage}, score={score}."
    if missing_fields:
        status_line += f" Still missing (ask for this next, only what's listed): {', '.join(missing_fields)}."
    else:
        if merged_contact_declined:
            status_line += (
                " Contact sharing was declined; do not ask for call time or "
                "site visit. Continue helping without follow-up requests."
            )
        else:
            status_line += (
                " All qualification info is complete -- confirm the call "
                "time/site visit with the user."
            )
    if warnings:
        status_line += " " + " ".join(warnings)

    return Command(
        update={
            "user_name": merged["name"],
            "user_phone": merged["phone"],
            "user_email": merged["email"],
            "property_type": merged["property_type"],
            "city_or_area": merged["city_or_area"],
            "property_size": merged_property_size,
            "buying_selling_requirement": merged_requirement,
            "purchase_purpose": merged_purpose,
            "customer_priorities": merged_priorities,
            "customer_concerns": merged_concerns,
            "rejected_recommendations": merged_rejected_recommendations,
            "additional_requirements": merged_additional_requirements,
            "lead_notes": merged_notes,
            "contact_sharing_declined": merged_contact_declined,
            "budget_range": merged["budget_range"],
            "financing_method": merged["financing_method"],
            "purchase_timeline": merged["purchase_timeline"],
            "preferred_call_time": merged["preferred_call_time"],
            "site_visit_requested": merged["site_visit_requested"],
            "lead_stage": stage,
            "lead_score": score,
            "messages": [ToolMessage(content=status_line, tool_call_id=tool_call_id)],
        }
    )


@tool
def escalate_to_human(
    reason: str,
    state: Annotated[dict, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = None,
) -> Command:
    """Flag this conversation for a human sales agent to take over. Use
    this when: the user explicitly asks for a human/agent, wants to
    negotiate price, is upset or complaining, or asks something outside
    what the knowledge base covers (e.g. legal/contract specifics). After
    calling this, tell the user a specialist will follow up shortly --
    do not keep answering on their behalf.
    """
    mark_handoff(user_id=state["user_id"], platform=state["platform"], reason=reason)

    return Command(
        update={
            "handoff_requested": True,
            "handoff_reason": reason,
            "messages": [
                ToolMessage(
                    content="Conversation flagged for human follow-up.",
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )


TOOLS = [search_knowledge_base, save_lead_info, escalate_to_human]
