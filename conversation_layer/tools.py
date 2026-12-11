"""NourDoc knowledge, inquiry-capture and human-handoff tools."""

import logging
import re
from typing import Annotated, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from knowledge_base.retriever import format_context, retrieve_documents
from lead_intelligence.lead_scoring import classify_lead
from memory.long_term_memory import mark_handoff, upsert_lead

logger = logging.getLogger(__name__)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE_RE = re.compile(r"^\+?[\d\s().-]+$")


@tool
def search_knowledge_base(query: str) -> str:
    """Retrieve relevant NourDoc knowledge for product,
company, tagline, features, clinical workflows, pricing,
security, integrations, deployment and support questions.

Use this tool whenever the user's question requires
NourDoc-specific information that is not already
available in the retrieved context.

For short or ambiguous follow-up questions, use the
conversation history to resolve the user's intent,
then search using a complete standalone query.

Always use retrieved source records as the authority
for NourDoc factual answers.
"""
    return format_context(retrieve_documents(query, top_k=20))

@tool
def save_lead_info(
    name: Optional[str] = None,
    email: Optional[str] = None,
    phone: Optional[str] = None,
    company_name: Optional[str] = None,
    clinic_hospital_name: Optional[str] = None,
    country: Optional[str] = None,
    product_interest: Optional[str] = None,
    use_case: Optional[str] = None,
    expected_usage: Optional[str] = None,
    budget_range: Optional[str] = None,
    preferred_contact_time: Optional[str] = None,
    callback_requested: Optional[bool] = None,
    state: Annotated[dict, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = None,
) -> Command:
    """Save NourDoc prospect details incrementally. Call this as soon as the
    user shares any genuine sales, demo, enterprise or partnership requirement,
    even before the lead is complete. Required qualification fields are name,
    phone or email, clinic/hospital name, expected_usage and budget_range.
    On WhatsApp, capture the sender's phone automatically. On other channels,
    request a phone or work email only after the user asks for follow-up or
    voluntarily provides an operational contact. Do not invent missing fields.
    """
    user_id = state["user_id"]
    platform = state["platform"]
    warnings = []

    if email and not _EMAIL_RE.fullmatch(email.strip()):
        warnings.append("The email did not look valid and was not saved.")
        email = None
    elif email:
        email = email.strip()
    if phone:
        digits = re.sub(r"\D", "", phone)
        if not _PHONE_RE.fullmatch(phone.strip()) or not 10 <= len(digits) <= 15:
            warnings.append("The phone number did not look valid and was not saved.")
            phone = None

    merged_name = name or state.get("user_name")
    merged_email = email or state.get("user_email")
    merged_phone = phone or state.get("user_phone")
    if platform == "whatsapp" and not merged_phone:
        merged_phone = user_id
    merged_clinic = (
        clinic_hospital_name
        or state.get("clinic_hospital_name")
        or company_name
        or state.get("company_name")
    )
    merged_usage = expected_usage or state.get("expected_usage")
    merged_budget = budget_range or state.get("budget_range")
    merged_callback_requested = (
        callback_requested
        if callback_requested is not None
        else bool(state.get("callback_requested", False))
    )
    note_values = [
        f"{label}: {value.strip()}"
        for label, value in (
            ("Company", company_name),
            ("Country", country),
            ("Clinic/Hospital", merged_clinic),
            ("Product interest", product_interest),
            ("Use case", use_case),
            ("Expected usage", merged_usage),
            ("Budget", merged_budget),
            ("Preferred contact time", preferred_contact_time),
        )
        if value and value.strip()
    ]
    merged_notes = "\n".join(note_values) or "NourDoc follow-up inquiry"

    classification = classify_lead(
        platform=platform,
        name=merged_name,
        phone=merged_phone,
        email=merged_email,
        company_name=merged_clinic,
        country=country or state.get("country"),
        product_interest=product_interest or state.get("product_interest"),
        use_case=use_case or state.get("use_case"),
        expected_usage=merged_usage,
        budget_range=merged_budget,
        preferred_call_time=preferred_contact_time,
        callback_requested=merged_callback_requested,
        message_count=len(state.get("messages", [])),
    )
    score = classification["score"]
    lead_stage = classification["stage"]
    try:
        lead = upsert_lead(
            user_id=user_id,
            platform=platform,
            name=merged_name,
            phone=merged_phone,
            email=merged_email,
            notes=merged_notes,
            stage=lead_stage,
            score=score,
            company_name=merged_clinic,
            country=country,
            product_interest=product_interest or "General NourDoc inquiry",
            use_case=use_case,
            expected_usage=merged_usage,
            budget_range=merged_budget,
            preferred_call_time=preferred_contact_time,
            callback_requested=merged_callback_requested,
        )
    except Exception:
        logger.exception("NourDoc inquiry save failed for platform=%s", platform)
        raise

    if lead is None:
        logger.error("CRM did not confirm NourDoc inquiry save for platform=%s", platform)
        status = "The CRM did not confirm that the inquiry was saved. Do not say it was saved."
    else:
        logger.info("NourDoc inquiry saved for platform=%s", platform)
        status = (
            "The NourDoc inquiry was saved. Only the contact details and needs "
            "actually provided by the user were recorded."
        )
    if merged_callback_requested:
        status += (
            " The user requested follow-up; this tool only records the request "
            "and does not confirm that a person has responded."
        )
    if warnings:
        status += " " + " ".join(warnings)
    if classification["missing_fields"]:
        status += (
            " Still missing for a complete NourDoc lead: "
            + ", ".join(classification["missing_fields"])
            + "."
        )

    return Command(
        update={
            "user_name": merged_name,
            "user_email": merged_email,
            "user_phone": merged_phone,
            "lead_notes": merged_notes,
            "callback_requested": merged_callback_requested,
            "clinic_hospital_name": merged_clinic,
            "country": country or state.get("country"),
            "product_interest": product_interest or state.get("product_interest"),
            "use_case": use_case or state.get("use_case"),
            "expected_usage": merged_usage,
            "budget_range": merged_budget,
            "messages": [ToolMessage(content=status, tool_call_id=tool_call_id)],
        }
    )


@tool
def escalate_to_human(
    reason: str,
    state: Annotated[dict, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = None,
) -> Command:
    """Flag the conversation for a human specialist when the user asks for
    one or needs unconfirmed clinical, contractual, technical or commercial
    details. Do not promise that someone has already replied or a response time.
    """
    upsert_lead(
        user_id=state["user_id"],
        platform=state["platform"],
        product_interest="Support request",
        stage="engaged",
        notes=f"Human follow-up requested: {reason}",
    )
    mark_handoff(user_id=state["user_id"], platform=state["platform"], reason=reason)
    return Command(
        update={
            "handoff_requested": True,
            "handoff_reason": reason,
            "messages": [
                ToolMessage(
                    content=(
                        "The conversation was flagged for human follow-up. "
                        "No response time or completed contact is confirmed."
                    ),
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )


TOOLS = [search_knowledge_base, save_lead_info, escalate_to_human]
