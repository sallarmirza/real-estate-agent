"""LangGraph tool-calling workflow for NourDoc support and sales inquiries."""

import logging
import os

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from conversation_layer.state import AgentState
from conversation_layer.system_prompt import (
    build_system_prompt,
    ensure_first_reply_introduction,
    classify_user_intent,
    is_clear_off_topic_message,
    off_topic_redirect,
)
from conversation_layer.tools import TOOLS
from knowledge_base.retriever import format_context, retrieve_documents
from lead_intelligence.lead_scoring import (
    capture_explicit_nourdoc_lead_details,
    classify_lead,
)
from knowledge_base.company_data import CATEGORIZED_INFO
from memory.long_term_memory import get_lead, increment_message_count, update_lead_summary, upsert_lead
from memory.short_term_memory import build_thread_id, get_checkpointer

logger = logging.getLogger(__name__)

_llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-5"),
    reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "low"),
).bind_tools(TOOLS, parallel_tool_calls=False)

_NON_SEARCH_REPLIES = {
    "hi", "hello", "hey", "yes", "yeah", "yep", "no", "no thanks",
    "no thank you", "ok", "okay", "thanks", "thank you", "bye",
}


def retrieve_turn_context(state: AgentState) -> dict:
    """Fetch NourDoc source records before the model answers a substantive turn."""
    latest_user_message = next(
        (message for message in reversed(state["messages"]) if getattr(message, "type", None) == "human"),
        None,
    )
    user_text = getattr(latest_user_message, "content", "")
    if not isinstance(user_text, str) or not user_text.strip():
        return {"retrieval_context": ""}
    intent = classify_user_intent(user_text)
    if intent in {"unrelated", "unknown", "greeting"}:
        return {"retrieval_context": ""}
    if user_text.casefold().strip().rstrip(".!?؟") in _NON_SEARCH_REPLIES:
        return {"retrieval_context": ""}
    if is_clear_off_topic_message(user_text):
        return {"retrieval_context": ""}
    documents = retrieve_documents(user_text, top_k=16)
    return {"retrieval_context": format_context(documents)}


def call_model(state: AgentState) -> dict:
    """Generate a response using retrieved context and available support tools."""
    latest_user_message = next(
        (message for message in reversed(state["messages"]) if getattr(message, "type", None) == "human"),
        None,
    )
    user_text = getattr(latest_user_message, "content", "")
    intent = classify_user_intent(user_text) if isinstance(user_text, str) else "unknown"
    if isinstance(user_text, str):
        normalized = user_text.casefold()
        asks_subscription_plans = any(
            term in normalized
            for term in (
                "starter", "growth", "professional", "enterprise",
                "subscription plan", "subscription plans",
                "monthly plan", "monthly plans", "plan prices",
                "plan price", "pricing plans", "pricing plan",
            )
        ) or (
            "price" in normalized
            and any(
                term in normalized
                for term in ("plan", "plans", "starter", "growth", "professional")
            )
        )
        if asks_subscription_plans:
            answer = (
                "NourDoc's supplied Pakistan catalogue shows these reference plan allowances:\n\n"
                "- Free Trial: proposed 30 processing minutes at PKR 0.\n"
                "- Starter: 300 minutes/month; displayed reference price PKR 5,817/month.\n"
                "- Growth: 1,500 minutes/month; displayed reference price PKR 29,085/month.\n"
                "- Professional: 5,000 minutes/month; displayed reference price PKR 96,950/month.\n"
                "- Enterprise: 50,000 to 1,000,000+ minutes/month; custom quotation.\n\n"
                "The recurring Starter, Growth and Professional prices and the final "
                "overage terms are subject to official commercial approval. The "
                "Free Trial allowance is also described as proposed. Availability, "
                "taxes and final checkout terms should be confirmed before purchase.\n\n"
                "How many consultations or encounters does your clinic or hospital "
                "process per month, and what monthly budget are you considering?"
            )
            answer, intro_sent = ensure_first_reply_introduction(
                answer,
                state["messages"],
                state.get("intro_sent", False),
            )
            return {"messages": [AIMessage(content=answer)], "intro_sent": intro_sent}
        asks_output_formats = any(
            term in normalized
            for term in (
                "output format", "output formats", "supported format",
                "supported formats", "format supported", "formats supported",
                "json", "xml", "csv", "pdf", "api payload",
            )
        )
        if asks_output_formats:
            answer = (
                "NourDoc's supplied platform information lists JSON, XML, CSV, "
                "PDF and API or integration payload outputs.\n\n"
                "Output availability can be configured according to the target "
                "workflow and organization-specific format requirements. A "
                "specific EHR, EMR, HIMS or API integration also requires "
                "technical confirmation."
            )
            answer, intro_sent = ensure_first_reply_introduction(
                answer,
                state["messages"],
                state.get("intro_sent", False),
            )
            return {"messages": [AIMessage(content=answer)], "intro_sent": intro_sent}
        asks_why_use_nourdoc = any(
            term in normalized
            for term in (
                "why should i use",
                "why use nourdoc",
                "why choose nourdoc",
                "why nourdoc",
                "benefits of nourdoc",
                "better than",
                "competitor",
                "comparison",
                "another service",
                "used another",
            )
        )
        if asks_why_use_nourdoc:
            answer = (
                "NourDoc helps reduce repetitive clinical documentation so clinicians "
                "can spend more time with patients. It converts speech and clinical "
                "notes into structured SOAP documentation, supports ICD-10/CPT "
                "workflows, and offers JSON, XML, CSV, PDF and API-ready outputs "
                "for downstream healthcare systems.\n\n"
                "It is designed to keep professional review in the workflow and "
                "support flexible cloud, on-premises or hybrid deployments.\n\n"
                "Which clinic or hospital do you work with, and roughly how many "
                "consultations or encounters do you process per month?"
            )
            answer, intro_sent = ensure_first_reply_introduction(
                answer,
                state["messages"],
                state.get("intro_sent", False),
            )
            return {"messages": [AIMessage(content=answer)], "intro_sent": intro_sent}
        asks_compliance_review = any(
            term in normalized
            for term in (
                "compliance", "hipaa", "gdpr", "regulatory",
                "data residency", "security review", "deployment model",
            )
        )
        if asks_compliance_review:
            answer = (
                "NourDoc can scope the required controls and agreements only after "
                "the country or region is known.\n\n"
                "Please share:\n"
                "- Your name\n"
                "- Work email\n"
                "- Clinic or hospital name\n"
                "- Country or region\n"
                "- Expected monthly encounter or consultation volume\n"
                "- Monthly budget\n\n"
                "I will capture these details in NourDoc's lead system for follow-up."
            )
            answer, intro_sent = ensure_first_reply_introduction(
                answer,
                state["messages"],
                state.get("intro_sent", False),
            )
            return {"messages": [AIMessage(content=answer)], "intro_sent": intro_sent}
        asks_app_availability = any(
            term in normalized
            for term in ("available for ios", "ios app", "iphone app", "ipad app", "android app", "google play")
        )
        if asks_app_availability:
            answer = (
                "NourDoc's supplied website states that a point-of-care Android app "
                "is available: Android v1.0 and Google Play are listed.\n\n"
                "The supplied website content does not confirm an iOS app or iPad "
                "availability.\n\n"
                "Could you share your name and work email so I can capture this "
                "iOS availability follow-up for NourDoc?"
            )
            answer, intro_sent = ensure_first_reply_introduction(
                answer,
                state["messages"],
                state.get("intro_sent", False),
            )
            return {"messages": [AIMessage(content=answer)], "intro_sent": intro_sent}
        asks_brand_overview = (
            "what is " in normalized
            or "what is" in normalized
            or "tell me about" in normalized
        ) and any(
            alias in normalized.replace("-", " ")
            for alias in ("nourdoc", "nour doc", "neudoc", "newdoc")
        )
        if asks_brand_overview:
            overview_facts = CATEGORIZED_INFO.get("Brand and Company", [])[:3]
            core_facts = CATEGORIZED_INFO.get("Product and Core Capabilities", [])[:4]
            answer = (
                "NourDoc is ambient clinical intelligence for modern healthcare.\n\n"
                + "\n".join(f"- {fact}" for fact in (overview_facts + core_facts))
            )
            answer, intro_sent = ensure_first_reply_introduction(
                answer,
                state["messages"],
                state.get("intro_sent", False),
            )
            return {"messages": [AIMessage(content=answer)], "intro_sent": intro_sent}
    if intent in {"unrelated", "unknown"}:
        answer = off_topic_redirect(user_text)
        if answer is not None:
            answer, intro_sent = ensure_first_reply_introduction(
                answer, state["messages"], state.get("intro_sent", False)
            )
            return {"messages": [AIMessage(content=answer)], "intro_sent": intro_sent}

    response = _llm.invoke(
        [SystemMessage(content=build_system_prompt(state))] + state["messages"]
    )
    if response.tool_calls:
        return {"messages": [response]}

    intro_sent = state.get("intro_sent", False)
    if isinstance(response.content, str):
        answer, intro_sent = ensure_first_reply_introduction(
            response.content, state["messages"], intro_sent
        )
        response = response.model_copy(update={"content": answer})
    return {"messages": [response], "intro_sent": intro_sent}


def _build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve_context", retrieve_turn_context)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.set_entry_point("retrieve_context")
    graph.add_edge("retrieve_context", "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=get_checkpointer())


_compiled_graph = _build_graph()


def run_turn(message: str, platform: str, user_id: str) -> str:
    """Run a NourDoc support/sales conversation turn and return its reply."""
    thread_id = build_thread_id(platform, user_id)
    lead = get_lead(user_id, platform) or {}
    config = {"configurable": {"thread_id": thread_id}}
    checkpoint = _compiled_graph.get_state(config)
    saved_state = checkpoint.values if checkpoint else {}
    increment_message_count(user_id, platform)
    explicit_lead = capture_explicit_nourdoc_lead_details(message)
    if explicit_lead:
        existing_name = lead.get("name") or saved_state.get("user_name")
        existing_phone = lead.get("phone") or saved_state.get("user_phone")
        existing_email = lead.get("email") or saved_state.get("user_email")
        existing_company = (
            lead.get("clinic_hospital_name")
            or lead.get("company_name")
            or saved_state.get("clinic_hospital_name")
            or saved_state.get("company_name")
        )
        existing_usage = lead.get("expected_usage") or saved_state.get("expected_usage")
        existing_budget = lead.get("budget_range") or saved_state.get("budget_range")

        merged_name = explicit_lead.get("name") or existing_name
        merged_phone = explicit_lead.get("phone") or existing_phone
        if platform == "whatsapp" and not merged_phone:
            merged_phone = user_id
        merged_email = explicit_lead.get("email") or existing_email
        merged_company = explicit_lead.get("company_name") or existing_company
        merged_usage = explicit_lead.get("expected_usage") or existing_usage
        merged_budget = explicit_lead.get("budget_range") or existing_budget
        merged_interest = explicit_lead.get("product_interest") or lead.get("product_interest")

        classification = classify_lead(
            platform=platform,
            name=merged_name,
            phone=merged_phone,
            email=merged_email,
            company_name=merged_company,
            expected_usage=merged_usage,
            budget_range=merged_budget,
            product_interest=merged_interest,
            message_count=len(saved_state.get("messages", [])) + 1,
        )
        try:
            upsert_lead(
                user_id=user_id,
                platform=platform,
                name=merged_name,
                phone=merged_phone,
                email=merged_email,
                company_name=merged_company,
                product_interest=merged_interest,
                use_case=explicit_lead.get("use_case"),
                country=explicit_lead.get("country"),
                expected_usage=merged_usage,
                budget_range=merged_budget,
                notes="NourDoc sales inquiry; details captured from the user.",
                stage=classification["stage"],
                score=classification["score"],
                callback_requested=False,
                conversation_messages=saved_state.get("messages", []),
            )
        except Exception:
            logger.exception("Could not incrementally save NourDoc lead")

    input_state = {
        "messages": [HumanMessage(content=message)],
        "platform": platform,
        "user_id": user_id,
        "user_name": explicit_lead.get("name") or lead.get("name") or saved_state.get("user_name"),
        "user_phone": (
            explicit_lead.get("phone")
            or lead.get("phone")
            or saved_state.get("user_phone")
            or (user_id if platform == "whatsapp" else None)
        ),
        "user_email": explicit_lead.get("email") or lead.get("email") or saved_state.get("user_email"),
        "lead_notes": lead.get("notes") or saved_state.get("lead_notes"),
        "callback_requested": bool(saved_state.get("callback_requested", False)),
        "company_name": explicit_lead.get("company_name") or lead.get("company_name") or saved_state.get("company_name"),
        "clinic_hospital_name": explicit_lead.get("company_name") or lead.get("clinic_hospital_name") or saved_state.get("clinic_hospital_name"),
        "country": explicit_lead.get("country") or lead.get("country") or saved_state.get("country"),
        "product_interest": explicit_lead.get("product_interest") or lead.get("product_interest") or saved_state.get("product_interest"),
        "use_case": explicit_lead.get("use_case") or lead.get("use_case") or saved_state.get("use_case"),
        "expected_usage": explicit_lead.get("expected_usage") or lead.get("expected_usage") or saved_state.get("expected_usage"),
        "budget_range": explicit_lead.get("budget_range") or lead.get("budget_range") or saved_state.get("budget_range"),
        "handoff_requested": bool(lead.get("handoff_requested", False)),
        "handoff_reason": lead.get("handoff_reason"),
        "intro_sent": bool(saved_state.get("intro_sent", False)),
    }

    result = _compiled_graph.invoke(input_state, config=config)
    final_message = result["messages"][-1]
    answer = final_message.content
    if not isinstance(answer, str):
        answer = str(answer)
    final_state = _compiled_graph.get_state(config).values
    update_lead_summary(user_id, platform, final_state.get("messages", []))
    return answer
