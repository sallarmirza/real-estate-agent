"""LangGraph tool-calling workflow for Tashfeen immigration inquiries."""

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
    budget_question_state,
    call_time_question_state,
    additional_info_question_state,
    is_clear_off_topic_message,
    off_topic_redirect,
)
from conversation_layer.tools import TOOLS
from knowledge_base.retriever import format_context, retrieve_documents
from lead_intelligence.lead_scoring import (
    GENERAL_INQUIRY,
    capture_explicit_tashfeen_lead_details,
    classify_lead,
    has_product_interest,
)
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
    """Fetch Tashfeen source records before the model answers a substantive turn."""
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
    if intent == "unrelated":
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
    """Run a Tashfeen support/consultation turn and return its reply."""
    thread_id = build_thread_id(platform, user_id)
    lead = get_lead(user_id, platform) or {}
    config = {"configurable": {"thread_id": thread_id}}
    checkpoint = _compiled_graph.get_state(config)
    saved_state = checkpoint.values if checkpoint else {}
    increment_message_count(user_id, platform)
    has_existing_lead = any(
        (
            lead.get("product_interest"),
            lead.get("destination_country"),
            saved_state.get("product_interest"),
            saved_state.get("destination_country"),
        )
    )
    saved_messages = saved_state.get("messages", [])
    explicit_lead = capture_explicit_tashfeen_lead_details(
        message,
        has_existing_lead=has_existing_lead,
        awaiting_budget=budget_question_state(saved_messages)[1],
        awaiting_call_time=call_time_question_state(saved_messages)[1],
        awaiting_additional_info=additional_info_question_state(saved_messages)[1],
    )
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
        existing_preferred_call_time = (
            lead.get("preferred_call_time")
            or saved_state.get("preferred_call_time")
        )
        existing_destination = (
            lead.get("destination_country")
            or saved_state.get("destination_country")
        )
        existing_additional_info = (
            lead.get("additional_info")
            or saved_state.get("additional_info")
        )
        existing_country = lead.get("country") or saved_state.get("country")

        merged_name = explicit_lead.get("name") or existing_name
        merged_phone = explicit_lead.get("phone") or existing_phone
        if platform == "whatsapp" and not merged_phone:
            merged_phone = user_id
        merged_email = explicit_lead.get("email") or existing_email
        merged_company = explicit_lead.get("company_name") or existing_company
        merged_usage = explicit_lead.get("expected_usage") or existing_usage
        merged_budget = explicit_lead.get("budget_range") or existing_budget
        merged_preferred_call_time = (
            explicit_lead.get("preferred_call_time")
            or existing_preferred_call_time
        )
        stored_interest = lead.get("product_interest")
        if not has_product_interest(stored_interest):
            stored_interest = None
        captured_interest = explicit_lead.get("product_interest")
        if not has_product_interest(captured_interest):
            captured_interest = None
        saved_interest = saved_state.get("product_interest")
        if not has_product_interest(saved_interest):
            saved_interest = None
        merged_interest = (
            captured_interest
            or stored_interest
            or saved_interest
            or explicit_lead.get("product_interest")
        )
        merged_destination = (
            explicit_lead.get("destination_country") or existing_destination
        )
        merged_additional_info = (
            explicit_lead.get("additional_info") or existing_additional_info
        )
        merged_country = explicit_lead.get("country") or existing_country

        classification = classify_lead(
            platform=platform,
            name=merged_name,
            phone=merged_phone,
            email=merged_email,
            company_name=merged_company,
            expected_usage=merged_usage,
            budget_range=merged_budget,
            preferred_call_time=merged_preferred_call_time,
            product_interest=merged_interest or GENERAL_INQUIRY,
            country=merged_country,
            destination_country=merged_destination,
            additional_info=merged_additional_info,
            callback_requested=explicit_lead.get("callback_requested"),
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
                product_interest=merged_interest or GENERAL_INQUIRY,
                use_case=explicit_lead.get("use_case"),
                country=merged_country,
                destination_country=merged_destination,
                additional_info=merged_additional_info,
                expected_usage=merged_usage,
                budget_range=merged_budget,
                preferred_call_time=merged_preferred_call_time,
                notes=merged_additional_info,
                stage=classification["stage"],
                score=classification["score"],
                callback_requested=explicit_lead.get("callback_requested"),
                conversation_messages=saved_state.get("messages", []),
            )
        except Exception:
            logger.exception("Could not incrementally save Tashfeen inquiry")

    state_interest = next(
        (
            interest
            for interest in (
                explicit_lead.get("product_interest"),
                lead.get("product_interest"),
                saved_state.get("product_interest"),
            )
            if has_product_interest(interest)
        ),
        None,
    )
    existing_interest = next(
        (
            interest
            for interest in (
                lead.get("product_interest"),
                saved_state.get("product_interest"),
            )
            if has_product_interest(interest)
        ),
        None,
    )
    lead_complete_before_turn = bool(
        (lead.get("name") or saved_state.get("user_name"))
        and (
            lead.get("phone")
            or saved_state.get("user_phone")
            or (user_id if platform == "whatsapp" else None)
        )
        and (lead.get("destination_country") or saved_state.get("destination_country"))
        and existing_interest
    )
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
        "destination_country": (
            explicit_lead.get("destination_country")
            or lead.get("destination_country")
            or saved_state.get("destination_country")
        ),
        "product_interest": state_interest,
        "use_case": explicit_lead.get("use_case") or lead.get("use_case") or saved_state.get("use_case"),
        "additional_info": (
            explicit_lead.get("additional_info")
            or lead.get("additional_info")
            or saved_state.get("additional_info")
        ),
        "expected_usage": explicit_lead.get("expected_usage") or lead.get("expected_usage") or saved_state.get("expected_usage"),
        "budget_range": explicit_lead.get("budget_range") or lead.get("budget_range") or saved_state.get("budget_range"),
        "preferred_call_time": (
            explicit_lead.get("preferred_call_time")
            or lead.get("preferred_call_time")
            or saved_state.get("preferred_call_time")
        ),
        "lead_complete_before_turn": lead_complete_before_turn,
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
    if (
        classify_user_intent(message)
        in {"tashfeen_support", "tashfeen_consultation"}
        and not get_lead(user_id, platform)
    ):
        destination = final_state.get("destination_country")
        interest = (
            final_state.get("product_interest")
            if has_product_interest(final_state.get("product_interest"))
            else GENERAL_INQUIRY
        )
        classification = classify_lead(
            platform=platform,
            name=final_state.get("user_name"),
            phone=final_state.get("user_phone"),
            email=final_state.get("user_email"),
            company_name=final_state.get("company_name"),
            country=final_state.get("country"),
            destination_country=destination,
            product_interest=interest,
            use_case=final_state.get("use_case"),
            expected_usage=final_state.get("expected_usage"),
            budget_range=final_state.get("budget_range"),
            preferred_call_time=final_state.get("preferred_call_time"),
            additional_info=final_state.get("additional_info"),
            callback_requested=bool(final_state.get("callback_requested", False)),
            message_count=len(final_state.get("messages", [])),
        )
        try:
            upsert_lead(
                user_id=user_id,
                platform=platform,
                name=final_state.get("user_name"),
                phone=final_state.get("user_phone"),
                email=final_state.get("user_email"),
                company_name=final_state.get("company_name"),
                country=final_state.get("country"),
                destination_country=destination,
                product_interest=interest,
                use_case=final_state.get("use_case"),
                additional_info=final_state.get("additional_info"),
                expected_usage=final_state.get("expected_usage"),
                budget_range=final_state.get("budget_range"),
                preferred_call_time=final_state.get("preferred_call_time"),
                callback_requested=bool(final_state.get("callback_requested", False)),
                stage=classification["stage"],
                score=classification["score"],
                conversation_messages=final_state.get("messages", []),
            )
        except Exception:
            logger.exception("Could not create an initial Tashfeen inquiry record")
    update_lead_summary(user_id, platform, final_state.get("messages", []))
    return answer
