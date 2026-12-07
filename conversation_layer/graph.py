"""The LangGraph graph itself.

Shape (classic tool-calling loop, built explicitly with ToolNode instead
of a prebuilt helper, so it's easy to see/extend):

    START -> retrieve_context -> agent --(tool calls?)--> tools -> agent -> ... -> END
                                  \\--(no tool calls)----------------------------> END

- "retrieve_context": fetches matching RAG source records before each
                      substantive user turn.
- "agent"  : one ChatOpenAI call, bound to TOOLS, with a system prompt
             built fresh from current state (system_prompt.py).
- "tools"  : LangGraph's ToolNode. Executes whichever tool(s) the model
             asked for (search_knowledge_base / save_lead_info /
             escalate_to_human) and appends their results as
             ToolMessages, then loops back to "agent".

Memory:
- Short-term (this conversation's messages) is handled entirely by the
  SqliteSaver checkpointer -- we never manually resend history.
- Long-term (name/phone/email/lead stage) is loaded from the CRM store
  into the initial state in run_turn(), and written back to it by the
  save_lead_info / escalate_to_human tools as the conversation goes.
"""

import os
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from conversation_layer.state import AgentState
from conversation_layer.system_prompt import (
    build_system_prompt,
    ensure_first_reply_introduction,
    ensure_project_status_names,
    ensure_verified_property_areas,
    is_clear_off_topic_message,
    off_topic_redirect,
)
from conversation_layer.tools import TOOLS
from lead_intelligence.lead_scoring import classify_lead
from knowledge_base.company_data import get_property_type_areas
from knowledge_base.retriever import format_context, retrieve_documents
from memory.long_term_memory import (
    get_lead,
    increment_message_count,
    update_lead_summary,
    upsert_lead,
)
from memory.short_term_memory import build_thread_id, get_checkpointer

from langchain_openai import ChatOpenAI

_llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.2")),
).bind_tools(TOOLS, parallel_tool_calls=False)

_NON_SEARCH_REPLIES = {
    "hi", "hello", "hey", "yes", "yeah", "yep", "no", "no thanks",
    "no thank you", "ok", "okay", "thanks", "thank you", "bye",
}


def retrieve_turn_context(state: AgentState) -> dict:
    """Fetch RAG records before the model answers this user turn."""
    latest_user_message = next(
        (
            message for message in reversed(state["messages"])
            if getattr(message, "type", None) == "human"
        ),
        None,
    )
    user_text = getattr(latest_user_message, "content", "")
    if not isinstance(user_text, str) or not user_text.strip():
        return {"retrieval_context": ""}

    normalized_text = user_text.casefold().strip().rstrip(".!?؟")
    if (
        normalized_text in _NON_SEARCH_REPLIES
        or is_clear_off_topic_message(user_text)
    ):
        return {"retrieval_context": ""}

    query_parts = [user_text.strip()]
    for field in ("property_type", "city_or_area"):
        value = state.get(field)
        if value and str(value).casefold() not in user_text.casefold():
            query_parts.append(str(value))

    documents = retrieve_documents(" ".join(query_parts))
    return {"retrieval_context": format_context(documents)}


def call_model(state: AgentState) -> dict:
    """The 'agent' node: one LLM turn, grounded by a fresh system prompt."""
    latest_user_message = next(
        (
            message for message in reversed(state["messages"])
            if getattr(message, "type", None) == "human"
        ),
        None,
    )
    user_text = getattr(latest_user_message, "content", "")
    if isinstance(user_text, str) and is_clear_off_topic_message(user_text):
        answer = off_topic_redirect(user_text)
        if answer is not None:
            answer, intro_sent = ensure_first_reply_introduction(
                answer,
                state["messages"],
                state.get("intro_sent", False),
            )
            return {
                "messages": [AIMessage(content=answer)],
                "intro_sent": intro_sent,
            }

    system = SystemMessage(content=build_system_prompt(state))
    response = _llm.invoke([system] + state["messages"])
    if response.tool_calls:
        return {"messages": [response]}

    intro_sent = state.get("intro_sent", False)
    if isinstance(response.content, str):
        answer, intro_sent = ensure_first_reply_introduction(
            response.content,
            state["messages"],
            intro_sent,
        )
        if isinstance(user_text, str):
            answer = ensure_project_status_names(answer, user_text)
            answer = ensure_verified_property_areas(
                answer,
                user_text,
                state.get("property_type"),
                state.get("city_or_area"),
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
    graph.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: END},
    )
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=get_checkpointer())


# Compiled once per process; the checkpointer makes every .invoke() call
# below resume the right conversation as long as thread_id matches.
_compiled_graph = _build_graph()


def _capture_pending_answers(
    message: str,
    pending_fields: list[str],
    conversation_state: dict | None = None,
) -> dict[str, str]:
    text = message.strip()
    lower_text = text.lower()
    captured = {}
    if not text or "?" in text or "؟" in text or any(
        phrase in lower_text
        for phrase in (
            "how much", "what is", "tell me", "price", "payment", "installment",
            "kitna", "kitni", "qeemat", "kya hai", "ka rate",
        )
    ):
        return captured

    normalized_reply = re.sub(r"[^\w\s]", "", lower_text).strip()
    affirmative_replies = {
        "yes", "yeah", "yep", "sure", "okay", "ok", "haan", "han", "jee", "ji",
    }
    if (
        "city_or_area" in pending_fields
        and normalized_reply in affirmative_replies
        and conversation_state
        and conversation_state.get("property_type")
    ):
        previous_assistant_reply = next(
            (
                message.content
                for message in reversed(conversation_state.get("messages", []))
                if getattr(message, "type", None) == "ai"
                and isinstance(getattr(message, "content", None), str)
            ),
            "",
        )
        mentioned_areas = [
            area
            for area in get_property_type_areas(
                conversation_state["property_type"]
            )
            if area.casefold() in previous_assistant_reply.casefold()
        ]
        if len(mentioned_areas) == 1:
            captured["city_or_area"] = mentioned_areas[0]

    property_type = None
    if "property_type" in pending_fields:
        if any(term in lower_text for term in ("commercial", "office", "shop", "dukan")):
            property_type = "commercial"
        elif any(term in lower_text for term in ("plot", "land", "zameen")):
            property_type = "plot"
        elif any(term in lower_text for term in (
            "residential", "house", "home", "apartment", "flat", "ghar", "makaan",
        )):
            property_type = "residential"
        if property_type:
            captured["property_type"] = property_type

    if "city_or_area" in pending_fields and not any(
        term in lower_text
        for term in (
            "budget", "installment", "financing", "cash", "price", "payment",
            "qeemat", "kitna", "kitni",
        )
    ):
        location = text
        location = re.sub(
            r"^(?:i(?:'m| am)?\s+)?(?:looking|interested)\s+(?:for|in|at)\s+",
            "",
            location,
            flags=re.IGNORECASE,
        )
        location = re.sub(r"^(?:my\s+)?(?:city|area|location)\s+(?:is|:)\s*", "", location, flags=re.IGNORECASE)
        location = re.sub(
            r"\b(?:commercial|office|shop|dukan|plot|land|zameen|residential|house|home|apartment|flat|ghar|makaan|property)\b",
            "",
            location,
            flags=re.IGNORECASE,
        )
        location = re.sub(r"\b(?:chahiye|chahta|chahti|mein|me|ma)\b", " ", location, flags=re.IGNORECASE)
        location = re.sub(r"^\s*(?:a|an|the)\s+", "", location, flags=re.IGNORECASE)
        location = re.sub(r"^\s*(?:in|at|near|around)\s+", "", location, flags=re.IGNORECASE)
        location = location.strip(" ,.!?").strip()
        if location and len(location) <= 100 and not any(
            term in location.lower()
            for term in ("i want", "please", "hello", "thanks", "yes", "no", "okay", "sure")
        ):
            captured["city_or_area"] = location

    return captured


def _asked_property_fields(answer: str, state: dict) -> list[str]:
    lower_answer = answer.lower()
    questions = " ".join(
        re.split(r"[\n.!]+", question)[-1]
        for question in re.findall(r"[^?؟]*[?؟]", lower_answer)
    )
    if not questions:
        return []

    pending = []
    offered_type_count = sum(
        any(
            term in lower_answer
            for term in terms
        )
        for terms in (
            ("residential", "house", "apartment", "flat"),
            ("commercial", "office", "shop"),
            ("plot", "plots of land", "land"),
        )
    )
    asks_user_to_choose = any(
        phrase in lower_answer
        for phrase in (
            "do any of these options",
            "which of these options",
            "which option",
            "which one",
            "choose one",
            "in mein se",
            "in me se",
        )
    )
    if (
        not state.get("property_type")
        and offered_type_count > 1
        and asks_user_to_choose
    ):
        pending.append("property_type")

    if not state.get("property_type") and (
        any(term in questions for term in (
            "property type", "type of property", "type ki property",
            "kis qisam", "residential", "commercial", "plot",
        ))
        and any(term in questions for term in (
            "what", "which", "looking for", "interested", "kis", "konsi",
            "kon si", "kya", "dhoondh", "talash", "chahte", "chahiye",
        ))
        and "property_type" not in pending
    ):
        pending.append("property_type")
    asks_area_question = (
        any(term in questions for term in ("city", "area", "location", "where", "kahan"))
        and any(term in questions for term in (
            "what", "which", "where", "prefer", "looking", "kis", "konsi",
            "kon si", "kahan", "pasand", "dhoondh", "talash", "chahte", "chahiye",
        ))
    )
    asks_to_consider_single_area = (
        state.get("property_type")
        and any(
            area.casefold() in lower_answer
            for area in get_property_type_areas(state["property_type"])
        )
        and "consider" in questions
    )
    if (
        not state.get("city_or_area")
        and (asks_area_question or asks_to_consider_single_area)
        and "city_or_area" not in pending
    ):
        pending.append("city_or_area")
    return pending


def run_turn(message: str, platform: str, user_id: str) -> str:
    """Run one full turn of the conversation and return the assistant's reply.

    This is the single function every channel (WhatsApp, Messenger, web
    chat) calls. It:
      1. loads this person's known lead info from long-term memory,
      2. lets LangGraph replay short-term (conversation) memory automatically,
      3. retrieves matching knowledge-base records for the new user turn,
      4. runs the agent -> tools -> agent loop until there's a final answer,
      5. returns just the text reply.
    """
    thread_id = build_thread_id(platform, user_id)
    lead = get_lead(user_id, platform) or {}
    config = {"configurable": {"thread_id": thread_id}}
    checkpoint = _compiled_graph.get_state(config)
    saved_state = checkpoint.values if checkpoint else {}
    pending_fields = saved_state.get("pending_fields", [])
    capture_state = dict(saved_state)
    capture_state["property_type"] = (
        lead.get("property_type") or saved_state.get("property_type")
    )
    captured_fields = _capture_pending_answers(
        message,
        pending_fields,
        capture_state,
    )
    remaining_pending_fields = [
        field for field in pending_fields if field not in captured_fields
    ]
    increment_message_count(user_id, platform)

    input_state = {
        "messages": [HumanMessage(content=message)],
        "platform": platform,
        "user_id": user_id,
        "user_name": lead.get("name") or saved_state.get("user_name"),
        "user_phone": lead.get("phone") or saved_state.get("user_phone"),
        "user_email": lead.get("email") or saved_state.get("user_email"),
        "property_type": (
            captured_fields.get("property_type")
            or lead.get("property_type")
            or saved_state.get("property_type")
        ),
        "city_or_area": (
            captured_fields.get("city_or_area")
            or lead.get("city_or_area")
            or saved_state.get("city_or_area")
        ),
        "property_size": saved_state.get("property_size"),
        "buying_selling_requirement": saved_state.get("buying_selling_requirement"),
        "purchase_purpose": saved_state.get("purchase_purpose"),
        "customer_priorities": saved_state.get("customer_priorities"),
        "customer_concerns": saved_state.get("customer_concerns"),
        "rejected_recommendations": saved_state.get("rejected_recommendations"),
        "additional_requirements": saved_state.get("additional_requirements"),
        "lead_notes": lead.get("notes") or saved_state.get("lead_notes"),
        "contact_sharing_declined": bool(
            saved_state.get("contact_sharing_declined", False)
        ),
        "budget_range": lead.get("budget_range") or saved_state.get("budget_range"),
        "financing_method": lead.get("financing_method") or saved_state.get("financing_method"),
        "purchase_timeline": lead.get("purchase_timeline") or saved_state.get("purchase_timeline"),
        "preferred_call_time": lead.get("preferred_call_time") or saved_state.get("preferred_call_time"),
        "site_visit_requested": bool(
            lead.get("site_visit_requested", saved_state.get("site_visit_requested", False))
        ),
        "lead_stage": lead.get("stage") or saved_state.get("lead_stage", "new"),
        "lead_score": lead.get("score") if lead.get("score") is not None else saved_state.get("lead_score", 0),
        "handoff_requested": bool(
            lead.get("handoff_requested", saved_state.get("handoff_requested", False))
        ),
        "handoff_reason": lead.get("handoff_reason") or saved_state.get("handoff_reason"),
        "pending_fields": remaining_pending_fields,
        "intro_sent": bool(saved_state.get("intro_sent", False)),
    }

    result = _compiled_graph.invoke(input_state, config=config)
    final_message = result["messages"][-1]
    final_state = _compiled_graph.get_state(config).values
    answer = final_message.content
    if not isinstance(answer, str):
        answer = str(answer)
    next_pending_fields = _asked_property_fields(answer, final_state)
    _compiled_graph.update_state(config, {"pending_fields": next_pending_fields})

    if captured_fields:
        lead_values = {
            "name": lead.get("name"),
            "phone": lead.get("phone"),
            "email": lead.get("email"),
            "property_type": final_state.get("property_type"),
            "city_or_area": final_state.get("city_or_area"),
            "budget_range": final_state.get("budget_range"),
            "financing_method": final_state.get("financing_method"),
            "purchase_timeline": final_state.get("purchase_timeline"),
            "preferred_call_time": final_state.get("preferred_call_time"),
            "site_visit_requested": final_state.get("site_visit_requested", False),
        }
        classification = classify_lead(platform=platform, **lead_values)
        upsert_lead(
            user_id=user_id,
            platform=platform,
            stage=classification["stage"],
            score=classification["score"],
            notes=final_state.get("lead_notes"),
            property_type=captured_fields.get("property_type"),
            city_or_area=captured_fields.get("city_or_area"),
            conversation_messages=final_state.get("messages", []),
        )
    update_lead_summary(user_id, platform, final_state.get("messages", []))
    return answer
