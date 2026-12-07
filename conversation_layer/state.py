"""The shape of data that flows through the LangGraph graph.

Every node reads from and/or writes to this state. LangGraph's
PostgresSaver checkpointer (memory/short_term_memory.py) persists this
whole object between turns, keyed by thread_id -- that's what gives the
agent memory without us re-sending history by hand.

CRM fields mirror lead_intelligence/lead_schema.py. The extra conversational
qualification fields are retained in the CRM's existing notes field.
"""

from typing import Annotated, Optional

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # `add_messages` is a reducer: new messages returned by a node are
    # appended to this list rather than replacing it.
    messages: Annotated[list, add_messages]

    # Which channel this conversation is happening on.
    platform: str  # "whatsapp" | "messenger" | "web"

    # Stable identifier for the person: WhatsApp phone number, Messenger
    # PSID, or a generated web session id.
    user_id: str

    # Contact info, filled in over time by the save_lead_info tool.
    user_name: Optional[str]
    user_phone: Optional[str]
    user_email: Optional[str]

    # Property qualification info (see lead_intelligence/lead_scoring.py).
    property_type: Optional[str]
    city_or_area: Optional[str]
    property_size: Optional[str]
    buying_selling_requirement: Optional[str]
    purchase_purpose: Optional[str]
    customer_priorities: Optional[str]
    customer_concerns: Optional[str]
    rejected_recommendations: Optional[str]
    additional_requirements: Optional[str]
    lead_notes: Optional[str]
    contact_sharing_declined: bool
    callback_requested: bool
    budget_range: Optional[str]
    financing_method: Optional[str]
    purchase_timeline: Optional[str]
    preferred_call_time: Optional[str]
    site_visit_requested: bool

    # Lead intelligence, updated by save_lead_info.
    lead_stage: str   # see lead_intelligence/lead_scoring.py STAGE_* constants
    lead_score: int   # 0-100

    # Human handoff flag, set by the escalate_to_human tool.
    handoff_requested: bool
    handoff_reason: Optional[str]

    # Qualification fields requested in the previous assistant reply.
    pending_fields: list[str]
    # Source records retrieved for the current user turn.
    retrieval_context: Optional[str]

    # Prevents repeating the company introduction after the first reply.
    intro_sent: bool
