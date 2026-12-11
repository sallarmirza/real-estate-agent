"""State persisted between NourDoc assistant conversation turns."""

from typing import Annotated, Optional

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    platform: str
    user_id: str

    user_name: Optional[str]
    user_phone: Optional[str]
    user_email: Optional[str]
    lead_notes: Optional[str]
    callback_requested: bool
    company_name: Optional[str]
    clinic_hospital_name: Optional[str]
    country: Optional[str]
    product_interest: Optional[str]
    use_case: Optional[str]
    expected_usage: Optional[str]
    budget_range: Optional[str]

    retrieval_context: Optional[str]
    intro_sent: bool
    handoff_requested: bool
    handoff_reason: Optional[str]
