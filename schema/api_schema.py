"""Request/response models for the FastAPI HTTP layer (web chat widget + admin routes)."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel


class LeadPlatform(str, Enum):
    WEB = "web"
    WHATSAPP = "whatsapp"
    MESSENGER = "messenger"


class ChatRequest(BaseModel):
    """Incoming message from the web chat widget."""
    message: str
    session_id: Optional[str] = None  # generated client-side, persists memory across page loads


class ChatResponse(BaseModel):
    answer: str
    session_id: str


class LeadOut(BaseModel):
    """One row of the /admin/leads report."""
    user_id: str
    platform: str
    name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    company_name: Optional[str] = None
    clinic_hospital_name: Optional[str] = None
    country: Optional[str] = None
    destination_country: Optional[str] = None
    product_interest: Optional[str] = None
    use_case: Optional[str] = None
    additional_info: Optional[str] = None
    notes: Optional[str] = None
    expected_usage: Optional[str] = None
    budget_range: Optional[str] = None
    preferred_call_time: Optional[str] = None
    callback_requested: bool = False
    stage: str
    score: int
    message_count: int
    handoff_requested: bool
    updated_at: datetime


class DashboardLeadOut(BaseModel):
    """Lead row returned by the live dashboard API."""
    user_id: str
    platform: LeadPlatform
    name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    company_name: Optional[str] = None
    clinic_hospital_name: Optional[str] = None
    country: Optional[str] = None
    destination_country: Optional[str] = None
    product_interest: Optional[str] = None
    use_case: Optional[str] = None
    additional_info: Optional[str] = None
    expected_usage: Optional[str] = None
    budget_range: Optional[str] = None
    preferred_call_time: Optional[str] = None
    stage: str
    score: int
    message_count: int
    handoff_requested: bool
    updated_at: datetime
    summary: Optional[str] = None


