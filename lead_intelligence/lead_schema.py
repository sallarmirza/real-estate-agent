"""Pydantic model for a Tashfeen immigration inquiry."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class Lead(BaseModel):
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
    expected_usage: Optional[str] = None
    budget_range: Optional[str] = None
    preferred_call_time: Optional[str] = None
    callback_requested: bool = False
    notes: Optional[str] = None
    summary: Optional[str] = None
    stage: str = "new"
    score: int = 0
    message_count: int = 0
    handoff_requested: bool = False
    handoff_reason: Optional[str] = None
    created_at: datetime
    updated_at: datetime
