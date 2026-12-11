"""Dashboard API endpoints consumed by the leadhive-ai-web frontend."""
from __future__ import annotations

import os

import httpx
from fastapi import APIRouter, Query
from psycopg.rows import dict_row

from memory.long_term_memory import _get_pool, mask_phone_numbers
from app.settings import MESSENGER_PAGE_ACCESS_TOKEN, WHATSAPP_TOKEN, WHATSAPP_PHONE_NUMBER_ID
from schema.api_schema import DashboardLeadOut, LeadPlatform

router = APIRouter(prefix="/estate")


def fetch_stats(platform: LeadPlatform | None = None) -> dict:
    pool = _get_pool()
    lead_platform_filter = " AND platform = %s" if platform else ""
    activity_platform_filter = " WHERE platform = %s" if platform else ""
    params = (platform.value,) * 5 if platform else ()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(f"""
                SELECT
                    (SELECT COUNT(*)
                     FROM leads
                     WHERE NULLIF(TRIM(name), '') IS NOT NULL
                       AND (
                         NULLIF(TRIM(phone), '') IS NOT NULL
                         OR NULLIF(TRIM(email), '') IS NOT NULL
                       )
                       AND product_interest IS NOT NULL
                       {lead_platform_filter}) AS total_leads,
                    (SELECT COUNT(*) FROM user_activity
                     {activity_platform_filter}) AS engaged_users,
                    (SELECT COUNT(*)
                     FROM leads
                     WHERE stage IN ('engaged', 'qualified', 'qualified_ready_for_call')
                       AND NULLIF(TRIM(name), '') IS NOT NULL
                       AND (
                         NULLIF(TRIM(phone), '') IS NOT NULL
                         OR NULLIF(TRIM(email), '') IS NOT NULL
                       )
                       AND product_interest IS NOT NULL
                       {lead_platform_filter}) AS qualified_leads,
                    (SELECT COUNT(*)
                     FROM leads
                     WHERE handoff_requested = TRUE
                       AND NULLIF(TRIM(name), '') IS NOT NULL
                       AND (
                         NULLIF(TRIM(phone), '') IS NOT NULL
                         OR NULLIF(TRIM(email), '') IS NOT NULL
                       )
                       AND product_interest IS NOT NULL
                       {lead_platform_filter}) AS handoff_requested,
                    (SELECT COALESCE(SUM(message_count), 0) FROM user_activity
                     {activity_platform_filter}) AS total_messages
            """, params)
            row = cur.fetchone()
    return dict(row)


def fetch_leads(limit: int = 20, platform: LeadPlatform | None = None) -> list:
    pool = _get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            filters = [
                "("
                "NULLIF(TRIM(product_interest), '') IS NOT NULL "
                "OR NULLIF(TRIM(company_name), '') IS NOT NULL "
                "OR NULLIF(TRIM(clinic_hospital_name), '') IS NOT NULL "
                "OR NULLIF(TRIM(expected_usage), '') IS NOT NULL "
                "OR NULLIF(TRIM(budget_range), '') IS NOT NULL"
                ")",
            ]
            params = []
            if platform is not None:
                filters.append("platform = %s")
                params.append(platform.value)
            params.append(limit)
            cur.execute(
                f"""
                SELECT user_id, platform, name, phone, email,
                       company_name, country, product_interest, use_case,
                       clinic_hospital_name, expected_usage, budget_range,
                       preferred_call_time, stage, score, message_count,
                       handoff_requested, updated_at, summary
                FROM leads
                WHERE {" AND ".join(filters)}
                ORDER BY updated_at DESC
                LIMIT %s
                """,
                params,
            )
            rows = cur.fetchall()

    result = []
    for row in rows:
        r = dict(row)
        if r.get("summary"):
            r["summary"] = mask_phone_numbers(r["summary"])
        if r.get("updated_at") is not None:
            r["updated_at"] = r["updated_at"].isoformat()
        result.append(r)
    return result


def fetch_engagement(platform: LeadPlatform | None = None) -> dict:
    pool = _get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            platform_filter = "WHERE activity.platform = %s" if platform else ""
            params = (platform.value,) if platform else ()
            cur.execute(f"""
                SELECT activity.user_id, activity.platform, activity.message_count,
                       (leads.stage IN ('engaged', 'qualified', 'qualified_ready_for_call')) AS is_qualified
                FROM user_activity AS activity
                LEFT JOIN leads
                  ON leads.user_id = activity.user_id
                 AND leads.platform = activity.platform
                 AND NULLIF(TRIM(leads.name), '') IS NOT NULL
                 AND (
                   NULLIF(TRIM(leads.phone), '') IS NOT NULL
                   OR NULLIF(TRIM(leads.email), '') IS NOT NULL
                 )
                 AND leads.product_interest IS NOT NULL
                {platform_filter}
                ORDER BY activity.message_count DESC
            """, params)
            rows = cur.fetchall()

    if not rows:
        return {"total_users": 0, "buckets": []}

    threshold = rows[0]["message_count"] or 0
    total_users = len(rows)

    buckets = [
        {"label": "Complete Engagement (>75%)",   "users": 0, "qualified": 0},
        {"label": "Good Engagement (50-75%)",      "users": 0, "qualified": 0},
        {"label": "Moderate Engagement (25-50%)",  "users": 0, "qualified": 0},
        {"label": "Low Engagement (<25%)",         "users": 0, "qualified": 0},
    ]

    for row in rows:
        pct = (row["message_count"] / threshold * 100) if threshold > 0 else 0
        is_q = bool(row["is_qualified"])

        if pct > 75:
            b = buckets[0]
        elif pct >= 50:
            b = buckets[1]
        elif pct >= 25:
            b = buckets[2]
        else:
            b = buckets[3]

        b["users"] += 1
        if is_q:
            b["qualified"] += 1

    for b in buckets:
        b["percentage"] = round((b["users"] / total_users * 100), 2) if total_users > 0 else 0.0

    return {"total_users": total_users, "buckets": buckets}


@router.get("/stats")
def get_stats():
    return fetch_stats()


@router.get("/stats/{platform}")
def get_platform_stats(platform: LeadPlatform):
    return fetch_stats(platform)


@router.get("/leads", response_model=list[DashboardLeadOut])
def get_leads(
    limit: int = Query(default=20, ge=1, le=200),
    platform: LeadPlatform | None = None,
):
    return fetch_leads(limit, platform)


@router.get("/leads/{platform}", response_model=list[DashboardLeadOut])
def get_platform_leads(
    platform: LeadPlatform,
    limit: int = Query(default=20, ge=1, le=200),
):
    return fetch_leads(limit, platform)


@router.get("/engagement")
def get_engagement():
    return fetch_engagement()


@router.get("/engagement/{platform}")
def get_platform_engagement(platform: LeadPlatform):
    return fetch_engagement(platform)


@router.get("/page-info")
def get_page_info():
    """Check Facebook and WhatsApp connection status."""
    result = {}

    # Facebook
    if MESSENGER_PAGE_ACCESS_TOKEN:
        try:
            resp = httpx.get(
                "https://graph.facebook.com/v23.0/me",
                params={"fields": "id,name,link", "access_token": MESSENGER_PAGE_ACCESS_TOKEN},
                timeout=5,
            )
            data = resp.json()
            if "error" in data:
                result["facebook"] = {"connected": False, "reason": data["error"].get("message", "Token error")}
            else:
                result["facebook"] = {
                    "connected": True,
                    "page_id":   data.get("id"),
                    "page_name": data.get("name"),
                    "page_link": data.get("link"),
                }
        except Exception as e:
            result["facebook"] = {"connected": False, "reason": str(e)}
    else:
        result["facebook"] = {"connected": False, "reason": "PAGE_ACCESS_TOKEN not set"}

    # WhatsApp
    if WHATSAPP_TOKEN and WHATSAPP_PHONE_NUMBER_ID:
        try:
            resp = httpx.get(
                f"https://graph.facebook.com/v23.0/{WHATSAPP_PHONE_NUMBER_ID}",
                params={"fields": "display_phone_number,verified_name"},
                headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"},
                timeout=5,
            )
            data = resp.json()
            if "error" in data:
                result["whatsapp"] = {"connected": False, "reason": data["error"].get("message", "Token error")}
            else:
                result["whatsapp"] = {
                    "connected": True,
                    "number":    data.get("display_phone_number"),
                    "name":      data.get("verified_name"),
                }
        except Exception as e:
            result["whatsapp"] = {"connected": False, "reason": str(e)}
    else:
        result["whatsapp"] = {"connected": False, "reason": "WHATSAPP_TOKEN or WHATSAPP_PHONE_NUMBER_ID not set"}

    return result
