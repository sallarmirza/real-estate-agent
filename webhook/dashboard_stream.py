"""SSE stream that pushes live dashboard data to the browser.

Flow: Redis event → mark dirty → throttle loop recomputes → push to all tabs.
"""
from __future__ import annotations
import asyncio
import json
import os
import redis.asyncio as aioredis
from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from .dashboard_router import fetch_stats, fetch_leads, fetch_engagement
from .dashboard_events import CHANNEL, REDIS_URL
from schema.api_schema import LeadPlatform

router = APIRouter(prefix="/estate")

THROTTLE_SECONDS = 2
KEEPALIVE_SECONDS = 15


class DashboardHub:
    def __init__(self) -> None:
        self.clients: dict[asyncio.Queue, LeadPlatform | None] = {}
        self.dirty: bool = False

    def subscribe(self, platform: LeadPlatform | None) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        self.clients[q] = platform
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.clients.pop(q, None)

    def mark_dirty(self) -> None:
        self.dirty = True

    def push(self, payloads: dict[LeadPlatform | None, str]) -> None:
        for q, platform in self.clients.items():
            payload = payloads.get(platform)
            if payload is None:
                continue
            if q.full():
                q.get_nowait()
            q.put_nowait(payload)


hub = DashboardHub()
_tasks: list[asyncio.Task] = []


def _build_payload(platform: LeadPlatform | None = None) -> str:
    data = {
        "stats": fetch_stats(platform),
        "engagement": fetch_engagement(platform),
        "leads": fetch_leads(limit=20, platform=platform),
    }
    return json.dumps(jsonable_encoder(data))


async def _listen_redis() -> None:
    while True:
        r = aioredis.from_url(REDIS_URL, protocol=2)
        try:
            pubsub = r.pubsub()
            await pubsub.subscribe(CHANNEL)
            async for msg in pubsub.listen():
                if msg["type"] == "message":
                    hub.mark_dirty()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("dashboard listener error, retrying - error=%s", e)
            await asyncio.sleep(3)
        finally:
            await r.aclose()


async def _broadcast_loop() -> None:
    while True:
        await asyncio.sleep(THROTTLE_SECONDS)
        if not hub.dirty or not hub.clients:
            continue
        hub.dirty = False
        try:
            platforms = set(hub.clients.values())
            payloads = {}
            for platform in platforms:
                payloads[platform] = await run_in_threadpool(_build_payload, platform)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("dashboard recompute failed - error=%s", e)
            continue
        hub.push(payloads)


async def start_dashboard_stream() -> None:
    _tasks.append(asyncio.create_task(_listen_redis()))
    _tasks.append(asyncio.create_task(_broadcast_loop()))


async def stop_dashboard_stream() -> None:
    for t in _tasks:
        t.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()


@router.get("/dashboard/stream")
async def dashboard_stream(request: Request, platform: LeadPlatform | None = None):
    """SSE: pushes dashboard data, optionally scoped to a platform."""
    queue = hub.subscribe(platform)

    async def event_gen():
        try:
            payload = await run_in_threadpool(_build_payload, platform)
            yield f"data: {payload}\n\n"
            while True:
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=KEEPALIVE_SECONDS)
                    yield f"data: {payload}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            hub.unsubscribe(queue)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
