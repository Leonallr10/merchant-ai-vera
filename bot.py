"""
Vera Merchant AI Assistant — magicpin AI Challenge Bot
======================================================
Implements the 5-endpoint HTTP API as specified in challenge-testing-brief.md.

Run: uvicorn bot:app --host 0.0.0.0 --port 8080
"""

import os
import time
import uuid
from datetime import datetime
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from pydantic import BaseModel

from composer import compose_message, compose_reply
from conversation_handlers import ConversationManager

app = FastAPI(title="Vera Bot — magicpin AI Challenge")
START = time.time()

# In-memory stores
contexts: dict[tuple[str, str], dict] = {}  # (scope, context_id) -> {version, payload}
conversation_mgr = ConversationManager()


# --- Pydantic Models ---

class ContextPushBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


# --- Helpers ---

def get_context(scope: str, context_id: str) -> Optional[dict]:
    entry = contexts.get((scope, context_id))
    return entry["payload"] if entry else None


def get_category_for_merchant(merchant: dict) -> Optional[dict]:
    slug = merchant.get("category_slug")
    if slug:
        return get_context("category", slug)
    return None


def count_contexts() -> dict:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in contexts:
        if scope in counts:
            counts[scope] += 1
    return counts


# --- Endpoints ---

@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START),
        "contexts_loaded": count_contexts(),
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Vera Reborn",
        "team_members": ["Thava"],
        "model": os.getenv("LLM_MODEL", "gemini-2.0-flash"),
        "approach": "4-context LLM composer with auto-reply detection, intent routing, and trigger-specific prompt variants",
        "contact_email": "thava@example.com",
        "version": "1.0.0",
        "submitted_at": "2026-05-01T08:00:00Z",
    }


@app.post("/v1/context")
async def push_context(body: ContextPushBody):
    valid_scopes = {"category", "merchant", "customer", "trigger"}
    if body.scope not in valid_scopes:
        return {"accepted": False, "reason": "invalid_scope", "details": f"scope must be one of {valid_scopes}"}

    key = (body.scope, body.context_id)
    current = contexts.get(key)

    if current and current["version"] >= body.version:
        return {"accepted": False, "reason": "stale_version", "current_version": current["version"]}

    contexts[key] = {"version": body.version, "payload": body.payload}
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": datetime.utcnow().isoformat() + "Z",
    }


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []
    processed_merchants = set()

    for trg_id in body.available_triggers:
        trigger = get_context("trigger", trg_id)
        if not trigger:
            continue

        merchant_id = trigger.get("merchant_id")
        if not merchant_id:
            continue

        # One action per merchant per tick
        if merchant_id in processed_merchants:
            continue

        merchant = get_context("merchant", merchant_id)
        if not merchant:
            continue

        category = get_category_for_merchant(merchant)
        if not category:
            continue

        # Check if trigger has a customer scope
        customer = None
        customer_id = trigger.get("customer_id")
        if customer_id:
            customer = get_context("customer", customer_id)

        # Check suppression — don't re-send for same conversation
        conv_id = f"conv_{merchant_id}_{trg_id}"
        if conversation_mgr.has_active_conversation(conv_id):
            continue

        # Compose the message
        composed = await compose_message(category, merchant, trigger, customer)

        if not composed.get("body"):
            continue

        processed_merchants.add(merchant_id)

        # Determine template name based on trigger kind
        kind = trigger.get("kind", "generic")
        template_name = f"vera_{kind}_v1"

        identity = merchant.get("identity", {})
        merchant_name = identity.get("name", "Merchant")

        actions.append({
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": composed.get("send_as", "vera"),
            "trigger_id": trg_id,
            "template_name": template_name,
            "template_params": [merchant_name, kind.replace("_", " "), composed.get("body", "")[:50]],
            "body": composed["body"],
            "cta": composed.get("cta", "open_ended"),
            "suppression_key": composed.get("suppression_key", trigger.get("suppression_key", "")),
            "rationale": composed.get("rationale", ""),
        })

        # Record this message in conversation history
        conversation_mgr.start_conversation(conv_id, merchant_id, customer_id, trigger)
        conversation_mgr.add_turn(conv_id, "vera", composed["body"])

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv_id = body.conversation_id
    merchant_id = body.merchant_id
    merchant_msg = body.message

    # Get merchant context
    merchant = get_context("merchant", merchant_id) if merchant_id else {}
    if not merchant:
        merchant = {"identity": {"name": "Merchant", "languages": ["en"]}, "category_slug": "unknown"}

    # Record the incoming message
    conversation_mgr.add_turn(conv_id, body.from_role, merchant_msg)

    # Check for auto-reply pattern BEFORE calling LLM
    auto_reply_result = conversation_mgr.check_auto_reply(conv_id, merchant_msg)
    if auto_reply_result:
        return auto_reply_result

    # Check for hostile/opt-out signals
    hostile_result = conversation_mgr.check_hostile(merchant_msg)
    if hostile_result:
        conversation_mgr.end_conversation(conv_id)
        return hostile_result

    # Get conversation history for context
    history = conversation_mgr.get_history(conv_id)

    # Compose reply using LLM
    result = await compose_reply(history, merchant, merchant_msg)

    action = result.get("action", "send")

    if action == "send":
        reply_body = result.get("body", "")
        conversation_mgr.add_turn(conv_id, "vera", reply_body)
        return {
            "action": "send",
            "body": reply_body,
            "cta": result.get("cta", "open_ended"),
            "rationale": result.get("rationale", ""),
        }
    elif action == "wait":
        return {
            "action": "wait",
            "wait_seconds": result.get("wait_seconds", 1800),
            "rationale": result.get("rationale", ""),
        }
    elif action == "end":
        conversation_mgr.end_conversation(conv_id)
        response = {"action": "end", "rationale": result.get("rationale", "")}
        if result.get("body"):
            response["body"] = result["body"]
        return response
    else:
        return {
            "action": "send",
            "body": result.get("body", "Let me look into this."),
            "cta": "none",
            "rationale": "Unknown action type, defaulting to send",
        }


@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversation_mgr.clear()
    return {"status": "wiped"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
