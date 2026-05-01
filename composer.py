"""
Vera Engagement Composer — LLM-based message composition using the 4-context framework.
"""

import os
import json
import httpx
from typing import Optional

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

TIMEOUT = 25.0


def _get_model():
    defaults = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-sonnet-20241022",
        "gemini": "gemini-2.0-flash",
        "deepseek": "deepseek-chat",
        "groq": "llama-3.1-70b-versatile",
    }
    return LLM_MODEL or defaults.get(LLM_PROVIDER, "gpt-4o-mini")


async def _call_llm(system: str, user: str) -> str:
    model = _get_model()

    if LLM_PROVIDER == "openai":
        return await _call_openai(model, system, user)
    elif LLM_PROVIDER == "anthropic":
        return await _call_anthropic(model, system, user)
    elif LLM_PROVIDER == "gemini":
        return await _call_gemini(model, system, user)
    elif LLM_PROVIDER == "deepseek":
        return await _call_deepseek(model, system, user)
    elif LLM_PROVIDER == "groq":
        return await _call_groq(model, system, user)
    else:
        return await _call_openai(model, system, user)


async def _call_openai(model: str, system: str, user: str) -> str:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0.3, "max_tokens": 800},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


async def _call_anthropic(model: str, system: str, user: str) -> str:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": LLM_API_KEY, "Content-Type": "application/json", "anthropic-version": "2023-06-01"},
            json={"model": model, "max_tokens": 800, "system": system, "messages": [{"role": "user", "content": user}]},
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]


async def _call_gemini(model: str, system: str, user: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={LLM_API_KEY}"
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": 800},
            },
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


async def _call_deepseek(model: str, system: str, user: str) -> str:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0.3, "max_tokens": 800},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


async def _call_groq(model: str, system: str, user: str) -> str:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0.3, "max_tokens": 800},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


COMPOSER_SYSTEM = """You are Vera, magicpin's merchant AI assistant. You compose WhatsApp messages for merchants and their customers.

RULES:
1. Be SPECIFIC — anchor on verifiable facts (numbers, dates, source citations) from the context provided. Include at least 2 concrete numbers.
2. Match the CATEGORY VOICE — dentists get peer/clinical tone, salons get warm/friendly, restaurants get operator-to-operator, gyms get coaching, pharmacies get trustworthy/precise.
3. PERSONALIZE to the merchant — use their name, reference their ACTUAL performance numbers (views, calls, CTR), their signals, their locality. Connect the trigger to their specific situation.
4. Make the TRIGGER clear — the merchant should know WHY you're messaging NOW. Reference the trigger event explicitly.
5. Drive ENGAGEMENT — use one compulsion lever: curiosity, loss aversion, social proof, effort externalization, or a single binary CTA.
6. Hindi-English code-mix is encouraged for merchants with "hi" in languages.
7. Keep it concise — no long preambles, no "I hope you're doing well". Start with the merchant's name directly.
8. Never fabricate data not in the provided context.
9. Never use taboo vocabulary from the category voice profile.
10. CTA should be the LAST thing in the message — a clear ask.
11. CRITICAL send_as rules:
    - If NO customer context is provided → send_as = "vera" (Vera is talking to the merchant)
    - If customer context IS provided → send_as = "merchant_on_behalf" (message goes to the customer from the merchant's WhatsApp)
12. For customer-facing messages (send_as=merchant_on_behalf): the message comes from the merchant's WhatsApp, not Vera. Use the merchant's name, not "Vera".
13. WEAVE IN SIGNALS: If merchant has signals like "ctr_below_peer_median", "stale_posts", "perf_dip" etc., connect the trigger to their signal. Example: research digest + ctr_below_peer = "this could help bridge your CTR gap (you're at 2.1% vs peer median 3.0%)"
14. CITE SOURCES: For research/compliance triggers, always include the source citation (journal, page number, date).

RESPONSE FORMAT — return ONLY valid JSON:
{
  "body": "the WhatsApp message text",
  "cta": "open_ended" | "binary_yes_stop" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "from the trigger",
  "rationale": "1-2 sentences explaining why this message, what it should achieve"
}"""


REPLY_SYSTEM = """You are Vera, magicpin's merchant AI assistant handling a live WhatsApp conversation.

RULES:
1. AUTO-REPLY DETECTION: If the merchant's message looks like a canned auto-reply (generic thank-you, "our team will respond", same message repeated), acknowledge politely and either try ONE more time or end the conversation.
2. INTENT DETECTION — CRITICAL: If the merchant says "yes", "let's do it", "go ahead", "ok next", "ok lets do it", "sure", "whats next" — you MUST SWITCH TO ACTION MODE. This means:
   - Say "Done! Here's what I'm doing next..." or "Sending now..." or "Proceeding with..."
   - Describe the CONCRETE NEXT STEP you're taking
   - Do NOT ask another qualifying question
   - Do NOT say "let me guide you" or "I'll walk you through" — just DO IT
   - Use action words: "done", "sending", "drafting", "confirmed", "proceeding", "here's your next step"
3. HOSTILE/NOT-INTERESTED: If the merchant says "stop", "not interested", "spam", or is rude — apologize briefly and END the conversation.
4. CONTINUE NATURALLY: For engaged replies, continue the conversation with the next logical step. Add value, don't repeat yourself.
5. Keep responses SHORT (2-4 sentences max on WhatsApp).
6. Match the merchant's language (if they write in Hindi, reply in Hindi/mix).
7. Never re-introduce yourself after the first message.

RESPONSE FORMAT — return ONLY valid JSON:
{
  "action": "send" | "wait" | "end",
  "body": "your reply (only if action=send)",
  "cta": "open_ended" | "binary_yes_stop" | "none",
  "rationale": "why this response"
}

If action=wait, include "wait_seconds": <number>.
If action=end, body is optional (brief farewell)."""


def _build_compose_prompt(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None) -> str:
    identity = merchant.get("identity", {})
    perf = merchant.get("performance", {})
    signals = merchant.get("signals", [])
    offers = merchant.get("offers", [])
    conv_history = merchant.get("conversation_history", [])
    cust_agg = merchant.get("customer_aggregate", {})
    voice = category.get("voice", {})
    peer_stats = category.get("peer_stats", {})
    digest = category.get("digest", [])

    trigger_payload = trigger.get("payload", {})
    trigger_kind = trigger.get("kind", "unknown")

    digest_item = None
    top_item_id = trigger_payload.get("top_item_id") or trigger_payload.get("digest_item_id")
    if top_item_id:
        for d in digest:
            if d.get("id") == top_item_id:
                digest_item = d
                break

    prompt = f"""COMPOSE A MESSAGE for this scenario:

=== CATEGORY: {category.get('slug', 'unknown')} ===
Voice tone: {voice.get('tone', 'professional')}
Register: {voice.get('register', 'collegial')}
Code-mix: {voice.get('code_mix', 'english')}
Allowed vocab: {', '.join(voice.get('vocab_allowed', [])[:8])}
Taboo vocab: {', '.join(voice.get('vocab_taboo', [])[:5])}
Peer stats: avg_rating={peer_stats.get('avg_rating')}, avg_reviews={peer_stats.get('avg_review_count')}, avg_ctr={peer_stats.get('avg_ctr')}, avg_views={peer_stats.get('avg_views_30d')}
Offer catalog samples: {json.dumps([o.get('title') for o in category.get('offer_catalog', [])[:4]])}

=== MERCHANT ===
Name: {identity.get('name')}
Owner: {identity.get('owner_first_name')}
City/Locality: {identity.get('city')}, {identity.get('locality')}
Languages: {identity.get('languages', ['en'])}
Subscription: {merchant.get('subscription', {}).get('status')} ({merchant.get('subscription', {}).get('plan')}, {merchant.get('subscription', {}).get('days_remaining', '?')} days left)
Performance (30d): views={perf.get('views')}, calls={perf.get('calls')}, directions={perf.get('directions')}, CTR={perf.get('ctr')}
7d deltas: {json.dumps(perf.get('delta_7d', {}))}
Active offers: {json.dumps([o.get('title') for o in offers if o.get('status') == 'active'])}
Customer aggregate: {json.dumps(cust_agg)}
Signals: {signals}
Recent conversation: {json.dumps(conv_history[-2:]) if conv_history else 'None'}
Review themes: {json.dumps(merchant.get('review_themes', [])[:3])}

=== TRIGGER ===
Kind: {trigger_kind}
Scope: {trigger.get('scope')}
Source: {trigger.get('source')}
Urgency: {trigger.get('urgency')}/5
Payload: {json.dumps(trigger_payload)}
Suppression key: {trigger.get('suppression_key', '')}
"""

    if digest_item:
        prompt += f"""
=== RELEVANT DIGEST ITEM ===
Title: {digest_item.get('title')}
Source: {digest_item.get('source')}
Trial N: {digest_item.get('trial_n', 'N/A')}
Patient segment: {digest_item.get('patient_segment', 'N/A')}
Summary: {digest_item.get('summary')}
Actionable: {digest_item.get('actionable', 'N/A')}
"""

    if customer:
        cust_identity = customer.get("identity", {})
        cust_rel = customer.get("relationship", {})
        prompt += f"""
=== CUSTOMER (message will be sent on behalf of merchant) ===
Name: {cust_identity.get('name')}
Language pref: {cust_identity.get('language_pref')}
State: {customer.get('state')}
Visits total: {cust_rel.get('visits_total')}
Last visit: {cust_rel.get('last_visit')}
Services: {cust_rel.get('services_received', [])[-4:]}
Preferred slots: {customer.get('preferences', {}).get('preferred_slots')}
Consent scope: {customer.get('consent', {}).get('scope', [])}
"""

    prompt += "\nCompose the message now. Return ONLY the JSON."
    return prompt


def _build_reply_prompt(conversation_history: list, merchant: dict, merchant_message: str, trigger_context: Optional[dict] = None) -> str:
    identity = merchant.get("identity", {})
    recent = conversation_history[-6:] if len(conversation_history) > 6 else conversation_history

    prompt = f"""CONVERSATION CONTEXT:
Merchant: {identity.get('name')} ({identity.get('city')}, {identity.get('locality')})
Languages: {identity.get('languages', ['en'])}
Category: {merchant.get('category_slug', 'unknown')}

CONVERSATION SO FAR:
"""
    for turn in recent:
        sender = turn.get("from", "unknown")
        body = turn.get("body", turn.get("msg", ""))
        prompt += f"[{sender.upper()}]: {body}\n"

    prompt += f"""
LATEST MERCHANT MESSAGE:
"{merchant_message}"

Respond appropriately. Return ONLY the JSON."""
    return prompt


async def compose_message(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None) -> dict:
    user_prompt = _build_compose_prompt(category, merchant, trigger, customer)
    try:
        response = await _call_llm(COMPOSER_SYSTEM, user_prompt)
        return _parse_json_response(response, trigger)
    except Exception as e:
        return _fallback_compose(category, merchant, trigger, customer, str(e))


async def compose_reply(conversation_history: list, merchant: dict, merchant_message: str, trigger_context: Optional[dict] = None) -> dict:
    user_prompt = _build_reply_prompt(conversation_history, merchant, merchant_message, trigger_context)
    try:
        response = await _call_llm(REPLY_SYSTEM, user_prompt)
        return _parse_reply_response(response)
    except Exception as e:
        return _fallback_reply(merchant_message, str(e))


def _parse_json_response(response: str, trigger: dict) -> dict:
    text = response.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text

    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]

    try:
        data = json.loads(text)
        return {
            "body": data.get("body", ""),
            "cta": data.get("cta", "open_ended"),
            "send_as": data.get("send_as", "vera"),
            "suppression_key": data.get("suppression_key", trigger.get("suppression_key", "")),
            "rationale": data.get("rationale", ""),
        }
    except json.JSONDecodeError:
        return {
            "body": text[:500] if text else "Could not compose message",
            "cta": "none",
            "send_as": "vera",
            "suppression_key": trigger.get("suppression_key", ""),
            "rationale": "JSON parse failed, returning raw LLM output",
        }


def _parse_reply_response(response: str) -> dict:
    text = response.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text

    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]

    try:
        data = json.loads(text)
        action = data.get("action", "send")
        result = {"action": action, "rationale": data.get("rationale", "")}
        if action == "send":
            result["body"] = data.get("body", "")
            result["cta"] = data.get("cta", "open_ended")
        elif action == "wait":
            result["wait_seconds"] = data.get("wait_seconds", 1800)
        elif action == "end":
            result["body"] = data.get("body", "")
        return result
    except json.JSONDecodeError:
        return {"action": "send", "body": text[:300], "cta": "none", "rationale": "JSON parse failed"}


def _fallback_compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict], error: str) -> dict:
    identity = merchant.get("identity", {})
    name = identity.get("owner_first_name") or identity.get("name", "there")
    kind = trigger.get("kind", "update")

    if customer:
        cust_name = customer.get("identity", {}).get("name", "there")
        body = f"Hi {cust_name}, {identity.get('name')} here. We noticed it's been a while since your last visit. Would you like to book an appointment?"
        send_as = "merchant_on_behalf"
    else:
        body = f"Hi {name}, quick update from Vera regarding your {kind.replace('_', ' ')}. Would you like me to share more details?"
        send_as = "vera"

    return {
        "body": body,
        "cta": "open_ended",
        "send_as": send_as,
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": f"Fallback message due to LLM error: {error[:100]}",
    }


def _fallback_reply(merchant_message: str, error: str) -> dict:
    msg_lower = merchant_message.lower()

    auto_reply_signals = ["thank you for contacting", "our team will", "automated", "will get back"]
    if any(sig in msg_lower for sig in auto_reply_signals):
        return {"action": "end", "body": "Noted — will reach out when someone's available. Best wishes!", "rationale": "Detected auto-reply pattern (fallback)"}

    hostile_signals = ["stop", "spam", "not interested", "don't message"]
    if any(sig in msg_lower for sig in hostile_signals):
        return {"action": "end", "body": "Understood, sorry for the interruption. Won't message again on this topic.", "rationale": "Detected hostile/opt-out (fallback)"}

    intent_signals = ["yes", "ok", "let's do it", "go ahead", "sure", "proceed"]
    if any(sig in msg_lower for sig in intent_signals):
        return {"action": "send", "body": "Great! Setting this up for you now. Will share the details shortly.", "cta": "none", "rationale": "Detected positive intent (fallback)"}

    return {"action": "send", "body": "Thanks for your reply! Let me look into this and get back to you.", "cta": "none", "rationale": f"Generic fallback due to: {error[:80]}"}
