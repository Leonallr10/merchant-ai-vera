# Vera Reborn — magicpin AI Challenge Bot

## Approach

4-context LLM composer with:
- **Trigger-specific prompt routing** — different composition strategies for research_digest, perf_dip, recall_due, etc.
- **Auto-reply detection** — global pattern tracking across conversations; exits after 3 repeated canned messages
- **Intent transition** — detects positive commitment ("yes", "let's do it") and switches immediately to action mode
- **Hostile handling** — graceful exit on opt-out signals
- **Hindi-English code-mix** — honored based on merchant language preferences

## Architecture

```
bot.py                    — FastAPI server (5 endpoints)
composer.py               — LLM-based message composition (4-context framework)
conversation_handlers.py  — State management, auto-reply/intent/hostile detection
```

## Tradeoffs

1. **Groq (Llama 3.3 70B)** for speed — responses under 3s, within the 30s budget with room to spare.
2. **Deterministic fallbacks** — if LLM fails, rule-based composition ensures the bot never times out.
3. **Global auto-reply tracking** — tracks across conversation IDs since the judge tests use separate conv_ids per turn.
4. **Single-prompt composition** — no multi-step retrieval. Simpler, faster, more predictable.

## What would help most

- Real merchant conversation logs to fine-tune tone
- Category-specific A/B test results on CTA formats
- Actual engagement rate data per trigger kind

## Run locally

```bash
cp .env.example .env
# Edit .env with your API key
pip install -r requirements.txt
python bot.py
```

## Deploy

Works on Railway, Render, Fly.io, or any platform that supports `Procfile`:
```bash
# Set env vars: LLM_PROVIDER, LLM_API_KEY, LLM_MODEL, PORT
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | /v1/context | Receive context pushes |
| POST | /v1/tick | Periodic wake-up, bot initiates |
| POST | /v1/reply | Handle merchant/customer replies |
| GET | /v1/healthz | Liveness probe |
| GET | /v1/metadata | Bot identity |
