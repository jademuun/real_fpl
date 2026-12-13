"""Pure helpers for a Gemini generateContent call: no network, no DB.

Kept apart from the client (`real_fpl/llm.py`) so each piece can be tested on a
committed sample reply, and so the one rule that matters -- never trust model
output unchecked -- lives in plain, testable code.
"""

from __future__ import annotations

import json
from typing import Any

# The shape we ask for in --json mode. Gemini takes an OpenAPI-style schema
# (upper-case type names) and constrains its output to it.
PICK_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "pick": {"type": "STRING", "description": "opta_code of the chosen player"},
        "reason": {"type": "STRING", "description": "one or two sentences"},
    },
    "required": ["pick", "reason"],
}


class BadReply(ValueError):
    """The model's reply was not what we asked for."""


def build_payload(prompt: str, schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """The request body for POST .../models/{model}:generateContent.

    - `contents`: the conversation so far, a list of turns. Each turn has a
      `role` ("user" or "model") and `parts` (text pieces). One user turn is
      all a single-shot question needs; multi-turn chat would append turns.
    - `generationConfig`: knobs for the reply. With a schema we ask for JSON
      (`responseMimeType`) and give its shape (`responseSchema`), so the model
      is steered to parseable output instead of prose around a JSON blob.
    """
    payload: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if schema is not None:
        payload["generationConfig"] = {
            "responseMimeType": "application/json",
            "responseSchema": schema,
        }
    return payload


def extract_text(reply: dict[str, Any]) -> str:
    """The reply text: the first candidate's text parts joined.

    A reply can have no candidates (e.g. the prompt was blocked) or a candidate
    with no text (stopped early), so fail with a clear message, not a KeyError.
    """
    try:
        parts = reply["candidates"][0]["content"]["parts"]
        return "".join(p["text"] for p in parts if "text" in p)
    except (KeyError, IndexError, TypeError) as exc:
        reason = (reply.get("promptFeedback") or {}).get("blockReason")
        raise BadReply(f"reply has no text{f' (blocked: {reason})' if reason else ''}") from exc


def extract_usage(reply: dict[str, Any]) -> dict[str, int]:
    """Token counts from `usageMetadata`; a missing count is 0.

    Tokens are the unit the API bills and limits by (roughly 4 characters of
    English each). candidatesTokenCount can be absent when nothing was produced.
    """
    meta = reply.get("usageMetadata") or {}
    return {
        k: int(meta.get(k, 0))
        for k in ("promptTokenCount", "candidatesTokenCount", "totalTokenCount")
    }


def validate_pick(text: str, allowed: set[str]) -> dict[str, str]:
    """Parse the model's JSON and check the pick was on the shortlist we sent.

    Structured output makes bad JSON rare, not impossible, and the schema can't
    know which opta_codes were on offer: a model can return a well-formed pick
    it invented. So code checks both. Raises BadReply otherwise.
    """
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BadReply("reply is not valid JSON") from exc
    if not isinstance(obj, dict):
        raise BadReply("reply JSON is not an object")
    pick, reason = obj.get("pick"), obj.get("reason")
    if not isinstance(pick, str) or not isinstance(reason, str):
        raise BadReply("reply needs string fields 'pick' and 'reason'")
    if pick not in allowed:
        raise BadReply(f"pick {pick!r} is not one of the players offered")
    return {"pick": pick, "reason": reason}
