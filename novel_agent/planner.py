"""Chapter and story planning module."""

from __future__ import annotations

from typing import Any

from context_manager import format_context_for_prompt
from llm_client import call_llm, extract_json_from_text


def plan_chapter(context: dict[str, Any]) -> dict[str, Any]:
    """Generate a structured chapter plan from assembled context."""
    prompt = f"""
CHAPTER_PLAN_JSON

Use the context below to plan one chapter. Return only JSON with this shape:
{{
  "chapter_goal": "...",
  "characters": ["..."],
  "main_conflict": "...",
  "key_events": ["..."],
  "scenes": [
    {{
      "scene_id": 1,
      "location": "...",
      "characters": ["..."],
      "goal": "...",
      "conflict": "...",
      "required_event": "...",
      "mood": "..."
    }}
  ],
  "ending_hook": "...",
  "constraints": ["..."]
}}

Do not include full prior chapter prose.

Context:
{format_context_for_prompt(context)}
""".strip()
    response = call_llm(
        prompt,
        system_prompt="You are a concise chapter planner for a novel-writing agent.",
    )
    plan = extract_json_from_text(response)
    if not isinstance(plan, dict):
        raise ValueError("Chapter plan response must be a JSON object.")
    return plan
