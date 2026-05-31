"""Chapter and story planning module."""

from __future__ import annotations

from typing import Any

from context_manager import format_context_for_prompt
from llm_client import call_llm, extract_json_from_text


def plan_chapter(context: dict[str, Any]) -> dict[str, Any]:
    """Generate a structured chapter plan from assembled context."""
    prompt = f"""
CHAPTER_PLAN_JSON

固定任务说明：
你要根据小说上下文规划一个章节。
必须使用中文填写所有 JSON 字段值。
只返回 JSON，不要输出解释。
不要包含历史章节全文。

固定输出结构：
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

动态上下文：
{format_context_for_prompt(context)}
""".strip()
    response = call_llm(
        prompt,
        system_prompt="你是小说创作 Agent 的章节规划器。请始终用中文输出。",
    )
    plan = extract_json_from_text(response)
    if not isinstance(plan, dict):
        raise ValueError("Chapter plan response must be a JSON object.")
    return plan
