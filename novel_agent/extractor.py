"""Fact extraction module for updating graph memory."""

from __future__ import annotations

import json
from typing import Any

from graph_memory import (
    add_event,
    add_knowledge,
    add_location,
    add_plot_thread,
    add_relation,
    load_graph,
    mark_plot_thread_resolved,
    save_graph,
    update_character_location,
)
from llm_client import call_llm, extract_json_from_text
from schemas import Event, Location, PlotThread


EMPTY_FACTS = {
    "new_events": [],
    "character_updates": [],
    "location_updates": [],
    "plot_threads": [],
}


def extract_facts_from_chapter(
    chapter_content: str, chapter_number: int
) -> dict[str, list[dict[str, Any]]]:
    """Extract structured story facts from chapter prose."""
    prompt = f"""
FACT_EXTRACTION_JSON

Extract only durable story facts from this chapter. Do not copy large prose
passages. Return standard JSON with this exact top-level shape:
{{
  "new_events": [
    {{
      "name": "事件名称",
      "chapter": {chapter_number},
      "time": "故事内时间",
      "location": "地点",
      "participants": ["人物A", "人物B"],
      "summary": "事件摘要",
      "result": "事件结果"
    }}
  ],
  "character_updates": [
    {{
      "name": "人物名",
      "current_location": "当前地点",
      "new_knowledge": ["新知道的信息"],
      "injury": "伤势或状态",
      "goal_change": "目标变化"
    }}
  ],
  "location_updates": [
    {{
      "name": "地点名",
      "status": "地点状态变化"
    }}
  ],
  "plot_threads": [
    {{
      "name": "伏笔或支线名",
      "status": "introduced/progressed/resolved",
      "description": "说明"
    }}
  ]
}}

Chapter number: {chapter_number}

Chapter content:
{chapter_content}
""".strip()
    response = call_llm(
        prompt,
        system_prompt="You extract compact novel continuity facts as JSON.",
    )
    try:
        parsed = extract_json_from_text(response)
    except (json.JSONDecodeError, ValueError, TypeError):
        return _empty_facts()

    if not isinstance(parsed, dict):
        return _empty_facts()
    return _normalize_facts(parsed)


def apply_facts_to_graph(novel_id: str, facts: dict[str, Any]) -> None:
    """Apply extracted facts to graph memory and save it."""
    load_graph(novel_id)

    for location_update in facts.get("location_updates", []):
        location_name = _as_text(location_update.get("name"))
        if not location_name:
            continue
        add_location(
            Location(
                id=_slug(location_name),
                name=location_name,
                type="unknown",
                description="",
                status=_as_text(location_update.get("status")),
            )
        )

    for event_data in facts.get("new_events", []):
        event_name = _as_text(event_data.get("name"))
        if not event_name:
            continue
        chapter_number = _as_int(event_data.get("chapter"))
        event = Event(
            id=f"chapter-{chapter_number}-{_slug(event_name)}",
            name=event_name,
            chapter_id=f"chapter-{chapter_number}",
            time_point=_as_text(event_data.get("time")),
            location=_as_text(event_data.get("location")),
            participants=_as_list(event_data.get("participants")),
            summary=_as_text(event_data.get("summary")),
            result=_as_text(event_data.get("result")),
        )
        add_event(event)

    for character_update in facts.get("character_updates", []):
        character_name = _as_text(character_update.get("name"))
        if not character_name:
            continue

        current_location = _as_text(character_update.get("current_location"))
        if current_location:
            update_character_location(
                character_name,
                current_location,
                _first_event_time(facts) or "unknown",
            )

        for knowledge in _as_list(character_update.get("new_knowledge")):
            add_knowledge(knowledge, knowledge)
            add_relation(character_name, knowledge, "KNOWS")

        injury = _as_text(character_update.get("injury"))
        if injury:
            knowledge_name = f"{character_name} status: {injury}"
            add_knowledge(knowledge_name, injury)
            add_relation(character_name, knowledge_name, "RELATED_TO")

        goal_change = _as_text(character_update.get("goal_change"))
        if goal_change:
            knowledge_name = f"{character_name} goal change: {goal_change}"
            add_knowledge(knowledge_name, goal_change)
            add_relation(character_name, knowledge_name, "RELATED_TO")

    for thread_data in facts.get("plot_threads", []):
        thread_name = _as_text(thread_data.get("name"))
        if not thread_name:
            continue
        status = _as_text(thread_data.get("status")) or "introduced"
        chapter_number = _first_plot_chapter(facts)
        plot_thread = PlotThread(
            id=_slug(thread_name),
            name=thread_name,
            status=status,
            introduced_chapter=chapter_number,
            resolved_chapter=chapter_number if status == "resolved" else None,
            description=_as_text(thread_data.get("description")),
        )
        add_plot_thread(plot_thread)
        if status == "resolved":
            mark_plot_thread_resolved(thread_name, f"chapter-{chapter_number}")

    save_graph(novel_id)


def _normalize_facts(parsed: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    facts = _empty_facts()
    for key in facts:
        value = parsed.get(key, [])
        if isinstance(value, list):
            facts[key] = [item for item in value if isinstance(item, dict)]
    return facts


def _empty_facts() -> dict[str, list[dict[str, Any]]]:
    return {key: list(value) for key, value in EMPTY_FACTS.items()}


def _as_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _as_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _as_int(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return 0


def _slug(value: str) -> str:
    return (
        value.lower()
        .replace(" ", "-")
        .replace("_", "-")
        .replace(":", "")
        .replace(".", "")
    )


def _first_event_time(facts: dict[str, Any]) -> str:
    for event_data in facts.get("new_events", []):
        time_point = _as_text(event_data.get("time"))
        if time_point:
            return time_point
    return ""


def _first_plot_chapter(facts: dict[str, Any]) -> int:
    for event_data in facts.get("new_events", []):
        chapter = _as_int(event_data.get("chapter"))
        if chapter:
            return chapter
    return 0
