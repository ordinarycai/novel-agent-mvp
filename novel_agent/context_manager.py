"""Context assembly for planning, writing, extraction, and consistency checks."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from graph_memory import get_events_by_chapter, get_related_context, load_graph
from storage import (
    get_chapter_by_number,
    get_chapter_summaries,
    get_novel,
    get_recent_chapters,
)


def build_context_for_chapter(
    novel_id: str, chapter_number: int, related_entities: list[str] | None = None
) -> dict[str, Any]:
    """Build prompt context for planning or writing one chapter."""
    novel = get_novel(novel_id)
    chapter = get_chapter_by_number(novel_id, chapter_number)
    recent_chapters = [
        chapter_item
        for chapter_item in get_recent_chapters(novel_id, limit=3)
        if chapter_item.chapter_number < chapter_number
    ][:2]

    load_graph(novel_id)
    graph_contexts = []
    for entity_name in related_entities or []:
        graph_contexts.append(get_related_context(entity_name, depth=2))

    chapter_id = chapter.id if chapter else f"{novel_id}-chapter-{chapter_number}"
    chapter_events = get_events_by_chapter(chapter_id)

    return {
        "novel": asdict(novel) if novel else None,
        "chapter": asdict(chapter) if chapter else None,
        "chapter_number": chapter_number,
        "chapter_outline": chapter.outline if chapter else "",
        "recent_summaries": [
            {
                "chapter_number": item.chapter_number,
                "title": item.title,
                "summary": item.summary,
            }
            for item in recent_chapters
            if item.summary
        ],
        "all_chapter_summaries": [
            {
                "chapter_number": chapter_num,
                "title": title,
                "summary": summary,
            }
            for chapter_num, title, summary in get_chapter_summaries(novel_id)
            if summary and chapter_num < chapter_number
        ],
        "graph_contexts": graph_contexts,
        "chapter_events": chapter_events,
        "consistency_checks": [
            {
                "status": "not_run",
                "message": "Consistency checker is not implemented yet.",
            }
        ],
    }


def format_context_for_prompt(context: dict[str, Any]) -> str:
    """Format chapter context into compact prompt text."""
    lines = []
    novel = context.get("novel")
    if novel:
        lines.extend(
            [
                "# Novel",
                f"Title: {novel['title']}",
                f"Genre: {novel['genre']}",
                f"Style: {novel['style']}",
                f"POV: {novel['pov']}",
                f"Description: {novel['description']}",
                "",
            ]
        )

    chapter = context.get("chapter")
    lines.extend(
        [
            "# Current Chapter",
            f"Number: {context['chapter_number']}",
            f"Title: {chapter['title'] if chapter else 'Untitled'}",
            f"Outline: {context.get('chapter_outline') or 'No outline saved.'}",
            "",
        ]
    )

    lines.append("# Recent Summaries")
    recent_summaries = context.get("recent_summaries") or []
    if recent_summaries:
        for summary in recent_summaries:
            lines.append(
                f"- Chapter {summary['chapter_number']} {summary['title']}: "
                f"{summary['summary']}"
            )
    else:
        lines.append("- No prior summaries.")
    lines.append("")

    lines.append("# Graph Memory")
    graph_contexts = context.get("graph_contexts") or []
    if graph_contexts:
        for graph_context in graph_contexts:
            lines.append(graph_context["text"])
    else:
        lines.append("- No related graph entities requested.")

    chapter_events = context.get("chapter_events") or []
    if chapter_events:
        lines.append("")
        lines.append("# Chapter Events")
        for event in chapter_events:
            lines.append(f"- {event['name']}: {event.get('summary', '')}")

    lines.append("")
    lines.append("# Consistency Checks")
    for check in context.get("consistency_checks", []):
        lines.append(f"- {check['status']}: {check['message']}")

    return "\n".join(lines)
