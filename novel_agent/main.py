"""Command-line entry point for the novel agent MVP."""

from __future__ import annotations

import argparse
import json

from consistency_checker import check_consistency
from context_manager import build_context_for_chapter
from extractor import apply_facts_to_graph, extract_facts_from_chapter
from graph_memory import (
    add_character,
    add_location,
    get_related_context,
    load_graph,
    save_graph,
)
from llm_client import call_llm
from planner import plan_chapter
from schemas import Chapter, Character, Location, NovelProfile
from storage import (
    create_novel,
    get_chapter,
    get_chapter_by_number,
    get_recent_chapters,
    save_chapter,
    save_chapter_outline,
    save_chapter_summary,
)
from writer import write_chapter as generate_chapter


def command_create_novel(args: argparse.Namespace) -> None:
    novel = NovelProfile(
        novel_id=args.novel_id,
        title=args.title,
        genre=args.genre,
        style=args.style,
        pov=args.pov,
        description=args.description,
    )
    create_novel(novel)
    print(f"created novel: {novel.title} ({novel.novel_id})")


def command_add_character(args: argparse.Namespace) -> None:
    load_graph(args.novel_id)
    character = Character(
        id=args.character_id or _slug(args.name),
        name=args.name,
        role=args.role,
        personality=args.personality,
        goal=args.goal,
        weakness=args.weakness,
        speaking_style=args.speaking_style,
        status=args.status,
    )
    add_character(character)
    save_graph(args.novel_id)
    print(f"added character: {character.name}")


def command_add_location(args: argparse.Namespace) -> None:
    load_graph(args.novel_id)
    location = Location(
        id=args.location_id or _slug(args.name),
        name=args.name,
        type=args.type,
        description=args.description,
        status=args.status,
    )
    add_location(location)
    save_graph(args.novel_id)
    print(f"added location: {location.name}")


def command_add_outline(args: argparse.Namespace) -> None:
    chapter = _get_or_create_chapter(
        args.novel_id,
        args.chapter_number,
        args.title,
    )
    chapter.title = args.title or chapter.title
    chapter.outline = args.outline
    save_chapter(chapter)
    save_chapter_outline(chapter.id, args.outline)
    print(f"saved outline: chapter {chapter.chapter_number} {chapter.title}")


def command_write_chapter(args: argparse.Namespace) -> None:
    result = write_chapter_flow(
        args.novel_id,
        args.chapter_number,
        related_entities=_split_entities(args.entities),
    )
    print(result["content"])
    if result["consistency"]["has_conflict"]:
        print("\nConsistency warnings:")
        for conflict in result["consistency"]["conflicts"]:
            print(f"- {conflict['type']}: {conflict['message']}")
    else:
        print("\nConsistency warnings: none")


def command_summarize_chapter(args: argparse.Namespace) -> None:
    summary = summarize_chapter(args.novel_id, args.chapter_number)
    print(summary)


def command_extract_facts(args: argparse.Namespace) -> None:
    chapter = get_chapter_by_number(args.novel_id, args.chapter_number)
    if chapter is None:
        raise SystemExit("chapter not found")
    facts = extract_facts_from_chapter(chapter.content, chapter.chapter_number)
    apply_facts_to_graph(args.novel_id, facts)
    print(json.dumps(facts, ensure_ascii=False, indent=2))


def command_check_consistency(args: argparse.Namespace) -> None:
    result = check_consistency(args.novel_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_show_graph_context(args: argparse.Namespace) -> None:
    load_graph(args.novel_id)
    context = get_related_context(args.entity, depth=args.depth)
    print(context["text"])


def run_demo() -> None:
    """Run the complete MVP flow with deterministic mock LLM output."""
    novel_id = "demo-novel"
    create_novel(
        NovelProfile(
            novel_id=novel_id,
            title="Demo Novel",
            genre="speculative fiction",
            style="clean and direct",
            pov="third person limited",
            description="A minimal demo novel used to verify local storage.",
        )
    )

    load_graph(novel_id)
    add_character(
        Character(
            id="char-lin",
            name="Lin",
            role="protagonist",
            personality="curious and careful",
            goal="find the source of the first clue",
            weakness="trusts written records too quickly",
            speaking_style="short, observant sentences",
            status="active",
        )
    )
    add_character(
        Character(
            id="char-mara",
            name="Mara",
            role="archivist",
            personality="guarded but kind",
            goal="protect the archive",
            weakness="withholds useful details",
            speaking_style="precise and formal",
            status="active",
        )
    )
    add_location(
        Location(
            id="loc-archive",
            name="Old Archive",
            type="library",
            description="A quiet archive where the first clue is found.",
            status="open",
        )
    )
    save_graph(novel_id)

    chapter = _get_or_create_chapter(novel_id, 1, "A Small Beginning")
    chapter.outline = "Introduce the protagonist and the central mystery."
    save_chapter(chapter)
    save_chapter_outline(chapter.id, chapter.outline)

    result = write_chapter_flow(
        novel_id,
        1,
        related_entities=["Lin", "Mara", "Old Archive", "The impossible date"],
    )

    load_graph(novel_id)
    graph_context = get_related_context("Lin")
    recent_chapters = get_recent_chapters(novel_id, limit=1)

    print("demo placeholder")
    print(f"novel: Demo Novel")
    print(f"recent chapters: {len(recent_chapters)}")
    for recent_chapter in recent_chapters:
        print(f"{recent_chapter.chapter_number}. {recent_chapter.title}")
    print(graph_context["text"])
    print(f"chapter plan scenes: {len(result['plan']['scenes'])}")
    print(f"generated chapter chars: {len(result['content'])}")
    print(f"extracted events: {len(result['facts']['new_events'])}")
    print(f"character updates: {len(result['facts']['character_updates'])}")
    print(f"consistency conflict: {result['consistency']['has_conflict']}")


def write_chapter_flow(
    novel_id: str, chapter_number: int, related_entities: list[str] | None = None
) -> dict:
    """Plan, write, summarize, extract facts, update graph, and check consistency."""
    chapter = get_chapter_by_number(novel_id, chapter_number)
    if chapter is None:
        raise SystemExit("chapter outline not found")

    context = build_context_for_chapter(
        novel_id,
        chapter_number,
        related_entities=related_entities,
    )
    chapter_plan = plan_chapter(context)
    content = generate_chapter(chapter_plan, context)
    chapter.content = content
    save_chapter(chapter)

    summary = summarize_chapter(novel_id, chapter_number)
    facts = extract_facts_from_chapter(content, chapter_number)
    apply_facts_to_graph(novel_id, facts)
    consistency = check_consistency(novel_id)
    return {
        "chapter": chapter,
        "plan": chapter_plan,
        "content": content,
        "summary": summary,
        "facts": facts,
        "consistency": consistency,
    }


def summarize_chapter(novel_id: str, chapter_number: int) -> str:
    chapter = get_chapter_by_number(novel_id, chapter_number)
    if chapter is None:
        raise SystemExit("chapter not found")
    prompt = f"""
SUMMARIZE_CHAPTER

Summarize this chapter in 1-3 sentences for future context. Keep it compact.

Chapter {chapter.chapter_number}: {chapter.title}

{chapter.content}
""".strip()
    summary = call_llm(prompt).strip()
    save_chapter_summary(chapter.id, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Novel writing Agent MVP")
    subparsers = parser.add_subparsers(dest="command")

    create_parser = subparsers.add_parser("create_novel", help="Create a novel")
    create_parser.add_argument("novel_id")
    create_parser.add_argument("title")
    create_parser.add_argument("--genre", default="unknown")
    create_parser.add_argument("--style", default="clean and direct")
    create_parser.add_argument("--pov", default="third person limited")
    create_parser.add_argument("--description", default="")
    create_parser.set_defaults(func=command_create_novel)

    character_parser = subparsers.add_parser("add_character", help="Add a character")
    character_parser.add_argument("novel_id")
    character_parser.add_argument("name")
    character_parser.add_argument("--character-id", default="")
    character_parser.add_argument("--role", default="")
    character_parser.add_argument("--personality", default="")
    character_parser.add_argument("--goal", default="")
    character_parser.add_argument("--weakness", default="")
    character_parser.add_argument("--speaking-style", default="")
    character_parser.add_argument("--status", default="active")
    character_parser.set_defaults(func=command_add_character)

    location_parser = subparsers.add_parser("add_location", help="Add a location")
    location_parser.add_argument("novel_id")
    location_parser.add_argument("name")
    location_parser.add_argument("--location-id", default="")
    location_parser.add_argument("--type", default="unknown")
    location_parser.add_argument("--description", default="")
    location_parser.add_argument("--status", default="active")
    location_parser.set_defaults(func=command_add_location)

    outline_parser = subparsers.add_parser("add_outline", help="Save a chapter outline")
    outline_parser.add_argument("novel_id")
    outline_parser.add_argument("chapter_number", type=int)
    outline_parser.add_argument("outline")
    outline_parser.add_argument("--title", default="")
    outline_parser.set_defaults(func=command_add_outline)

    write_parser = subparsers.add_parser("write_chapter", help="Write a chapter")
    write_parser.add_argument("novel_id")
    write_parser.add_argument("chapter_number", type=int)
    write_parser.add_argument("--entities", default="")
    write_parser.set_defaults(func=command_write_chapter)

    summarize_parser = subparsers.add_parser(
        "summarize_chapter", help="Summarize a chapter"
    )
    summarize_parser.add_argument("novel_id")
    summarize_parser.add_argument("chapter_number", type=int)
    summarize_parser.set_defaults(func=command_summarize_chapter)

    extract_parser = subparsers.add_parser("extract_facts", help="Extract facts")
    extract_parser.add_argument("novel_id")
    extract_parser.add_argument("chapter_number", type=int)
    extract_parser.set_defaults(func=command_extract_facts)

    check_parser = subparsers.add_parser(
        "check_consistency", help="Check graph consistency"
    )
    check_parser.add_argument("novel_id")
    check_parser.set_defaults(func=command_check_consistency)

    context_parser = subparsers.add_parser(
        "show_graph_context", help="Show related graph context"
    )
    context_parser.add_argument("novel_id")
    context_parser.add_argument("entity")
    context_parser.add_argument("--depth", type=int, default=2)
    context_parser.set_defaults(func=command_show_graph_context)

    demo_parser = subparsers.add_parser("demo", help="Run the MVP demo")
    demo_parser.set_defaults(func=lambda _args: run_demo())
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
        return
    parser.print_help()


def _get_or_create_chapter(
    novel_id: str, chapter_number: int, title: str | None = None
) -> Chapter:
    existing = get_chapter_by_number(novel_id, chapter_number)
    if existing:
        return existing
    chapter = Chapter(
        id=f"{novel_id}-chapter-{chapter_number}",
        novel_id=novel_id,
        chapter_number=chapter_number,
        title=title or f"Chapter {chapter_number}",
        outline="",
        content="",
        summary="",
    )
    save_chapter(chapter)
    return chapter


def _split_entities(raw_entities: str) -> list[str]:
    return [item.strip() for item in raw_entities.split(",") if item.strip()]


def _slug(value: str) -> str:
    return value.lower().replace(" ", "-").replace("_", "-")


if __name__ == "__main__":
    main()
