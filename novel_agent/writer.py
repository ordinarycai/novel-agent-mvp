"""Chapter drafting module."""

from __future__ import annotations

import json
from typing import Any

from context_manager import format_context_for_prompt
from llm_client import call_llm


def write_scene(scene: dict[str, Any], context: dict[str, Any]) -> str:
    """Write one scene from a scene plan and chapter context."""
    prompt = f"""
WRITE_SCENE

Write one scene for the current chapter. Keep continuity with the context and
only write this scene, not the whole chapter.

Scene:
{json.dumps(scene, ensure_ascii=False, indent=2)}

Context:
{format_context_for_prompt(context)}
""".strip()
    return call_llm(
        prompt,
        system_prompt="You write clean, vivid prose for one planned scene at a time.",
    ).strip()


def write_chapter(chapter_plan: dict[str, Any], context: dict[str, Any]) -> str:
    """Write a chapter by generating each scene separately and joining them."""
    scenes = chapter_plan.get("scenes", [])
    scene_texts = [write_scene(scene, context) for scene in scenes]
    ending_hook = chapter_plan.get("ending_hook")
    if ending_hook:
        scene_texts.append(ending_hook)
    return "\n\n".join(text for text in scene_texts if text)
