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

固定任务说明：
请用中文写当前章节中的一个场景。
保持与上下文连续。
只写这个场景，不要一次性写完整章。
正文要清晰、有画面感，避免解释写作意图。

动态上下文：
{format_context_for_prompt(context)}

当前场景：
{json.dumps(scene, ensure_ascii=False, indent=2)}
""".strip()
    return call_llm(
        prompt,
        system_prompt="你是中文小说写作者。请写出清晰、有画面感的中文正文。",
    ).strip()


def write_chapter(chapter_plan: dict[str, Any], context: dict[str, Any]) -> str:
    """Write a chapter by generating each scene separately and joining them."""
    scenes = chapter_plan.get("scenes", [])
    scene_texts = [write_scene(scene, context) for scene in scenes]
    ending_hook = chapter_plan.get("ending_hook")
    if ending_hook:
        scene_texts.append(ending_hook)
    return "\n\n".join(text for text in scene_texts if text)


def rewrite_chapter_with_recommendations(
    original_content: str,
    chapter_plan: dict[str, Any],
    context: dict[str, Any],
    evaluation_result: dict[str, Any],
) -> str:
    """Rewrite a generated chapter using writing recommendations from evaluation."""
    semantic_review = evaluation_result.get("semantic_review") or {}
    prompt = f"""
REWRITE_CHAPTER_WITH_RECOMMENDATIONS

固定任务说明：
请根据测评结果重写当前章节正文。
只采用 writing_recommendations 和 confirmed_conflicts 中与正文创作有关的建议。
不要采用 code_recommendations；那些是给开发者修改检测代码用的。
保持章节大纲、人物设定、地点设定和既有图谱事实连续。
只输出重写后的章节正文，不要解释修改过程。

动态上下文：
{format_context_for_prompt(context)}

章节规划：
{json.dumps(chapter_plan, ensure_ascii=False, indent=2)}

原正文：
{original_content}

测评结果：
{json.dumps(semantic_review, ensure_ascii=False, indent=2)}
""".strip()
    return call_llm(
        prompt,
        system_prompt="你是中文小说修订 Agent。请按测评建议重写正文，并保持连续性。",
    ).strip()
