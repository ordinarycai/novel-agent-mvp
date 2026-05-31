"""Two-stage evaluation system for novel continuity and redundancy."""

from __future__ import annotations

import json
import difflib
import re
from collections import Counter, defaultdict
from typing import Any

import networkx as nx

from consistency_checker import check_consistency
from graph_memory import load_graph
from llm_client import call_llm, extract_json_from_text
from storage import get_chapters, get_novel


CHINESE_STOPWORDS = {
    "一个",
    "一种",
    "这里",
    "那里",
    "这个",
    "那个",
    "他们",
    "她们",
    "我们",
    "你们",
    "自己",
    "开始",
    "继续",
    "发现",
    "介绍",
    "核心",
    "主要",
    "故事",
    "剧情",
    "章节",
    "小说",
}

LOCATION_SUFFIXES = (
    "馆",
    "城",
    "镇",
    "村",
    "港",
    "站",
    "街",
    "楼",
    "屋",
    "室",
    "院",
    "宫",
    "塔",
    "桥",
    "岛",
    "山",
    "河",
    "湖",
    "海",
)

SYNONYM_GROUPS = (
    ("主角", "主人公", "男主", "女主", "核心人物"),
    ("谜团", "悬念", "疑点", "秘密", "线索"),
    ("档案馆", "档案室", "资料馆", "旧档案馆"),
    ("线索", "提示", "痕迹", "证据"),
    ("地点", "场所", "地方", "位置"),
    ("目标", "动机", "目的", "意图"),
    ("冲突", "矛盾", "对立", "阻碍"),
    ("伏笔", "暗示", "铺垫", "悬念"),
)

LOCATION_ACTION_PREFIXES = (
    "走进",
    "进入",
    "来到",
    "抵达",
    "返回",
    "回到",
    "离开",
    "穿过",
    "经过",
    "看见",
    "发现",
    "守住",
    "藏进",
    "躲进",
    "站在",
    "坐在",
    "留在",
    "消失在",
    "指向",
)

NON_LOCATION_FRAGMENTS = (
    "脚步声",
    "声音",
    "气味",
    "日期",
    "线索",
    "秘密",
    "目标",
    "人物",
    "主角",
    "正文",
    "章节",
    "故事",
)


def evaluate_novel(
    novel_id: str,
    include_semantic: bool = True,
    up_to_chapter: int | None = None,
) -> dict[str, Any]:
    """Evaluate a novel with rule checks and optional semantic LLM review."""
    novel = get_novel(novel_id)
    chapters = get_chapters(novel_id)
    graph = load_graph(novel_id)
    scope = _evaluation_scope(chapters, up_to_chapter)
    completed_chapters = [
        chapter
        for chapter in chapters
        if chapter.content.strip()
        and (
            scope["up_to_chapter"] is None
            or chapter.chapter_number <= scope["up_to_chapter"]
        )
    ]

    issues: list[dict[str, Any]] = []
    graph_result = check_consistency(novel_id)
    for conflict in graph_result["conflicts"]:
        issues.append(
            _issue(
                category="graph_consistency",
                issue_type=conflict["type"],
                severity="high",
                message=conflict["message"],
                evidence=conflict.get("related_nodes", []),
            )
        )

    issues.extend(_check_project_setup(novel_id, novel, chapters, scope))
    issues.extend(_check_timeline(chapters, graph, scope))
    issues.extend(_check_foreshadowing_consistency(graph, scope))
    issues.extend(_check_locations(completed_chapters, graph))
    issues.extend(_check_duplicate_chapters(completed_chapters))
    issues.extend(_check_redundancy(completed_chapters))

    result = {
        "novel_id": novel_id,
        "evaluation_scope": scope,
        "has_issues": bool(issues),
        "score": _score(issues),
        "summary": _summarize(issues),
        "issues": issues,
    }
    if include_semantic:
        semantic_review = _semantic_review(novel, chapters, graph, result, scope)
        result["semantic_review"] = semantic_review
        result["has_issues"] = bool(
            result["has_issues"] or semantic_review.get("has_conflict")
        )
    return result


def _semantic_review(
    novel: Any,
    chapters: list[Any],
    graph: nx.MultiDiGraph,
    rule_result: dict[str, Any],
    scope: dict[str, Any],
) -> dict[str, Any]:
    """Ask the LLM to judge semantic continuity after rule-based filtering."""
    prompt = f"""
SEMANTIC_EVALUATION_JSON

你是小说连续性测评 Agent。请在规则初筛之后，做更语义化的冲突判断。

固定任务：
1. 判断任务设定、角色动机、世界观规则是否前后冲突。
2. 判断时间线、地点、事件因果、伏笔推进是否语义一致。
3. 判断规则初筛发现的问题是真问题、误报，还是需要人工确认。
4. 章节状态为 pending 的章节是待写作大纲，不要把它们判为缺少正文。
5. 不要复述大段正文，只输出结构化 JSON。

输出 JSON 结构：
{{
  "has_conflict": true,
  "overall_assessment": "总体判断",
  "confirmed_conflicts": [
    {{
      "category": "project_setup/timeline/location/duplicate/redundancy/character_logic/worldbuilding/plot_logic",
      "severity": "high/medium/low",
      "chapters": [1, 2],
      "message": "明确的问题描述",
      "reasoning": "为什么这是语义冲突",
      "suggestion": "如何修复"
    }}
  ],
  "possible_false_positives": [
    {{
      "source_type": "规则问题类型",
      "message": "为什么可能是误报"
    }}
  ],
  "writing_recommendations": ["给写作 Agent 的正文修订建议"],
  "code_recommendations": ["给开发者的检测规则或代码改进建议"]
}}

小说档案：
{json.dumps(_novel_brief(novel), ensure_ascii=False, indent=2)}

测评范围：
{json.dumps(scope, ensure_ascii=False, indent=2)}

章节材料：
{json.dumps(_chapter_briefs(chapters, scope), ensure_ascii=False, indent=2)}

图谱事实摘要：
{json.dumps(_graph_brief(graph), ensure_ascii=False, indent=2)}

规则初筛结果：
{json.dumps(rule_result, ensure_ascii=False, indent=2)}
""".strip()
    response = call_llm(
        prompt,
        system_prompt=(
            "你是中文长篇小说连续性审稿 Agent，擅长发现隐含设定冲突、"
            "时间线矛盾、地点不一致、重复章节和冗余。"
        ),
    )
    try:
        parsed = extract_json_from_text(response)
    except (json.JSONDecodeError, ValueError, TypeError):
        return {
            "has_conflict": False,
            "overall_assessment": "语义测评返回内容无法解析为 JSON。",
            "confirmed_conflicts": [],
            "possible_false_positives": [],
            "writing_recommendations": ["请先查看规则初筛结果，人工判断是否需要重写正文。"],
            "code_recommendations": ["语义测评返回内容无法解析为 JSON，建议检查模型输出格式约束。"],
            "raw_response": response[:1000],
        }

    if not isinstance(parsed, dict):
        return {
            "has_conflict": False,
            "overall_assessment": "语义测评返回结构不是对象。",
            "confirmed_conflicts": [],
            "possible_false_positives": [],
            "writing_recommendations": [],
            "code_recommendations": ["语义测评返回结构不是对象，建议检查模型输出格式。"],
        }
    return _normalize_semantic_review(parsed)


def _novel_brief(novel: Any) -> dict[str, Any]:
    if novel is None:
        return {}
    return {
        "novel_id": novel.novel_id,
        "title": novel.title,
        "genre": novel.genre,
        "style": novel.style,
        "pov": novel.pov,
        "description": novel.description,
    }


def _chapter_briefs(chapters: list[Any], scope: dict[str, Any]) -> list[dict[str, Any]]:
    briefs = []
    for chapter in chapters[:20]:
        status = _chapter_status(chapter, scope)
        briefs.append(
            {
                "chapter_number": chapter.chapter_number,
                "title": chapter.title,
                "status": status,
                "outline": _clip(chapter.outline, 600),
                "summary": _clip(chapter.summary, 600),
                "content_excerpt": _content_excerpt(chapter.content)
                if status == "written"
                else "",
            }
        )
    return briefs


def _graph_brief(graph: nx.MultiDiGraph) -> dict[str, Any]:
    nodes = []
    for node_id, data in graph.nodes(data=True):
        if data.get("type") not in {
            "Character",
            "Location",
            "Event",
            "PlotThread",
            "Knowledge",
            "TimePoint",
        }:
            continue
        nodes.append(
            {
                "name": str(node_id),
                "type": data.get("type"),
                "status": data.get("status", ""),
                "chapter_id": data.get("chapter_id", ""),
                "time_point": data.get("time_point", ""),
                "location": data.get("location", ""),
                "summary": _clip(str(data.get("summary", "")), 220),
                "description": _clip(str(data.get("description", "")), 220),
            }
        )

    relations = []
    for source, target, edge_data in graph.edges(data=True):
        relation_type = edge_data.get("relation_type", "")
        if not relation_type:
            continue
        relations.append(
            {
                "source": str(source),
                "target": str(target),
                "relation_type": relation_type,
                "chapter": edge_data.get("chapter", ""),
                "time_point": edge_data.get("time_point", ""),
                "description": _clip(str(edge_data.get("description", "")), 180),
            }
        )
    return {
        "nodes": nodes[:80],
        "relations": relations[:120],
        "truncated": len(nodes) > 80 or len(relations) > 120,
    }


def _normalize_semantic_review(parsed: dict[str, Any]) -> dict[str, Any]:
    conflicts = [
        item
        for item in parsed.get("confirmed_conflicts", [])
        if isinstance(item, dict)
    ]
    false_positives = [
        item
        for item in parsed.get("possible_false_positives", [])
        if isinstance(item, dict)
    ]
    writing_recommendations = _string_list(parsed.get("writing_recommendations", []))
    code_recommendations = _string_list(parsed.get("code_recommendations", []))
    if not writing_recommendations and not code_recommendations:
        writing_recommendations = _string_list(parsed.get("recommendations", []))
    has_conflict = bool(parsed.get("has_conflict")) or bool(conflicts)
    return {
        "has_conflict": has_conflict,
        "overall_assessment": str(parsed.get("overall_assessment", "")).strip(),
        "confirmed_conflicts": conflicts,
        "possible_false_positives": false_positives,
        "writing_recommendations": writing_recommendations,
        "code_recommendations": code_recommendations,
    }


def _string_list(value: Any) -> list[str]:
    return [item.strip() for item in value if isinstance(item, str) and item.strip()] if isinstance(value, list) else []


def _content_excerpt(content: str) -> str:
    text = (content or "").strip()
    if len(text) <= 900:
        return text
    return "\n...\n".join([text[:300], text[len(text) // 2 : len(text) // 2 + 300], text[-300:]])


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _evaluation_scope(
    chapters: list[Any],
    up_to_chapter: int | None,
) -> dict[str, Any]:
    written_numbers = sorted(
        chapter.chapter_number for chapter in chapters if chapter.content.strip()
    )
    effective_up_to = up_to_chapter
    if effective_up_to is None and written_numbers:
        effective_up_to = max(written_numbers)
    pending_numbers = [
        chapter.chapter_number
        for chapter in chapters
        if not chapter.content.strip()
        and chapter.outline.strip()
        and effective_up_to is not None
        and chapter.chapter_number > effective_up_to
    ]
    return {
        "up_to_chapter": effective_up_to,
        "latest_written_chapter": max(written_numbers) if written_numbers else None,
        "written_chapters": written_numbers,
        "pending_outline_chapters": pending_numbers,
    }


def _chapter_status(chapter: Any, scope: dict[str, Any]) -> str:
    if chapter.content.strip():
        return "written"
    up_to_chapter = scope.get("up_to_chapter")
    if chapter.outline.strip() and up_to_chapter is not None and chapter.chapter_number > up_to_chapter:
        return "pending"
    if chapter.outline.strip():
        return "outlined_without_content"
    return "missing_outline"


def _check_project_setup(
    novel_id: str,
    novel: Any,
    chapters: list[Any],
    scope: dict[str, Any],
) -> list[dict[str, Any]]:
    issues = []
    if novel is None:
        return [
            _issue(
                "project_setup",
                "missing_novel",
                "high",
                f"未找到小说档案：{novel_id}。",
            )
        ]

    for chapter in chapters:
        status = _chapter_status(chapter, scope)
        if status == "pending":
            continue
        if not chapter.outline.strip():
            issues.append(
                _issue(
                    "project_setup",
                    "missing_outline",
                    "medium",
                    f"第 {chapter.chapter_number} 章缺少章节大纲。",
                    chapter.chapter_number,
                )
            )
        if status == "outlined_without_content":
            issues.append(
                _issue(
                    "project_setup",
                    "missing_content",
                    "medium",
                    f"第 {chapter.chapter_number} 章没有正文，无法完成上下文测评。",
                    chapter.chapter_number,
                )
            )
            continue

        if status != "written":
            continue

        outline_keywords = _keywords(chapter.outline, limit=8)
        if outline_keywords:
            missing = [
                word
                for word in outline_keywords
                if not _keyword_present(word, chapter.content)
            ]
            missing_ratio = len(missing) / len(outline_keywords)
            if len(missing) >= 3 and missing_ratio >= 0.75:
                issues.append(
                    _issue(
                        "project_setup",
                        "outline_content_mismatch",
                        "medium",
                        (
                            f"第 {chapter.chapter_number} 章正文可能偏离大纲，"
                            f"大纲关键词缺失较多：{'、'.join(missing[:6])}。"
                        ),
                        chapter.chapter_number,
                        evidence=missing[:6],
                    )
                )

        issues.extend(_check_pov(chapter, novel.pov))
    return issues


def _check_pov(chapter: Any, pov: str) -> list[dict[str, Any]]:
    content = chapter.content
    if not pov or not content:
        return []

    first_person = sum(content.count(pronoun) for pronoun in ("我", "我们"))
    third_person = sum(content.count(pronoun) for pronoun in ("他", "她", "他们", "她们"))
    if "第一人称" in pov and third_person > first_person * 3 and third_person >= 8:
        return [
            _issue(
                "project_setup",
                "pov_mismatch",
                "low",
                f"第 {chapter.chapter_number} 章可能偏离第一人称视角设定。",
                chapter.chapter_number,
            )
        ]
    if "第三人称" in pov and first_person > third_person * 3 and first_person >= 8:
        return [
            _issue(
                "project_setup",
                "pov_mismatch",
                "low",
                f"第 {chapter.chapter_number} 章可能偏离第三人称视角设定。",
                chapter.chapter_number,
            )
        ]
    return []


def _check_timeline(
    chapters: list[Any],
    graph: nx.MultiDiGraph,
    scope: dict[str, Any],
) -> list[dict[str, Any]]:
    issues = []
    up_to_chapter = scope.get("up_to_chapter")
    chapter_numbers = [
        chapter.chapter_number
        for chapter in chapters
        if up_to_chapter is None or chapter.chapter_number <= up_to_chapter
    ]
    if chapter_numbers:
        expected = set(range(min(chapter_numbers), max(chapter_numbers) + 1))
        missing = sorted(expected - set(chapter_numbers))
        if missing:
            issues.append(
                _issue(
                    "timeline",
                    "chapter_gap",
                    "medium",
                    f"章节编号不连续，缺少：{'、'.join(map(str, missing))}。",
                    evidence=missing,
                )
            )

    for thread, data in graph.nodes(data=True):
        if data.get("type") != "PlotThread":
            continue
        introduced = _chapter_number(data.get("introduced_chapter"))
        resolved = _chapter_number(data.get("resolved_chapter"))
        if not _chapter_in_scope(introduced, scope) or not _chapter_in_scope(resolved, scope):
            continue
        if introduced and resolved and resolved < introduced:
            issues.append(
                _issue(
                    "timeline",
                    "plot_thread_order_conflict",
                    "high",
                    f"{thread} 的回收章节早于引入章节。",
                    evidence=[thread, introduced, resolved],
                )
            )

    for event, data in graph.nodes(data=True):
        if data.get("type") != "Event":
            continue
        field_chapter = _chapter_number(data.get("chapter_id"))
        if not _chapter_in_scope(field_chapter, scope):
            continue
        edge_chapters = {
            _chapter_number(target)
            for _, target, edge_data in graph.out_edges(event, data=True)
            if edge_data.get("relation_type") == "BELONGS_TO_CHAPTER"
            and _chapter_in_scope(_chapter_number(target), scope)
        }
        edge_chapters.discard(0)
        if field_chapter and edge_chapters and field_chapter not in edge_chapters:
            issues.append(
                _issue(
                    "timeline",
                    "event_chapter_conflict",
                    "high",
                    f"{event} 的章节字段和图谱所属章节不一致。",
                    evidence=[event, field_chapter, *sorted(edge_chapters)],
                )
            )
    return issues


def _check_foreshadowing_consistency(
    graph: nx.MultiDiGraph,
    scope: dict[str, Any],
) -> list[dict[str, Any]]:
    issues = []
    for thread, data in graph.nodes(data=True):
        if data.get("type") != "PlotThread":
            continue

        introduced_chapters = _scoped_chapters(
            [_chapter_number(data.get("introduced_chapter"))],
            scope,
        )
        resolved_chapters = _scoped_chapters(
            [_chapter_number(data.get("resolved_chapter"))],
            scope,
        )
        progress_chapters: list[int] = []
        foreshadow_chapters: list[int] = []

        for source, target, edge_data in graph.edges(data=True):
            relation_type = edge_data.get("relation_type")
            chapter = _relation_chapter(source, target, edge_data, graph)
            if not _chapter_in_scope(chapter, scope):
                continue

            if source == thread and relation_type == "INTRODUCED_IN":
                introduced_chapters.append(chapter)
            elif source == thread and relation_type == "RESOLVED_IN":
                resolved_chapters.append(chapter)
            elif target == thread and relation_type == "PROGRESSES":
                progress_chapters.append(chapter)
            elif target == thread and relation_type == "FORESHADOWS":
                foreshadow_chapters.append(chapter)

        introduced_chapters = sorted(set(ch for ch in introduced_chapters if ch))
        resolved_chapters = sorted(set(ch for ch in resolved_chapters if ch))
        progress_chapters = sorted(set(ch for ch in progress_chapters if ch))
        foreshadow_chapters = sorted(set(ch for ch in foreshadow_chapters if ch))

        if len(introduced_chapters) > 1:
            issues.append(
                _issue(
                    "foreshadowing",
                    "multiple_introductions",
                    "medium",
                    f"伏笔「{thread}」被多次标记为引入：{_chapter_list(introduced_chapters)}。",
                    evidence=[thread, *introduced_chapters],
                )
            )

        if resolved_chapters and not introduced_chapters:
            issues.append(
                _issue(
                    "foreshadowing",
                    "resolved_without_introduction",
                    "high",
                    f"伏笔「{thread}」已回收，但在已写范围内没有引入记录。",
                    evidence=[thread, *resolved_chapters],
                )
            )

        if introduced_chapters and resolved_chapters and min(resolved_chapters) < min(introduced_chapters):
            issues.append(
                _issue(
                    "foreshadowing",
                    "resolved_before_introduction",
                    "high",
                    f"伏笔「{thread}」的回收早于引入。",
                    evidence=[thread, min(introduced_chapters), min(resolved_chapters)],
                )
            )

        if len(resolved_chapters) > 1:
            issues.append(
                _issue(
                    "foreshadowing",
                    "multiple_resolutions",
                    "high",
                    f"伏笔「{thread}」被多次回收：{_chapter_list(resolved_chapters)}。",
                    evidence=[thread, *resolved_chapters],
                )
            )

        if resolved_chapters:
            first_resolved = min(resolved_chapters)
            late_progress = [chapter for chapter in progress_chapters if chapter > first_resolved]
            if late_progress:
                issues.append(
                    _issue(
                        "foreshadowing",
                        "progress_after_resolution",
                        "high",
                        f"伏笔「{thread}」在第 {first_resolved} 章回收后仍被推进：{_chapter_list(late_progress)}。",
                        evidence=[thread, first_resolved, *late_progress],
                    )
                )

            late_foreshadow = [chapter for chapter in foreshadow_chapters if chapter > first_resolved]
            if late_foreshadow:
                issues.append(
                    _issue(
                        "foreshadowing",
                        "foreshadow_after_resolution",
                        "medium",
                        f"伏笔「{thread}」回收后仍出现暗示关系：{_chapter_list(late_foreshadow)}。",
                        evidence=[thread, first_resolved, *late_foreshadow],
                    )
                )

        if introduced_chapters and foreshadow_chapters and min(foreshadow_chapters) < min(introduced_chapters):
            issues.append(
                _issue(
                    "foreshadowing",
                    "foreshadow_before_introduction",
                    "medium",
                    f"伏笔「{thread}」在正式引入前已有暗示关系，建议确认章节顺序。",
                    evidence=[thread, min(foreshadow_chapters), min(introduced_chapters)],
                )
            )

        status = str(data.get("status", "")).lower()
        if status in {"resolved", "已回收", "回收"} and not resolved_chapters:
            issues.append(
                _issue(
                    "foreshadowing",
                    "resolved_status_without_resolution",
                    "medium",
                    f"伏笔「{thread}」状态为已回收，但缺少回收章节关系。",
                    evidence=[thread],
                )
            )
        if status in {"introduced", "progressed", "进行中", "引入"} and resolved_chapters:
            issues.append(
                _issue(
                    "foreshadowing",
                    "unresolved_status_with_resolution",
                    "medium",
                    f"伏笔「{thread}」已有回收章节，但状态仍是 {data.get('status')}。",
                    evidence=[thread, *resolved_chapters],
                )
            )

    return issues


def _check_locations(chapters: list[Any], graph: nx.MultiDiGraph) -> list[dict[str, Any]]:
    issues = []
    known_locations = {
        str(node_id)
        for node_id, data in graph.nodes(data=True)
        if data.get("type") == "Location"
    }
    normalized_locations = defaultdict(list)
    for location in known_locations:
        normalized_locations[_normalize_text(location)].append(location)
    for normalized, names in normalized_locations.items():
        unique_names = sorted(set(names))
        if normalized and len(unique_names) > 1:
            issues.append(
                _issue(
                    "location_consistency",
                    "similar_location_names",
                    "low",
                    f"存在疑似同一地点的不同写法：{'、'.join(unique_names)}。",
                    evidence=unique_names,
                )
            )

    if not known_locations:
        return issues

    for chapter in chapters:
        candidates = _location_candidates(chapter.content)
        unknown = sorted(
            candidate
            for candidate in candidates
            if not any(candidate in known or known in candidate for known in known_locations)
        )
        if len(unknown) >= 3:
            issues.append(
                _issue(
                    "location_consistency",
                    "untracked_locations",
                    "low",
                    (
                        f"第 {chapter.chapter_number} 章出现多个未登记地点，"
                        f"建议确认是否需要写入图记忆：{'、'.join(unknown[:6])}。"
                    ),
                    chapter.chapter_number,
                    evidence=unknown[:6],
                )
            )
    return issues


def _check_duplicate_chapters(chapters: list[Any]) -> list[dict[str, Any]]:
    issues = []
    for left_index, left in enumerate(chapters):
        for right in chapters[left_index + 1 :]:
            if left.title.strip() and left.title.strip() == right.title.strip():
                issues.append(
                    _issue(
                        "duplicate_chapters",
                        "duplicate_title",
                        "low",
                        f"第 {left.chapter_number} 章和第 {right.chapter_number} 章标题重复：{left.title}。",
                        evidence=[left.chapter_number, right.chapter_number, left.title],
                    )
                )

            left_text = _normalize_text(left.content)
            right_text = _normalize_text(right.content)
            if len(left_text) < 80 or len(right_text) < 80:
                continue
            ratio = difflib.SequenceMatcher(None, left_text, right_text).ratio()
            if ratio >= 0.88:
                issues.append(
                    _issue(
                        "duplicate_chapters",
                        "duplicate_content",
                        "high",
                        f"第 {left.chapter_number} 章和第 {right.chapter_number} 章正文高度重复，相似度 {ratio:.0%}。",
                        evidence=[left.chapter_number, right.chapter_number],
                    )
                )
            elif ratio >= 0.72:
                issues.append(
                    _issue(
                        "duplicate_chapters",
                        "similar_content",
                        "medium",
                        f"第 {left.chapter_number} 章和第 {right.chapter_number} 章正文相似度偏高：{ratio:.0%}。",
                        evidence=[left.chapter_number, right.chapter_number],
                    )
                )
    return issues


def _check_redundancy(chapters: list[Any]) -> list[dict[str, Any]]:
    issues = []
    paragraph_owners: dict[str, list[int]] = defaultdict(list)

    for chapter in chapters:
        paragraphs = [
            _normalize_text(paragraph)
            for paragraph in re.split(r"\n\s*\n", chapter.content)
            if len(_normalize_text(paragraph)) >= 40
        ]
        for paragraph in paragraphs:
            paragraph_owners[paragraph].append(chapter.chapter_number)

        repeated_paragraphs = [
            paragraph for paragraph, count in Counter(paragraphs).items() if count > 1
        ]
        if repeated_paragraphs:
            issues.append(
                _issue(
                    "redundancy",
                    "repeated_paragraph",
                    "medium",
                    f"第 {chapter.chapter_number} 章存在重复段落。",
                    chapter.chapter_number,
                    evidence=[text[:80] for text in repeated_paragraphs[:3]],
                )
            )

        sentences = [
            _normalize_text(sentence)
            for sentence in re.split(r"[。！？!?；;]\s*", chapter.content)
            if len(_normalize_text(sentence)) >= 18
        ]
        repeated_sentences = [
            sentence for sentence, count in Counter(sentences).items() if count >= 3
        ]
        if repeated_sentences:
            issues.append(
                _issue(
                    "redundancy",
                    "repeated_sentence",
                    "low",
                    f"第 {chapter.chapter_number} 章存在多次重复句子。",
                    chapter.chapter_number,
                    evidence=[text[:80] for text in repeated_sentences[:3]],
                )
            )

    for paragraph, owners in paragraph_owners.items():
        unique_owners = sorted(set(owners))
        if len(unique_owners) > 1:
            issues.append(
                _issue(
                    "redundancy",
                    "cross_chapter_repeated_paragraph",
                    "medium",
                    f"同一段落出现在多个章节：{'、'.join(map(str, unique_owners))}。",
                    evidence={"chapters": unique_owners, "text": paragraph[:120]},
                )
            )
    return issues


def _keywords(text: str, limit: int) -> list[str]:
    parts = re.split(
        r"[\s，。、；：！？,.!?;:（）()《》“”\"'、]+|以及|和|与|及|并|把|在|到",
        text,
    )
    chinese_terms = []
    prefixes = ("介绍", "核心", "主要", "围绕", "推动", "展开", "交代", "描写")
    for part in parts:
        term = part.strip()
        for prefix in prefixes:
            if term.startswith(prefix) and len(term) > len(prefix) + 1:
                term = term.removeprefix(prefix)
        if 2 <= len(term) <= 8 and re.fullmatch(r"[\u4e00-\u9fff]+", term):
            chinese_terms.append(term)
    latin_terms = re.findall(r"[A-Za-z0-9_]{3,}", text)
    terms = []
    for term in [*chinese_terms, *latin_terms]:
        if term in CHINESE_STOPWORDS:
            continue
        if any(stopword in term and len(term) <= len(stopword) + 1 for stopword in CHINESE_STOPWORDS):
            continue
        terms.append(term)
    return [term for term, _ in Counter(terms).most_common(limit)]


def _keyword_present(keyword: str, content: str) -> bool:
    if keyword in content:
        return True
    normalized_content = _normalize_text(content)
    normalized_keyword = _normalize_text(keyword)
    if normalized_keyword in normalized_content:
        return True

    for synonym in _synonyms_for(keyword):
        if synonym in content or _normalize_text(synonym) in normalized_content:
            return True

    content_terms = set(_keywords(content, limit=80))
    for term in content_terms:
        if keyword in term or term in keyword:
            return True
        if difflib.SequenceMatcher(None, normalized_keyword, _normalize_text(term)).ratio() >= 0.72:
            return True
    return False


def _synonyms_for(keyword: str) -> set[str]:
    synonyms = set()
    for group in SYNONYM_GROUPS:
        if keyword in group or any(item in keyword or keyword in item for item in group):
            synonyms.update(group)
    return synonyms - {keyword}


def _location_candidates(text: str) -> set[str]:
    candidates = set()
    for suffix in LOCATION_SUFFIXES:
        pattern = rf"[\u4e00-\u9fff]{{2,8}}{suffix}"
        candidates.update(re.findall(pattern, text))

    cleaned = set()
    for candidate in candidates:
        location = _clean_location_candidate(candidate)
        if location:
            cleaned.add(location)
    return cleaned


def _clean_location_candidate(candidate: str) -> str:
    location = candidate.strip("，。、；：！？,.!?;:（）()《》“”\"'、的")
    for prefix in LOCATION_ACTION_PREFIXES:
        prefix_index = location.rfind(prefix)
        if prefix_index != -1 and len(location) > prefix_index + len(prefix) + 1:
            location = location[prefix_index + len(prefix) :]
            break
    location = location.lstrip("在从向往至到于")
    if len(location) < 2 or len(location) > 10:
        return ""
    if any(fragment in location for fragment in NON_LOCATION_FRAGMENTS):
        return ""
    if re.search(r"(说道|问道|想到|知道|看到|听到|觉得|似乎|已经|正在|开始)", location):
        return ""
    if not location.endswith(LOCATION_SUFFIXES):
        return ""
    return location


def _chapter_number(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        if match:
            return int(match.group(0))
    return 0


def _chapter_in_scope(chapter_number: int, scope: dict[str, Any]) -> bool:
    if not chapter_number:
        return True
    up_to_chapter = scope.get("up_to_chapter")
    return up_to_chapter is None or chapter_number <= up_to_chapter


def _scoped_chapters(chapter_numbers: list[int], scope: dict[str, Any]) -> list[int]:
    return [
        chapter_number
        for chapter_number in chapter_numbers
        if chapter_number and _chapter_in_scope(chapter_number, scope)
    ]


def _relation_chapter(
    source: str,
    target: str,
    edge_data: dict[str, Any],
    graph: nx.MultiDiGraph,
) -> int:
    edge_chapter = _chapter_number(edge_data.get("chapter"))
    if edge_chapter:
        return edge_chapter
    target_chapter = _chapter_number(target)
    if target_chapter:
        return target_chapter
    source_chapter = _chapter_number(graph.nodes[source].get("chapter_id"))
    if source_chapter:
        return source_chapter
    return _chapter_number(graph.nodes[target].get("chapter_id"))


def _chapter_list(chapter_numbers: list[int]) -> str:
    return "、".join(f"第 {chapter} 章" for chapter in chapter_numbers)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def _issue(
    category: str,
    issue_type: str,
    severity: str,
    message: str,
    chapter_number: int | None = None,
    evidence: Any | None = None,
) -> dict[str, Any]:
    issue = {
        "category": category,
        "type": issue_type,
        "severity": severity,
        "message": message,
    }
    if chapter_number is not None:
        issue["chapter_number"] = chapter_number
    if evidence is not None:
        issue["evidence"] = evidence
    return issue


def _summarize(issues: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total": len(issues),
        "by_severity": dict(Counter(issue["severity"] for issue in issues)),
        "by_category": dict(Counter(issue["category"] for issue in issues)),
    }


def _score(issues: list[dict[str, Any]]) -> int:
    penalty = 0
    weights = {"high": 18, "medium": 9, "low": 4}
    for issue in issues:
        penalty += weights.get(issue["severity"], 5)
    return max(0, 100 - penalty)
