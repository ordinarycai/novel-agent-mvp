"""Command-line entry point for the novel agent MVP."""

from __future__ import annotations

import argparse
import json

from consistency_checker import check_consistency
from context_manager import build_context_for_chapter
from evaluator import evaluate_novel
from extractor import apply_facts_to_graph, extract_facts_from_chapter
from graph_memory import (
    add_character,
    add_location,
    get_related_context,
    load_graph,
    save_graph,
)
from llm_client import call_llm, list_supported_providers
from planner import plan_chapter
from schemas import Chapter, Character, Location, NovelProfile
from storage import (
    create_novel,
    get_chapter,
    get_chapter_by_number,
    get_recent_chapters,
    list_novels,
    save_chapter,
    save_chapter_outline,
    save_chapter_summary,
)
from writer import (
    rewrite_chapter_with_recommendations,
    write_chapter as generate_chapter,
)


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
    print(f"已创建小说：{novel.title}（{novel.novel_id}）")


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
    print(f"已添加角色：{character.name}")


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
    print(f"已添加地点：{location.name}")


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
    print(f"已保存大纲：第 {chapter.chapter_number} 章 {chapter.title}")


def command_write_chapter(args: argparse.Namespace) -> None:
    result = write_chapter_flow(
        args.novel_id,
        args.chapter_number,
        related_entities=_split_entities(args.entities),
        graph_depth=args.depth,
    )
    print(result["content"])
    if result.get("rewrite_applied"):
        print("\n测评修订：已根据写作建议自动重写本章一次。")
    if result["consistency"]["has_conflict"]:
        print("\n一致性提醒：")
        for conflict in result["consistency"]["conflicts"]:
            print(f"- {conflict['type']}: {conflict['message']}")
    else:
        print("\n一致性提醒：无")


def command_summarize_chapter(args: argparse.Namespace) -> None:
    summary = summarize_chapter(args.novel_id, args.chapter_number)
    print(summary)


def command_extract_facts(args: argparse.Namespace) -> None:
    chapter = get_chapter_by_number(args.novel_id, args.chapter_number)
    if chapter is None:
        raise SystemExit("未找到章节")
    facts = extract_facts_from_chapter(chapter.content, chapter.chapter_number)
    apply_facts_to_graph(args.novel_id, facts)
    print(json.dumps(facts, ensure_ascii=False, indent=2))


def command_check_consistency(args: argparse.Namespace) -> None:
    result = check_consistency(args.novel_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_evaluate_novel(args: argparse.Namespace) -> None:
    result = evaluate_novel(
        args.novel_id,
        include_semantic=not args.rules_only,
        up_to_chapter=args.up_to_chapter,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_show_graph_context(args: argparse.Namespace) -> None:
    load_graph(args.novel_id)
    context = get_related_context(args.entity, depth=args.depth)
    print(context["text"])


def command_list_models(_args: argparse.Namespace) -> None:
    print("支持的模型供应商：")
    for provider in list_supported_providers():
        print(f"- {provider}")


def command_chat(_args: argparse.Namespace) -> None:
    run_chat_mode()


def run_demo() -> None:
    """Run the complete MVP flow with deterministic mock LLM output."""
    novel_id = "demo-cn-v3"
    create_novel(
        NovelProfile(
            novel_id=novel_id,
            title="演示小说",
            genre="悬疑奇幻",
            style="清晰、克制、有画面感",
            pov="第三人称有限视角",
            description="用于验证本地存储、图记忆和章节生成流程的最小演示小说。",
        )
    )

    load_graph(novel_id)
    add_character(
        Character(
            id="char-lin",
            name="林",
            role="主角",
            personality="好奇、谨慎",
            goal="找到第一条线索的来源",
            weakness="太容易相信书面记录",
            speaking_style="句子短，观察细致",
            status="活跃",
        )
    )
    add_character(
        Character(
            id="char-mara",
            name="玛拉",
            role="档案管理员",
            personality="戒备但善良",
            goal="保护档案馆",
            weakness="会隐瞒关键细节",
            speaking_style="精确而正式",
            status="活跃",
        )
    )
    add_location(
        Location(
            id="loc-archive",
            name="旧档案馆",
            type="档案馆",
            description="一座安静的旧档案馆，第一条线索在这里出现。",
            status="开放",
        )
    )
    save_graph(novel_id)

    chapter = _get_or_create_chapter(novel_id, 1, "小小的开端")
    chapter.outline = "介绍主角、旧档案馆和核心谜团。"
    save_chapter(chapter)
    save_chapter_outline(chapter.id, chapter.outline)

    result = write_chapter_flow(
        novel_id,
        1,
        related_entities=["林", "玛拉", "旧档案馆", "不该存在的日期"],
    )

    load_graph(novel_id)
    graph_context = get_related_context("林")
    recent_chapters = get_recent_chapters(novel_id, limit=1)

    print("演示流程完成")
    print("小说：演示小说")
    print(f"最近章节数：{len(recent_chapters)}")
    for recent_chapter in recent_chapters:
        print(f"{recent_chapter.chapter_number}. {recent_chapter.title}")
    print(graph_context["text"])
    print(f"章节规划场景数：{len(result['plan']['scenes'])}")
    print(f"生成正文字数：{len(result['content'])}")
    print(f"抽取事件数：{len(result['facts']['new_events'])}")
    print(f"人物更新数：{len(result['facts']['character_updates'])}")
    print(f"测评后是否自动重写：{'是' if result['rewrite_applied'] else '否'}")
    print(f"是否存在一致性冲突：{'是' if result['consistency']['has_conflict'] else '否'}")


def run_chat_mode() -> None:
    """Run interactive creation flows."""
    print("进入交互模式。直接回车会使用默认值；输入 q 可退出。")
    mode = _choose_creation_mode()
    if mode == "1":
        run_inspiration_mode()
        return
    if mode == "2":
        run_longform_mode()
        return
    if mode == "3":
        run_editor_mode()
        return
    print("未识别的模式，已退出。")


def _choose_creation_mode() -> str:
    print("\n请选择创作模式：")
    print("1. 灵感辅助型：生成题材创意、世界观、人设、冲突、大纲、转折、章节标题")
    print("2. 长篇协作型：持续维护设定、剧情进度、章节续写和一致性检查")
    print("3. 编辑审稿型：润色文笔、检查节奏/动机/逻辑、优化对白、强化重点")
    return _ask("输入模式编号", "2")


def run_inspiration_mode() -> None:
    """Generate idea material before a novel project is fully created."""
    print("\n灵感辅助型")
    seed = _ask("你已有的灵感或关键词", "旧档案馆、隐藏日期、失落记忆")
    genre = _ask("偏好的题材", "悬疑奇幻")
    focus = _ask(
        "重点生成什么",
        "题材创意、世界观、人设、冲突、大纲、情节转折、章节标题",
    )
    prompt = f"""
INSPIRATION_ASSISTANT

请用中文帮助用户做小说灵感发散。

已有灵感：{seed}
题材偏好：{genre}
重点需求：{focus}

请输出：
1. 题材创意
2. 世界观
3. 人设
4. 核心冲突
5. 大纲
6. 情节转折
7. 章节标题
""".strip()
    result = call_llm(
        prompt,
        system_prompt="你是中文小说灵感顾问，输出要具体、可直接用于创作。",
    )
    print("\n灵感方案：")
    print(result)


def run_longform_mode() -> None:
    """Run the long-form collaborative writing flow."""
    print("\n长篇协作型")
    novel_id = _chat_choose_or_create_novel()
    if not novel_id:
        print("已退出。")
        return

    load_graph(novel_id)
    related_entities = []

    print("\n先添加角色。角色名留空则结束角色录入。")
    while True:
        name = _ask("角色名", "")
        if not name:
            break
        character = Character(
            id=_slug(name),
            name=name,
            role=_ask("角色定位", "角色"),
            personality=_ask("性格", ""),
            goal=_ask("目标", ""),
            weakness=_ask("弱点", ""),
            speaking_style=_ask("说话风格", ""),
            status=_ask("状态", "活跃"),
        )
        add_character(character)
        related_entities.append(name)
        print(f"已添加角色：{name}")

    print("\n再添加地点。地点名留空则结束地点录入。")
    while True:
        name = _ask("地点名", "")
        if not name:
            break
        location = Location(
            id=_slug(name),
            name=name,
            type=_ask("地点类型", "地点"),
            description=_ask("地点描述", ""),
            status=_ask("地点状态", "可用"),
        )
        add_location(location)
        related_entities.append(name)
        print(f"已添加地点：{name}")
    save_graph(novel_id)

    chapter_number = _ask_int("\n要创作第几章", 1)
    chapter_title = _ask("章节标题", f"第 {chapter_number} 章")
    outline = _ask_required("章节大纲")
    chapter = _get_or_create_chapter(novel_id, chapter_number, chapter_title)
    chapter.title = chapter_title
    chapter.outline = outline
    save_chapter(chapter)
    save_chapter_outline(chapter.id, outline)
    print(f"已保存大纲：第 {chapter_number} 章 {chapter_title}")

    extra_entities = _split_entities(_ask("还要关注哪些实体？用逗号分隔", ""))
    related_entities.extend(extra_entities)

    if not _ask_yes_no("现在生成这一章吗", default=True):
        print("已保存设定和大纲。之后可用 write_chapter 命令继续生成。")
        return

    result = write_chapter_flow(
        novel_id,
        chapter_number,
        related_entities=_dedupe(related_entities),
    )
    print("\n生成的章节正文：")
    print(result["content"])
    if result.get("rewrite_applied"):
        print("\n测评修订：已根据写作建议自动重写本章一次。")
    print("\n章节摘要：")
    print(result["summary"])

    if result["consistency"]["has_conflict"]:
        print("\n一致性提醒：")
        for conflict in result["consistency"]["conflicts"]:
            print(f"- {conflict['type']}：{conflict['message']}")
    else:
        print("\n一致性提醒：无")

    if related_entities:
        load_graph(novel_id)
        print("\n相关图记忆：")
        print(get_related_context(related_entities[0])["text"])


def run_editor_mode() -> None:
    """Review or rewrite existing prose according to the user's focus."""
    print("\n编辑审稿型")
    print("请粘贴要修改的内容。输入单独一行 END 结束。")
    content = _read_multiline_until_end()
    if not content:
        print("没有收到文本，已退出。")
        return
    focus = _ask(
        "本次重点",
        "润色文笔、检查节奏、检查人物动机、检查逻辑漏洞、优化对白、增强画面感",
    )
    prompt = f"""
EDITOR_REVIEW

请用中文审稿并修改下面的小说片段。

用户重点：{focus}

原文：
{content}

请输出：
1. 修改建议
2. 发现的问题
3. 可直接替换的润色版本或示例段落
""".strip()
    result = call_llm(
        prompt,
        system_prompt="你是中文小说编辑，反馈要具体、克制、可执行。",
    )
    print("\n审稿结果：")
    print(result)


def _chat_choose_or_create_novel() -> str:
    novels = list_novels()
    if novels:
        print("\n已有小说：")
        for index, novel in enumerate(novels, start=1):
            print(f"{index}. {novel.title}（{novel.novel_id}）")
    choice = _ask("输入已有 novel_id，或输入 new 创建新小说", "new")
    if choice == "q":
        return ""
    if choice != "new":
        return choice

    novel_id = _ask_required("新小说 ID，例如 book_001")
    title = _ask_required("小说标题")
    novel = NovelProfile(
        novel_id=novel_id,
        title=title,
        genre=_ask("类型", "未分类"),
        style=_ask("风格", "清晰、有画面感"),
        pov=_ask("视角", "第三人称有限视角"),
        description=_ask("一句话简介", ""),
    )
    create_novel(novel)
    print(f"已创建小说：{title}（{novel_id}）")
    return novel_id


def write_chapter_flow(
    novel_id: str,
    chapter_number: int,
    related_entities: list[str] | None = None,
    graph_depth: int | None = None,
) -> dict:
    """Plan, write, evaluate, optionally rewrite, extract facts, and check consistency."""
    chapter = get_chapter_by_number(novel_id, chapter_number)
    if chapter is None:
        raise SystemExit("未找到章节大纲")

    context = build_context_for_chapter(
        novel_id,
        chapter_number,
        related_entities=related_entities,
        graph_depth=graph_depth,
    )
    chapter_plan = plan_chapter(context)
    content = generate_chapter(chapter_plan, context)
    chapter.content = content
    save_chapter(chapter)

    evaluation = evaluate_novel(
        novel_id,
        include_semantic=True,
        up_to_chapter=chapter_number,
    )
    pre_rewrite_evaluation = evaluation
    rewrite_applied = False
    rewrite_evaluation = None
    if _should_rewrite_from_evaluation(evaluation):
        content = rewrite_chapter_with_recommendations(
            content,
            chapter_plan,
            context,
            evaluation,
        )
        chapter.content = content
        save_chapter(chapter)
        rewrite_applied = True
        rewrite_evaluation = evaluate_novel(
            novel_id,
            include_semantic=True,
            up_to_chapter=chapter_number,
        )
        evaluation = rewrite_evaluation

    summary = summarize_chapter(novel_id, chapter_number)
    facts = extract_facts_from_chapter(content, chapter_number)
    apply_facts_to_graph(novel_id, facts)
    consistency = check_consistency(novel_id)
    final_evaluation = evaluate_novel(
        novel_id,
        include_semantic=True,
        up_to_chapter=chapter_number,
    )
    return {
        "chapter": chapter,
        "plan": chapter_plan,
        "content": content,
        "summary": summary,
        "facts": facts,
        "consistency": consistency,
        "evaluation": final_evaluation,
        "pre_rewrite_evaluation": pre_rewrite_evaluation,
        "post_rewrite_evaluation": rewrite_evaluation,
        "rewrite_applied": rewrite_applied,
    }


def summarize_chapter(novel_id: str, chapter_number: int) -> str:
    chapter = get_chapter_by_number(novel_id, chapter_number)
    if chapter is None:
        raise SystemExit("未找到章节")
    prompt = f"""
SUMMARIZE_CHAPTER

请用中文把本章总结为 1-3 句话，供后续上下文使用。保持简洁。

第 {chapter.chapter_number} 章：{chapter.title}

{chapter.content}
""".strip()
    summary = call_llm(prompt).strip()
    save_chapter_summary(chapter.id, summary)
    return summary


def _should_rewrite_from_evaluation(evaluation: dict) -> bool:
    semantic_review = evaluation.get("semantic_review") or {}
    if not semantic_review.get("has_conflict"):
        return False
    return bool(semantic_review.get("writing_recommendations"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="小说创作 Agent MVP")
    subparsers = parser.add_subparsers(dest="command")

    create_parser = subparsers.add_parser("create_novel", help="创建小说")
    create_parser.add_argument("novel_id")
    create_parser.add_argument("title")
    create_parser.add_argument("--genre", default="unknown")
    create_parser.add_argument("--style", default="clean and direct")
    create_parser.add_argument("--pov", default="third person limited")
    create_parser.add_argument("--description", default="")
    create_parser.set_defaults(func=command_create_novel)

    character_parser = subparsers.add_parser("add_character", help="添加角色")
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

    location_parser = subparsers.add_parser("add_location", help="添加地点")
    location_parser.add_argument("novel_id")
    location_parser.add_argument("name")
    location_parser.add_argument("--location-id", default="")
    location_parser.add_argument("--type", default="unknown")
    location_parser.add_argument("--description", default="")
    location_parser.add_argument("--status", default="active")
    location_parser.set_defaults(func=command_add_location)

    outline_parser = subparsers.add_parser("add_outline", help="保存章节大纲")
    outline_parser.add_argument("novel_id")
    outline_parser.add_argument("chapter_number", type=int)
    outline_parser.add_argument("outline")
    outline_parser.add_argument("--title", default="")
    outline_parser.set_defaults(func=command_add_outline)

    write_parser = subparsers.add_parser("write_chapter", help="生成章节正文")
    write_parser.add_argument("novel_id")
    write_parser.add_argument("chapter_number", type=int)
    write_parser.add_argument("--entities", default="")
    write_parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="限制写作上下文中的图谱跳数；默认不限制",
    )
    write_parser.set_defaults(func=command_write_chapter)

    summarize_parser = subparsers.add_parser(
        "summarize_chapter", help="总结章节"
    )
    summarize_parser.add_argument("novel_id")
    summarize_parser.add_argument("chapter_number", type=int)
    summarize_parser.set_defaults(func=command_summarize_chapter)

    extract_parser = subparsers.add_parser("extract_facts", help="抽取结构化事实")
    extract_parser.add_argument("novel_id")
    extract_parser.add_argument("chapter_number", type=int)
    extract_parser.set_defaults(func=command_extract_facts)

    check_parser = subparsers.add_parser(
        "check_consistency", help="检查图记忆一致性"
    )
    check_parser.add_argument("novel_id")
    check_parser.set_defaults(func=command_check_consistency)

    evaluate_parser = subparsers.add_parser(
        "evaluate_novel", help="规则初筛后调用大模型做语义化测评"
    )
    evaluate_parser.add_argument("novel_id")
    evaluate_parser.add_argument(
        "--rules-only",
        action="store_true",
        help="只运行规则初筛，不调用语义测评 Agent",
    )
    evaluate_parser.add_argument(
        "--up-to-chapter",
        type=int,
        default=None,
        help="只严格测评到指定章节；后续只有大纲的章节视为待写作",
    )
    evaluate_parser.set_defaults(func=command_evaluate_novel)

    context_parser = subparsers.add_parser(
        "show_graph_context", help="显示图记忆上下文"
    )
    context_parser.add_argument("novel_id")
    context_parser.add_argument("entity")
    context_parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="限制图谱跳数；默认不限制，返回完整连通子图",
    )
    context_parser.set_defaults(func=command_show_graph_context)

    models_parser = subparsers.add_parser(
        "list_models", help="列出支持的模型供应商"
    )
    models_parser.set_defaults(func=command_list_models)

    chat_parser = subparsers.add_parser("chat", help="进入交互式问答创作模式")
    chat_parser.set_defaults(func=command_chat)

    demo_parser = subparsers.add_parser("demo", help="运行 MVP 演示")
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
        title=title or f"第 {chapter_number} 章",
        outline="",
        content="",
        summary="",
    )
    save_chapter(chapter)
    return chapter


def _split_entities(raw_entities: str) -> list[str]:
    return [item.strip() for item in raw_entities.split(",") if item.strip()]


def _ask(label: str, default: str = "") -> str:
    prompt = f"{label}"
    if default:
        prompt += f" [{default}]"
    prompt += "："
    value = input(prompt).strip()
    if value == "q":
        raise SystemExit("已退出。")
    return value or default


def _ask_required(label: str) -> str:
    while True:
        value = _ask(label)
        if value:
            return value
        print("这个字段不能为空。")


def _ask_int(label: str, default: int) -> int:
    while True:
        raw_value = _ask(label, str(default))
        try:
            return int(raw_value)
        except ValueError:
            print("请输入数字。")


def _ask_yes_no(label: str, default: bool) -> bool:
    default_text = "Y/n" if default else "y/N"
    raw_value = input(f"{label}？[{default_text}]：").strip().lower()
    if not raw_value:
        return default
    return raw_value in {"y", "yes", "是", "好", "好的"}


def _read_multiline_until_end() -> str:
    lines = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def _slug(value: str) -> str:
    return value.lower().replace(" ", "-").replace("_", "-")


if __name__ == "__main__":
    main()
