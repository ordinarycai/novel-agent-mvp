"""NetworkX graph memory for story facts and relationships."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph

from schemas import Character, Event, Location, PlotThread


GRAPH_DIR = Path("data/graphs")

NODE_TYPE_LABELS = {
    "Character": "角色",
    "Location": "地点",
    "Event": "事件",
    "TimePoint": "时间点",
    "Chapter": "章节",
    "PlotThread": "伏笔/支线",
    "Knowledge": "知识",
}

RELATION_TYPE_LABELS = {
    "PARTICIPATED_IN": "参与",
    "HAPPENED_AT": "发生时间",
    "HAPPENED_IN": "发生地点",
    "BELONGS_TO_CHAPTER": "所属章节",
    "LOCATED_AT": "位于",
    "KNOWS": "知道",
    "INTRODUCED_IN": "引入于",
    "RESOLVED_IN": "回收于",
    "RELATED_TO": "相关",
    "REVEALS": "揭示",
    "FORESHADOWS": "暗示",
    "CAUSES": "导致",
    "MOTIVATES": "驱动",
    "CONFLICTS_WITH": "矛盾于",
    "PROGRESSES": "推进",
    "SUPPORTS": "支持",
}

_graph: nx.MultiDiGraph | None = None
_current_novel_id: str | None = None


def load_graph(novel_id: str) -> nx.MultiDiGraph:
    """Load a novel graph from disk, or create an empty graph."""
    global _current_novel_id, _graph

    graph_path = _graph_path(novel_id)
    if graph_path.exists():
        try:
            with graph_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            if "links" not in data and "edges" in data:
                data["links"] = data["edges"]
            _graph = json_graph.node_link_graph(data, directed=True, multigraph=True)
        except json.JSONDecodeError:
            _graph = nx.MultiDiGraph()
    else:
        _graph = nx.MultiDiGraph()

    _current_novel_id = novel_id
    return _graph


def save_graph(novel_id: str | None = None) -> None:
    """Save the current graph to disk."""
    graph = _get_graph()
    target_novel_id = novel_id or _current_novel_id
    if target_novel_id is None:
        raise ValueError("No novel_id provided and no graph has been loaded.")

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    _dedupe_edges(graph)
    data = json_graph.node_link_data(graph)
    with _graph_path(target_novel_id).open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def add_character(character: Character) -> None:
    """Add or update a character fact node."""
    graph = _get_graph()
    data = asdict(character)
    data["schema_id"] = data.pop("id")
    data["type"] = "Character"
    graph.add_node(character.name, **data)


def add_location(location: Location) -> None:
    """Add or update a location fact node."""
    graph = _get_graph()
    data = asdict(location)
    data["schema_id"] = data.pop("id")
    data["location_type"] = data.pop("type")
    data["type"] = "Location"
    graph.add_node(location.name, **data)


def add_event(event: Event) -> None:
    """Add an event node and its core factual relations."""
    graph = _get_graph()
    data = asdict(event)
    data["schema_id"] = data.pop("id")
    data["type"] = "Event"
    graph.add_node(event.name, **data)

    if event.time_point:
        _ensure_node(event.time_point, "TimePoint", name=event.time_point)
        add_relation(event.name, event.time_point, "HAPPENED_AT")
    if event.location:
        _ensure_node(event.location, "Location", name=event.location)
        add_relation(event.name, event.location, "HAPPENED_IN")
    if event.chapter_id:
        _ensure_node(event.chapter_id, "Chapter", name=event.chapter_id)
        add_relation(event.name, event.chapter_id, "BELONGS_TO_CHAPTER")
    for participant in event.participants:
        _ensure_node(participant, "Character", name=participant)
        add_relation(participant, event.name, "PARTICIPATED_IN")


def add_plot_thread(plot_thread: PlotThread) -> None:
    """Add or update a plot thread fact node."""
    graph = _get_graph()
    data = asdict(plot_thread)
    data["schema_id"] = data.pop("id")
    data["type"] = "PlotThread"
    graph.add_node(plot_thread.name, **data)

    if plot_thread.introduced_chapter is not None:
        chapter_id = _chapter_node_id(plot_thread.introduced_chapter)
        _ensure_node(chapter_id, "Chapter", name=chapter_id)
        add_relation(plot_thread.name, chapter_id, "INTRODUCED_IN")
    if plot_thread.resolved_chapter is not None:
        chapter_id = _chapter_node_id(plot_thread.resolved_chapter)
        _ensure_node(chapter_id, "Chapter", name=chapter_id)
        add_relation(plot_thread.name, chapter_id, "RESOLVED_IN")


def add_knowledge(name: str, description: str) -> None:
    """Add or update a knowledge fact node."""
    graph = _get_graph()
    graph.add_node(name, type="Knowledge", name=name, description=description)


def add_relation(
    source: str,
    target: str,
    relation_type: str,
    properties: dict[str, Any] | None = None,
) -> None:
    """Add a typed relationship between two fact nodes."""
    graph = _get_graph()
    source_id = _resolve_node(source)
    target_id = _resolve_node(target)
    if source_id is None:
        _ensure_node(source, "Knowledge", name=source)
        source_id = source
    if target_id is None:
        _ensure_node(target, "Knowledge", name=target)
        target_id = target

    edge_data = {"relation_type": relation_type}
    if properties:
        edge_data.update(properties)
    for _, existing_target, existing_data in graph.out_edges(source_id, data=True):
        if (
            existing_target == target_id
            and existing_data.get("relation_type") == relation_type
            and _edge_properties(existing_data) == _edge_properties(edge_data)
        ):
            return
    graph.add_edge(source_id, target_id, **edge_data)


def get_related_context(entity_name: str, depth: int | None = None) -> dict[str, Any]:
    """Return prompt-friendly context near an entity.

    When depth is None, return the full connected component around the entity so
    multi-hop story facts can chain together without an artificial cutoff.
    """
    graph = _get_graph()
    center = _resolve_node(entity_name)
    if center is None:
        return {
            "entity": entity_name,
            "nodes": [],
            "relations": [],
            "text": f"未找到 {entity_name} 的图记忆上下文。",
        }

    undirected = graph.to_undirected()
    if depth is None:
        node_ids = nx.node_connected_component(undirected, center)
    else:
        distances = nx.single_source_shortest_path_length(
            undirected,
            center,
            cutoff=depth,
        )
        node_ids = set(distances)

    nodes = [_prompt_node(node_id, graph.nodes[node_id]) for node_id in node_ids]
    relations = []
    seen_relations = set()
    for source, target, edge_data in graph.edges(data=True):
        if source in node_ids and target in node_ids:
            relation_key = (
                source,
                target,
                edge_data["relation_type"],
                tuple(sorted(_edge_properties(edge_data).items())),
            )
            if relation_key in seen_relations:
                continue
            seen_relations.add(relation_key)
            relations.append(
                {
                    "source": source,
                    "target": target,
                    "relation_type": edge_data["relation_type"],
                    "properties": _edge_properties(edge_data),
                }
            )
    relations = sorted(
        relations,
        key=lambda relation: (
            str(relation["source"]),
            str(relation["relation_type"]),
            str(relation["target"]),
            json.dumps(relation["properties"], ensure_ascii=False, sort_keys=True),
        ),
    )

    lines = [f"{center} 的图记忆上下文："]
    for node in sorted(nodes, key=lambda item: (item["type"], item["name"])):
        detail = node.get("description") or node.get("summary") or node.get("status") or ""
        node_type = NODE_TYPE_LABELS.get(node["type"], node["type"])
        lines.append(f"- {node_type} {_display_name(node['name'])}：{detail}".rstrip())
    for relation in relations:
        relation_type = RELATION_TYPE_LABELS.get(
            relation["relation_type"], relation["relation_type"]
        )
        lines.append(
            "- "
            f"{_display_name(relation['source'])} --{relation_type}--> "
            f"{_display_name(relation['target'])}"
        )

    return {
        "entity": center,
        "nodes": nodes,
        "relations": relations,
        "text": "\n".join(lines),
    }


def get_character_state(character_name: str) -> dict[str, Any] | None:
    """Return the current known state for a character."""
    graph = _get_graph()
    node_id = _resolve_node(character_name)
    if node_id is None:
        return None

    node = graph.nodes[node_id]
    if node.get("type") != "Character":
        return None

    state = dict(node)
    state["name"] = node_id
    state["locations"] = []
    state["knowledge"] = []
    for _, target, edge_data in graph.out_edges(node_id, data=True):
        if edge_data["relation_type"] == "LOCATED_AT":
            state["locations"].append(
                {
                    "location": target,
                    "time_point": edge_data.get("time_point"),
                }
            )
        elif edge_data["relation_type"] == "KNOWS":
            state["knowledge"].append(target)
    return state


def get_events_by_chapter(chapter_id: str) -> list[dict[str, Any]]:
    """Return event facts that belong to a chapter."""
    graph = _get_graph()
    events = []
    for node_id, node_data in graph.nodes(data=True):
        if node_data.get("type") != "Event":
            continue
        belongs_by_field = node_data.get("chapter_id") == chapter_id
        belongs_by_edge = any(
            target == chapter_id and edge_data["relation_type"] == "BELONGS_TO_CHAPTER"
            for _, target, edge_data in graph.out_edges(node_id, data=True)
        )
        if belongs_by_field or belongs_by_edge:
            events.append(_prompt_node(node_id, node_data))
    return events


def update_character_location(
    character_name: str, location_name: str, time_point: str
) -> None:
    """Record where a character is at a time point."""
    graph = _get_graph()
    _ensure_node(character_name, "Character", name=character_name)
    _ensure_node(location_name, "Location", name=location_name)
    _ensure_node(time_point, "TimePoint", name=time_point)

    graph.nodes[character_name]["current_location"] = location_name
    graph.nodes[character_name]["current_time_point"] = time_point
    add_relation(
        character_name,
        location_name,
        "LOCATED_AT",
        {"time_point": time_point},
    )


def add_character_knowledge(character_name: str, knowledge_name: str) -> None:
    """Record that a character knows a fact."""
    _ensure_node(character_name, "Character", name=character_name)
    _ensure_node(knowledge_name, "Knowledge", name=knowledge_name)
    add_relation(character_name, knowledge_name, "KNOWS")


def mark_plot_thread_resolved(plot_thread_name: str, chapter_id: str) -> None:
    """Mark a plot thread as resolved in a chapter."""
    graph = _get_graph()
    _ensure_node(plot_thread_name, "PlotThread", name=plot_thread_name)
    _ensure_node(chapter_id, "Chapter", name=chapter_id)
    graph.nodes[plot_thread_name]["status"] = "resolved"
    graph.nodes[plot_thread_name]["resolved_chapter"] = chapter_id
    add_relation(plot_thread_name, chapter_id, "RESOLVED_IN")


def _get_graph() -> nx.MultiDiGraph:
    global _graph
    if _graph is None:
        _graph = nx.MultiDiGraph()
    return _graph


def _graph_path(novel_id: str) -> Path:
    return GRAPH_DIR / f"{novel_id}.json"


def _ensure_node(node_id: str, node_type: str, **attributes: Any) -> None:
    graph = _get_graph()
    if node_id in graph:
        graph.nodes[node_id].setdefault("type", node_type)
        graph.nodes[node_id].update(attributes)
        return
    graph.add_node(node_id, type=node_type, **attributes)


def _resolve_node(name_or_id: str) -> str | None:
    graph = _get_graph()
    if name_or_id in graph:
        return name_or_id
    for node_id, node_data in graph.nodes(data=True):
        if node_data.get("name") == name_or_id or node_data.get("schema_id") == name_or_id:
            return node_id
    return None


def _prompt_node(node_id: str, node_data: dict[str, Any]) -> dict[str, Any]:
    skipped_keys = {"schema_id", "participants"}
    prompt_data = {
        key: value
        for key, value in node_data.items()
        if key not in skipped_keys and _is_prompt_safe(value)
    }
    prompt_data.setdefault("name", node_id)
    prompt_data["id"] = node_id
    return prompt_data


def _edge_properties(edge_data: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in edge_data.items()
        if key != "relation_type" and _is_prompt_safe(value)
    }


def _display_name(name: str) -> str:
    if name.startswith("chapter-") and name.removeprefix("chapter-").isdigit():
        return f"第 {name.removeprefix('chapter-')} 章"
    return name


def _chapter_node_id(chapter: int | str) -> str:
    chapter_text = str(chapter)
    if chapter_text.startswith("chapter-"):
        return chapter_text
    return f"chapter-{chapter_text}"


def _dedupe_edges(graph: nx.MultiDiGraph) -> None:
    seen_edges = set()
    duplicate_edges = []
    for source, target, key, edge_data in graph.edges(keys=True, data=True):
        edge_key = (
            source,
            target,
            edge_data["relation_type"],
            tuple(sorted(_edge_properties(edge_data).items())),
        )
        if edge_key in seen_edges:
            duplicate_edges.append((source, target, key))
            continue
        seen_edges.add(edge_key)
    for source, target, key in duplicate_edges:
        graph.remove_edge(source, target, key)


def _is_prompt_safe(value: Any) -> bool:
    if isinstance(value, str):
        return len(value) <= 500
    if isinstance(value, (int, float, bool)) or value is None:
        return True
    if isinstance(value, list):
        return all(isinstance(item, str) and len(item) <= 120 for item in value)
    return False
