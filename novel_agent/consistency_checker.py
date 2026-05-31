"""Consistency checking module for graph-based story consistency."""

from __future__ import annotations

from typing import Any

import networkx as nx

from graph_memory import load_graph


def check_consistency(novel_id: str) -> dict[str, Any]:
    """Run all graph-based consistency checks for a novel."""
    graph = load_graph(novel_id)
    conflicts = []
    conflicts.extend(check_character_location_conflicts(graph))
    conflicts.extend(check_dead_character_conflicts(graph))
    conflicts.extend(check_knowledge_conflicts(graph))
    conflicts.extend(check_plot_thread_conflicts(graph))
    conflicts.extend(check_event_location_conflicts(graph))
    return {
        "has_conflict": bool(conflicts),
        "conflicts": conflicts,
    }


def check_character_location_conflicts(
    graph: nx.MultiDiGraph,
) -> list[dict[str, Any]]:
    """A character cannot be in two locations at the same time point."""
    conflicts = []
    for character, data in graph.nodes(data=True):
        if data.get("type") != "Character":
            continue

        locations_by_time: dict[str, set[str]] = {}
        for _, location, edge_data in graph.out_edges(character, data=True):
            if edge_data.get("relation_type") != "LOCATED_AT":
                continue
            time_point = edge_data.get("time_point") or "unknown"
            locations_by_time.setdefault(time_point, set()).add(location)

        for time_point, locations in locations_by_time.items():
            if len(locations) <= 1:
                continue
            ordered_locations = sorted(locations)
            conflicts.append(
                {
                    "type": "location_conflict",
                    "message": (
                        f"{character} appears in multiple locations at "
                        f"{time_point}: {', '.join(ordered_locations)}."
                    ),
                    "related_nodes": [character, *ordered_locations],
                }
            )
    return conflicts


def check_dead_character_conflicts(graph: nx.MultiDiGraph) -> list[dict[str, Any]]:
    """A dead character should not participate in later/new events."""
    conflicts = []
    dead_statuses = {"dead", "deceased", "死亡", "已死亡"}
    for character, data in graph.nodes(data=True):
        if data.get("type") != "Character":
            continue
        status = str(data.get("status", "")).lower()
        if status not in dead_statuses:
            continue

        for _, event, edge_data in graph.out_edges(character, data=True):
            if edge_data.get("relation_type") != "PARTICIPATED_IN":
                continue
            conflicts.append(
                {
                    "type": "dead_character_conflict",
                    "message": f"{character} is marked dead but participates in {event}.",
                    "related_nodes": [character, event],
                }
            )
    return conflicts


def check_knowledge_conflicts(graph: nx.MultiDiGraph) -> list[dict[str, Any]]:
    """A character cannot know information before it becomes available."""
    conflicts = []
    for character, knowledge, edge_data in graph.edges(data=True):
        if edge_data.get("relation_type") != "KNOWS":
            continue
        if graph.nodes[character].get("type") != "Character":
            continue

        knowledge_data = graph.nodes[knowledge]
        introduced = _as_int(knowledge_data.get("introduced_chapter"))
        acquired = _as_int(edge_data.get("acquired_chapter"))
        if introduced and acquired and acquired < introduced:
            conflicts.append(
                {
                    "type": "knowledge_conflict",
                    "message": (
                        f"{character} knows {knowledge} in chapter {acquired}, "
                        f"before it is introduced in chapter {introduced}."
                    ),
                    "related_nodes": [character, knowledge],
                }
            )
    return conflicts


def check_plot_thread_conflicts(graph: nx.MultiDiGraph) -> list[dict[str, Any]]:
    """A plot thread should not be resolved in multiple chapters."""
    conflicts = []
    for thread, data in graph.nodes(data=True):
        if data.get("type") != "PlotThread":
            continue
        resolved_chapters = {
            target
            for _, target, edge_data in graph.out_edges(thread, data=True)
            if edge_data.get("relation_type") == "RESOLVED_IN"
        }
        node_resolved = data.get("resolved_chapter")
        if node_resolved is not None:
            resolved_chapters.add(str(node_resolved))
        if len(resolved_chapters) <= 1:
            continue
        ordered_chapters = sorted(resolved_chapters)
        conflicts.append(
            {
                "type": "plot_thread_conflict",
                "message": (
                    f"{thread} is resolved more than once: "
                    f"{', '.join(ordered_chapters)}."
                ),
                "related_nodes": [thread, *ordered_chapters],
            }
        )
    return conflicts


def check_event_location_conflicts(graph: nx.MultiDiGraph) -> list[dict[str, Any]]:
    """An event should not happen in multiple locations."""
    conflicts = []
    for event, data in graph.nodes(data=True):
        if data.get("type") != "Event":
            continue
        locations = {
            target
            for _, target, edge_data in graph.out_edges(event, data=True)
            if edge_data.get("relation_type") == "HAPPENED_IN"
        }
        node_location = data.get("location")
        if node_location:
            locations.add(str(node_location))
        if len(locations) <= 1:
            continue
        ordered_locations = sorted(locations)
        conflicts.append(
            {
                "type": "event_location_conflict",
                "message": (
                    f"{event} happens in multiple locations: "
                    f"{', '.join(ordered_locations)}."
                ),
                "related_nodes": [event, *ordered_locations],
            }
        )
    return conflicts


def _as_int(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return 0
