"""Shared data schemas for novels, chapters, outlines, summaries, and facts."""

from dataclasses import dataclass, field


@dataclass
class NovelProfile:
    novel_id: str
    title: str
    genre: str
    style: str
    pov: str
    description: str


@dataclass
class Character:
    id: str
    name: str
    role: str
    personality: str
    goal: str
    weakness: str
    speaking_style: str
    status: str


@dataclass
class Location:
    id: str
    name: str
    type: str
    description: str
    status: str


@dataclass
class Event:
    id: str
    name: str
    chapter_id: str
    time_point: str
    location: str
    participants: list[str] = field(default_factory=list)
    summary: str = ""
    result: str = ""


@dataclass
class Chapter:
    id: str
    novel_id: str
    chapter_number: int
    title: str
    outline: str
    content: str
    summary: str


@dataclass
class PlotThread:
    id: str
    name: str
    status: str
    introduced_chapter: int
    resolved_chapter: int | None
    description: str
