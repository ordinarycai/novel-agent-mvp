"""SQLite storage layer for novels, chapter text, summaries, and outlines."""

import sqlite3
from dataclasses import asdict
from pathlib import Path

from schemas import Chapter, NovelProfile


DEFAULT_DB_PATH = Path("data/novels.db")


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create the SQLite database and required tables if they do not exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with _connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS novels (
                novel_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                genre TEXT NOT NULL,
                style TEXT NOT NULL,
                pov TEXT NOT NULL,
                description TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chapters (
                id TEXT PRIMARY KEY,
                novel_id TEXT NOT NULL,
                chapter_number INTEGER NOT NULL,
                title TEXT NOT NULL,
                outline TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (novel_id) REFERENCES novels (novel_id),
                UNIQUE (novel_id, chapter_number)
            )
            """
        )


def create_novel(
    novel: NovelProfile, db_path: str | Path = DEFAULT_DB_PATH
) -> NovelProfile:
    """Create or update a novel profile."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO novels (
                novel_id, title, genre, style, pov, description
            )
            VALUES (
                :novel_id, :title, :genre, :style, :pov, :description
            )
            ON CONFLICT(novel_id) DO UPDATE SET
                title = excluded.title,
                genre = excluded.genre,
                style = excluded.style,
                pov = excluded.pov,
                description = excluded.description
            """,
            asdict(novel),
        )
    return novel


def get_novel(
    novel_id: str, db_path: str | Path = DEFAULT_DB_PATH
) -> NovelProfile | None:
    """Return a novel profile by id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM novels WHERE novel_id = ?",
            (novel_id,),
        ).fetchone()
    return _row_to_novel(row) if row else None


def list_novels(db_path: str | Path = DEFAULT_DB_PATH) -> list[NovelProfile]:
    """Return all novel profiles."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM novels
            ORDER BY novel_id
            """
        ).fetchall()
    return [_row_to_novel(row) for row in rows]


def save_chapter(chapter: Chapter, db_path: str | Path = DEFAULT_DB_PATH) -> Chapter:
    """Create or update a chapter, including outline, content, and summary."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chapters (
                id, novel_id, chapter_number, title, outline, content, summary
            )
            VALUES (
                :id, :novel_id, :chapter_number, :title, :outline, :content, :summary
            )
            ON CONFLICT(id) DO UPDATE SET
                novel_id = excluded.novel_id,
                chapter_number = excluded.chapter_number,
                title = excluded.title,
                outline = excluded.outline,
                content = excluded.content,
                summary = excluded.summary
            """,
            asdict(chapter),
        )
    return chapter


def get_chapter(
    chapter_id: str, db_path: str | Path = DEFAULT_DB_PATH
) -> Chapter | None:
    """Return a chapter by id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM chapters WHERE id = ?",
            (chapter_id,),
        ).fetchone()
    return _row_to_chapter(row) if row else None


def get_chapter_by_number(
    novel_id: str, chapter_number: int, db_path: str | Path = DEFAULT_DB_PATH
) -> Chapter | None:
    """Return a chapter by novel id and chapter number."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM chapters
            WHERE novel_id = ? AND chapter_number = ?
            """,
            (novel_id, chapter_number),
        ).fetchone()
    return _row_to_chapter(row) if row else None


def get_recent_chapters(
    novel_id: str, limit: int = 3, db_path: str | Path = DEFAULT_DB_PATH
) -> list[Chapter]:
    """Return recent chapters for a novel, ordered from newest to oldest."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM chapters
            WHERE novel_id = ?
            ORDER BY chapter_number DESC
            LIMIT ?
            """,
            (novel_id, limit),
        ).fetchall()
    return [_row_to_chapter(row) for row in rows]


def get_chapters(
    novel_id: str, db_path: str | Path = DEFAULT_DB_PATH
) -> list[Chapter]:
    """Return all chapters for a novel, ordered by chapter number."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM chapters
            WHERE novel_id = ?
            ORDER BY chapter_number
            """,
            (novel_id,),
        ).fetchall()
    return [_row_to_chapter(row) for row in rows]


def save_chapter_summary(
    chapter_id: str, summary: str, db_path: str | Path = DEFAULT_DB_PATH
) -> None:
    """Save a chapter summary."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE chapters SET summary = ? WHERE id = ?",
            (summary, chapter_id),
        )


def get_chapter_summaries(
    novel_id: str, db_path: str | Path = DEFAULT_DB_PATH
) -> list[tuple[int, str, str]]:
    """Return chapter number, title, and summary for a novel."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT chapter_number, title, summary
            FROM chapters
            WHERE novel_id = ?
            ORDER BY chapter_number
            """,
            (novel_id,),
        ).fetchall()
    return [(row["chapter_number"], row["title"], row["summary"]) for row in rows]


def save_chapter_outline(
    chapter_id: str, outline: str, db_path: str | Path = DEFAULT_DB_PATH
) -> None:
    """Save a chapter outline."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE chapters SET outline = ? WHERE id = ?",
            (outline, chapter_id),
        )


def get_chapter_outline(
    chapter_id: str, db_path: str | Path = DEFAULT_DB_PATH
) -> str | None:
    """Return a chapter outline by chapter id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT outline FROM chapters WHERE id = ?",
            (chapter_id,),
        ).fetchone()
    return row["outline"] if row else None


def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_novel(row: sqlite3.Row) -> NovelProfile:
    return NovelProfile(
        novel_id=row["novel_id"],
        title=row["title"],
        genre=row["genre"],
        style=row["style"],
        pov=row["pov"],
        description=row["description"],
    )


def _row_to_chapter(row: sqlite3.Row) -> Chapter:
    return Chapter(
        id=row["id"],
        novel_id=row["novel_id"],
        chapter_number=row["chapter_number"],
        title=row["title"],
        outline=row["outline"],
        content=row["content"],
        summary=row["summary"],
    )
