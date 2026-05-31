# AGENTS.md

## Project Goal

Build an MVP of a novel-writing Agent.

## Core Rules

- Implement the project in Python.
- The first version is command-line only. Do not build a Web UI.
- Use SQLite to store novels, chapter text, chapter summaries, and chapter outlines.
- Use NetworkX for graph-structured memory that stores factual relationships between characters, places, events, timelines, foreshadowing, and similar story facts.
- Do not put full chapter prose directly into the graph. The graph stores facts and relationships only.
- Route all LLM calls through `llm_client.py`.
- When no API key is available, use a mock LLM so the demo can still run.
- After completing each module, ensure `python main.py demo` or the relevant tests are not broken.
- Prioritize the smallest working end-to-end loop. Avoid over-design.

## Development Guidance

- Keep modules small and easy to run from the command line.
- Prefer simple, inspectable data models over premature abstractions.
- Add only the structure needed for the current MVP step.
- Preserve the demo path as the main health check for the project.
