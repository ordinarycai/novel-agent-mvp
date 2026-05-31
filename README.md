# Novel Agent MVP

A Python command-line MVP for a novel-writing Agent. It keeps chapter prose in
SQLite, keeps long-term story facts in a NetworkX graph, and routes all LLM-like
behavior through `llm_client.py`. The first version is mock-first, so the demo
runs without an API key.

## Project Structure

- `main.py`: command-line entry point and end-to-end chapter workflow.
- `schemas.py`: dataclasses for novels, chapters, characters, locations, events, and plot threads.
- `storage.py`: SQLite storage for novels, chapter outlines, chapter content, and summaries.
- `graph_memory.py`: NetworkX graph memory for factual story relationships.
- `context_manager.py`: prompt context assembly without loading all chapter prose.
- `planner.py`: chapter planning JSON generation.
- `writer.py`: scene-by-scene chapter drafting.
- `extractor.py`: fact extraction from generated chapter prose.
- `consistency_checker.py`: graph-based continuity checks.
- `llm_client.py`: single boundary for mock and future real LLM calls.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run Demo

```bash
python main.py demo
```

The demo creates a novel, adds two characters and one location, saves a first
chapter outline, generates the chapter, summarizes it, extracts facts, updates
graph memory, shows character context, and runs consistency checks.

## CLI Commands

```bash
python main.py create_novel demo "Demo Novel" --genre "speculative fiction"
python main.py add_character demo Lin --role protagonist --status active
python main.py add_location demo "Old Archive" --type library
python main.py add_outline demo 1 "Introduce the protagonist and the central mystery." --title "A Small Beginning"
python main.py write_chapter demo 1 --entities "Lin,Old Archive"
python main.py summarize_chapter demo 1
python main.py extract_facts demo 1
python main.py check_consistency demo
python main.py show_graph_context demo Lin
```

## Design Constraints

- Python only.
- Command-line only; no Web UI.
- SQLite stores prose, outlines, and summaries.
- NetworkX stores facts and relationships, not full chapter prose.
- No Neo4j in the MVP.
- All LLM calls go through `llm_client.py`.
- Without an API key, mock responses keep the demo runnable.

## Future Extensions

- Replace mock LLM behavior inside `llm_client.py` with a real provider.
- Add tests around storage, graph updates, extraction fallback, and consistency checks.
- Improve fact extraction with stricter schemas and validation.
- Add chapter revision commands that use consistency warnings.
- Add import/export for project data while keeping SQLite and NetworkX as the MVP stores.
