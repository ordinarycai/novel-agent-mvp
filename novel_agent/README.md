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
- `evaluator.py`: two-stage evaluation: rule-based screening first, then optional semantic LLM review.
- `llm_client.py`: single boundary and adapter for mock, OpenAI-compatible APIs, Anthropic, Gemini, and Ollama.

Graph memory stores both factual nodes and multi-hop relations. Extraction can
connect events, knowledge, plot threads, characters, and locations with relation
types such as `REVEALS`, `FORESHADOWS`, `CAUSES`, `MOTIVATES`, `PROGRESSES`, and
`CONFLICTS_WITH`.

Graph context queries return the full connected component by default, so related
facts can chain across many hops. Use `--depth` only when you want to limit the
context size:

```bash
python main.py show_graph_context demo 林
python main.py show_graph_context demo 林 --depth 2
```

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

After each chapter draft, the writing flow runs evaluation before fact
extraction. If semantic evaluation reports a conflict and provides
`writing_recommendations`, the chapter is rewritten once using those writing
recommendations. `code_recommendations` are kept for developer follow-up and are
not applied to prose.

## Two Usage Modes

The project supports both command mode and interactive mode.

Command mode is suitable for scripts and precise operations:

```bash
python main.py create_novel demo "演示小说" --genre "悬疑奇幻"
python main.py add_character demo 林 --role 主角
python main.py add_outline demo 1 "介绍主角、旧档案馆和核心谜团。" --title "小小的开端"
python main.py write_chapter demo 1 --entities "林,旧档案馆"
python main.py write_chapter demo 1 --entities "林,旧档案馆" --depth 2
```

Interactive mode is suitable for guided writing:

```bash
python main.py chat
```

In interactive mode, you can choose one of three creation modes:

1. 灵感辅助型
   Generate topic ideas, worldbuilding, character concepts, conflicts, outlines,
   plot twists, and chapter titles.

2. 长篇协作型
   Continuously write a long novel while maintaining character settings,
   worldbuilding, plot progress, chapter summaries, graph memory, and consistency
   checks.

3. 编辑审稿型
   Review existing prose, polish style, check pacing, character motivation,
   logic gaps, dialogue, emphasis, and imagery.

In long-form mode, the agent will ask you step by step:

- choose or create a novel
- add characters
- add locations
- enter a chapter title and outline
- choose whether to generate the chapter immediately
- show the generated chapter, summary, graph context, and consistency warnings

## CLI Commands

```bash
python main.py create_novel demo "演示小说" --genre "悬疑奇幻" --description "用于测试的小说"
python main.py add_character demo 林 --role 主角 --status 活跃
python main.py add_location demo 旧档案馆 --type 档案馆
python main.py add_outline demo 1 "介绍主角、旧档案馆和核心谜团。" --title "小小的开端"
python main.py write_chapter demo 1 --entities "林,旧档案馆"
python main.py summarize_chapter demo 1
python main.py extract_facts demo 1
python main.py check_consistency demo
python main.py evaluate_novel demo
python main.py evaluate_novel demo --rules-only
python main.py show_graph_context demo 林
python main.py list_models
python main.py chat
```

## Model Adapter

All model calls go through `llm_client.py`. If no provider or API key is
configured, the project uses deterministic mock output so the demo still works.

Basic mock mode:

```bash
export LLM_PROVIDER=mock
python main.py demo
```

OpenAI:

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY="your-api-key"
export LLM_MODEL="gpt-4o-mini"
python main.py write_chapter demo 1 --entities "林,旧档案馆"
```

OpenAI-compatible custom endpoint:

```bash
export LLM_PROVIDER=openai_compatible
export LLM_API_KEY="your-api-key"
export LLM_BASE_URL="https://your-provider.example.com/v1"
export LLM_MODEL="your-model"
```

Anthropic:

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY="your-api-key"
export LLM_MODEL="claude-3-5-haiku-latest"
```

Gemini:

```bash
export LLM_PROVIDER=gemini
export GEMINI_API_KEY="your-api-key"
export LLM_MODEL="gemini-1.5-flash"
```

Ollama local model:

```bash
export LLM_PROVIDER=ollama
export LLM_MODEL="llama3.1"
```

Built-in OpenAI-compatible provider names include:

```text
openai, openrouter, deepseek, qwen, moonshot, zhipu, baichuan, minimax,
doubao, siliconflow, groq, mistral, together, perplexity, xai
```

You can override any endpoint with `LLM_BASE_URL` and any model with
`LLM_MODEL`. Common tuning variables are `LLM_TEMPERATURE`, `LLM_TIMEOUT`, and
`LLM_MAX_TOKENS`.

For DeepSeek or other OpenAI-compatible providers, enable usage and cache debug
output with:

```bash
export LLM_CACHE_DEBUG=1
```

When the provider returns usage fields, the client prints values such as
`prompt_cache_hit_tokens` and `prompt_cache_miss_tokens` to stderr. Prompt
templates keep fixed instructions and JSON schemas before dynamic chapter
content so provider-side prefix caching has a better chance to hit.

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
