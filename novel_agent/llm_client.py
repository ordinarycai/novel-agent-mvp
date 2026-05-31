"""LLM client boundary for the novel agent.

The MVP is mock-first. A real provider can be added later inside call_llm()
without changing planner, writer, extractor, or other modules.
"""

from __future__ import annotations

import json
import os
import re


def call_llm(prompt: str, system_prompt: str | None = None) -> str:
    """Call the configured LLM, falling back to mock behavior without an API key."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        return mock_llm_response(prompt)

    # Real model integration belongs here. Keeping this explicit makes the mock
    # path safe for demos while preserving one call boundary for future work.
    return mock_llm_response(prompt)


def mock_llm_response(prompt: str) -> str:
    """Return deterministic mock responses for planner and writer prompts."""
    if "SUMMARIZE_CHAPTER" in prompt:
        return (
            "Lin enters the Old Archive, receives a guarded hint from Mara, "
            "and discovers a hidden date in a misfiled document."
        )

    if "FACT_EXTRACTION_JSON" in prompt:
        facts = {
            "new_events": [
                {
                    "name": "Lin finds the misfiled clue",
                    "chapter": 1,
                    "time": "chapter-1 morning",
                    "location": "Old Archive",
                    "participants": ["Lin", "Mara"],
                    "summary": "Mara gives Lin a folder, and Lin finds a hidden clue in a misfiled document.",
                    "result": "Lin chooses to investigate a date that should not exist.",
                }
            ],
            "character_updates": [
                {
                    "name": "Lin",
                    "current_location": "Old Archive",
                    "new_knowledge": [
                        "A misfiled document contains a hidden date.",
                        "The hidden date does not match the archive calendar.",
                    ],
                    "injury": "",
                    "goal_change": "Investigate the impossible date.",
                },
                {
                    "name": "Mara",
                    "current_location": "Old Archive",
                    "new_knowledge": [
                        "Lin has seen the misfiled folder.",
                    ],
                    "injury": "",
                    "goal_change": "Keep the archive's deeper secret guarded.",
                },
            ],
            "location_updates": [
                {
                    "name": "Old Archive",
                    "status": "contains a misfiled document with a hidden clue",
                }
            ],
            "plot_threads": [
                {
                    "name": "The impossible date",
                    "status": "introduced",
                    "description": "A hidden date appears in the archive, but it should not exist in any known calendar.",
                }
            ],
        }
        return json.dumps(facts, ensure_ascii=False, indent=2)

    if "CHAPTER_PLAN_JSON" in prompt:
        plan = {
            "chapter_goal": "Introduce the protagonist, the archive, and the first clue.",
            "characters": ["Lin", "Mara"],
            "main_conflict": "Lin needs answers, while Mara protects the archive's secrets.",
            "key_events": [
                "Lin arrives at the Old Archive.",
                "Mara warns Lin not to trust every record.",
                "Lin discovers a clue hidden in a misfiled document.",
            ],
            "scenes": [
                {
                    "scene_id": 1,
                    "location": "Old Archive",
                    "characters": ["Lin", "Mara"],
                    "goal": "Establish Lin's search and Mara's guarded help.",
                    "conflict": "Mara refuses to explain why the clue matters.",
                    "required_event": "Lin finds the first clue.",
                    "mood": "quiet tension",
                },
                {
                    "scene_id": 2,
                    "location": "Old Archive",
                    "characters": ["Lin"],
                    "goal": "Let Lin interpret the clue and choose to continue.",
                    "conflict": "The clue contradicts the archive's official records.",
                    "required_event": "Lin decides to investigate the contradiction.",
                    "mood": "uneasy resolve",
                },
            ],
            "ending_hook": "The clue points to a date that should not exist.",
            "constraints": [
                "Keep chapter prose out of graph memory.",
                "Use established character traits and locations.",
            ],
        }
        return json.dumps(plan, ensure_ascii=False, indent=2)

    if "WRITE_SCENE" in prompt:
        scene_id = _extract_scene_id(prompt)
        if scene_id == 2:
            return (
                "Lin stayed after Mara's footsteps faded between the shelves. "
                "The misfiled document looked ordinary until the ink caught the "
                "lamp light and revealed a date written beneath the margin. It "
                "matched no calendar in the archive. Lin copied it anyway, feeling "
                "the first clean edge of a mystery form in the quiet."
            )
        return (
            "The Old Archive breathed dust and paper as Lin stepped inside. Mara "
            "watched from behind the desk, hands folded over a ledger she did not "
            "seem to be reading. When Lin asked about the missing record, Mara "
            "slid one thin folder across the wood and said only that some answers "
            "were filed where no one would look."
        )

    return "mock response"


def extract_json_from_text(text: str) -> dict | list:
    """Extract and parse the first JSON object or array from model text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced_match:
        return json.loads(fenced_match.group(1))

    start_candidates = [index for index in (text.find("{"), text.find("[")) if index != -1]
    if not start_candidates:
        raise ValueError("No JSON object or array found in LLM response.")

    start = min(start_candidates)
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    end = text.rfind(closer)
    if end == -1 or end < start:
        raise ValueError("JSON start found, but matching end was not found.")

    return json.loads(text[start : end + 1])


def _extract_scene_id(prompt: str) -> int:
    match = re.search(r'"scene_id"\s*:\s*(\d+)', prompt)
    if match:
        return int(match.group(1))
    return 1
