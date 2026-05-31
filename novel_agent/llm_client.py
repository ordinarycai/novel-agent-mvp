"""Unified LLM client boundary for the novel agent.

All model calls in the project go through call_llm(). The adapter is configured
with environment variables and falls back to deterministic mock responses when
no usable API key is available.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


DEFAULT_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class ModelProvider:
    name: str
    kind: str
    api_key_env: str | None
    default_base_url: str
    default_model: str


OPENAI_COMPATIBLE_PROVIDERS = {
    "openai": ModelProvider(
        "openai",
        "openai_compatible",
        "OPENAI_API_KEY",
        "https://api.openai.com/v1",
        "gpt-4o-mini",
    ),
    "openrouter": ModelProvider(
        "openrouter",
        "openai_compatible",
        "OPENROUTER_API_KEY",
        "https://openrouter.ai/api/v1",
        "openai/gpt-4o-mini",
    ),
    "deepseek": ModelProvider(
        "deepseek",
        "openai_compatible",
        "DEEPSEEK_API_KEY",
        "https://api.deepseek.com/v1",
        "deepseek-chat",
    ),
    "qwen": ModelProvider(
        "qwen",
        "openai_compatible",
        "DASHSCOPE_API_KEY",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "qwen-plus",
    ),
    "moonshot": ModelProvider(
        "moonshot",
        "openai_compatible",
        "MOONSHOT_API_KEY",
        "https://api.moonshot.cn/v1",
        "moonshot-v1-8k",
    ),
    "zhipu": ModelProvider(
        "zhipu",
        "openai_compatible",
        "ZHIPU_API_KEY",
        "https://open.bigmodel.cn/api/paas/v4",
        "glm-4-flash",
    ),
    "baichuan": ModelProvider(
        "baichuan",
        "openai_compatible",
        "BAICHUAN_API_KEY",
        "https://api.baichuan-ai.com/v1",
        "Baichuan4",
    ),
    "minimax": ModelProvider(
        "minimax",
        "openai_compatible",
        "MINIMAX_API_KEY",
        "https://api.minimax.chat/v1",
        "MiniMax-Text-01",
    ),
    "doubao": ModelProvider(
        "doubao",
        "openai_compatible",
        "ARK_API_KEY",
        "https://ark.cn-beijing.volces.com/api/v3",
        "doubao-pro-32k",
    ),
    "siliconflow": ModelProvider(
        "siliconflow",
        "openai_compatible",
        "SILICONFLOW_API_KEY",
        "https://api.siliconflow.cn/v1",
        "Qwen/Qwen2.5-7B-Instruct",
    ),
    "groq": ModelProvider(
        "groq",
        "openai_compatible",
        "GROQ_API_KEY",
        "https://api.groq.com/openai/v1",
        "llama-3.1-8b-instant",
    ),
    "mistral": ModelProvider(
        "mistral",
        "openai_compatible",
        "MISTRAL_API_KEY",
        "https://api.mistral.ai/v1",
        "mistral-small-latest",
    ),
    "together": ModelProvider(
        "together",
        "openai_compatible",
        "TOGETHER_API_KEY",
        "https://api.together.xyz/v1",
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
    ),
    "perplexity": ModelProvider(
        "perplexity",
        "openai_compatible",
        "PERPLEXITY_API_KEY",
        "https://api.perplexity.ai",
        "sonar",
    ),
    "xai": ModelProvider(
        "xai",
        "openai_compatible",
        "XAI_API_KEY",
        "https://api.x.ai/v1",
        "grok-2-latest",
    ),
}


PROVIDERS = {
    **OPENAI_COMPATIBLE_PROVIDERS,
    "anthropic": ModelProvider(
        "anthropic",
        "anthropic",
        "ANTHROPIC_API_KEY",
        "https://api.anthropic.com/v1",
        "claude-3-5-haiku-latest",
    ),
    "gemini": ModelProvider(
        "gemini",
        "gemini",
        "GEMINI_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-1.5-flash",
    ),
    "ollama": ModelProvider(
        "ollama",
        "ollama",
        None,
        "http://localhost:11434",
        "llama3.1",
    ),
    "mock": ModelProvider("mock", "mock", None, "", "mock"),
}


def call_llm(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> str:
    """Call the configured LLM through a unified interface.

    Environment variables:
    - LLM_PROVIDER: mock, openai, deepseek, qwen, anthropic, gemini, ollama, etc.
    - LLM_MODEL: optional model override.
    - LLM_BASE_URL: optional endpoint override.
    - LLM_TEMPERATURE: optional float.
    - LLM_TIMEOUT: optional seconds.
    """
    config = _resolve_provider(provider)
    if config.kind == "mock":
        return mock_llm_response(prompt)

    model_name = model or os.getenv("LLM_MODEL") or config.default_model
    base_url = _base_url_for(config)
    timeout = int(os.getenv("LLM_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS)))

    if config.kind == "ollama":
        return _call_ollama(base_url, model_name, prompt, system_prompt, timeout)

    api_key = _api_key_for(config)
    if not api_key:
        return mock_llm_response(prompt)

    if config.kind == "openai_compatible":
        return _call_openai_compatible(
            base_url, api_key, model_name, prompt, system_prompt, timeout
        )
    if config.kind == "anthropic":
        return _call_anthropic(base_url, api_key, model_name, prompt, system_prompt, timeout)
    if config.kind == "gemini":
        return _call_gemini(base_url, api_key, model_name, prompt, system_prompt, timeout)

    return mock_llm_response(prompt)


def list_supported_providers() -> list[str]:
    """Return provider names supported by this adapter."""
    return sorted(PROVIDERS)


def mock_llm_response(prompt: str) -> str:
    """Return deterministic mock responses for planner, writer, extractor, and review."""
    if "INSPIRATION_ASSISTANT" in prompt:
        return """题材创意：
- 悬疑奇幻：旧档案馆里的日期会改写现实。
- 都市异闻：主角负责整理被删除的城市记忆。
- 史诗冒险：失落王朝的遗产藏在错误编年的缝隙里。

世界观：
这座城市的历史由档案馆维护。被正式记录的事会稳定存在，被删改的事会在现实中留下裂痕。

人设：
- 林：谨慎的调查者，擅长从文件细节里发现矛盾。
- 玛拉：档案管理员，知道真相但不敢直接说出。
- 无名编年者：改写历史的人，动机可能并非邪恶。

核心冲突：
主角越接近真相，越发现自己的记忆也可能是被档案馆保存下来的版本。

大纲：
1. 主角发现不该存在的日期。
2. 日期指向一场被删除的事故。
3. 玛拉承认档案馆会修正现实。
4. 主角发现自己也在被修正名单上。
5. 主角决定保留痛苦的真相，而不是安全的谎言。

情节转折：
- 玛拉不是阻碍者，而是上一次失败调查的幸存者。
- 被删除的历史并没有消失，只是变成了伏笔。

章节标题：
- 《错放的日期》
- 《没有编号的档案》
- 《被修正的人》
- 《旧城不承认的清晨》"""

    if "EDITOR_REVIEW" in prompt:
        return """修改建议：
1. 节奏：开头可以更快抛出异常细节，例如先出现“不该存在的日期”，再补充档案馆氛围。
2. 人物动机：主角为什么必须追查这条线索，需要补一句私人原因。
3. 逻辑漏洞：如果档案馆保存关键秘密，需要说明普通人为什么不能轻易进入核心区域。
4. 对白：玛拉的台词可以更含蓄，让她既像提醒又像警告。
5. 画面感：增加光线、纸张触感、空间声音，让旧档案馆更可感。

示例润色：
林推开旧档案馆的门时，灰尘在斜光里缓慢翻涌。那份文件被压在最底层，页角发脆，像一段被人故意遗忘的时间。玛拉看见日期的一瞬间收住了呼吸，却只说：“有些记录，不该被第二次读到。”"""

    if "SUMMARIZE_CHAPTER" in prompt:
        return (
            "林走进旧档案馆，从玛拉那里得到含糊的提示，并在一份错放的文件中发现了隐藏日期。"
        )

    if "SEMANTIC_EVALUATION_JSON" in prompt:
        review = {
            "has_conflict": False,
            "overall_assessment": (
                "语义测评未发现明确冲突。现有章节围绕旧档案馆、隐藏日期、"
                "林的调查动机和玛拉的保密行为展开，设定与图谱事实基本一致。"
            ),
            "confirmed_conflicts": [],
            "possible_false_positives": [],
            "writing_recommendations": [
                "继续在后续章节中明确隐藏日期的来源和档案馆规则。",
            ],
            "code_recommendations": [
                "新增关键地点或时间规则后，及时抽取事实写入图记忆。",
            ],
        }
        return json.dumps(review, ensure_ascii=False, indent=2)

    if "REWRITE_CHAPTER_WITH_RECOMMENDATIONS" in prompt:
        return (
            "林推门走进旧档案馆时，尘埃和纸张的气味一同涌了出来。玛拉坐在柜台后，"
            "双手压着一本她似乎并没有阅读的账簿。林问起那份失踪记录时，玛拉把一个"
            "薄薄的文件夹推过木质柜台，只说有些答案总被放在没人会看的地方。\n\n"
            "玛拉的脚步声消失在书架之间后，林仍留在原地。那份错放的文件看上去平平无奇，"
            "直到灯光斜斜擦过纸面，页边下方才浮出一行浅淡的日期。它不属于档案馆里任何一套历法。"
            "林把它抄了下来，也终于明白自己追查的不是一份记录，而是一条被人刻意藏起的时间裂缝。\n\n"
            "那条线索指向了一个不该存在的日期。"
        )

    if "FACT_EXTRACTION_JSON" in prompt:
        facts = {
            "new_events": [
                {
                    "name": "林发现错放文件中的线索",
                    "chapter": 1,
                    "time": "第一章清晨",
                    "location": "旧档案馆",
                    "participants": ["林", "玛拉"],
                    "summary": "玛拉把一个文件夹交给林，林在错放的文件里发现了隐藏线索。",
                    "result": "林决定调查那个不该存在的日期。",
                }
            ],
            "character_updates": [
                {
                    "name": "林",
                    "current_location": "旧档案馆",
                    "new_knowledge": [
                        "一份错放的文件里藏着日期。",
                        "隐藏日期与档案馆历法不符。",
                    ],
                    "injury": "",
                    "goal_change": "调查那个不该存在的日期。",
                },
                {
                    "name": "玛拉",
                    "current_location": "旧档案馆",
                    "new_knowledge": [
                        "林已经看过那个错放的文件夹。",
                    ],
                    "injury": "",
                    "goal_change": "继续守住档案馆更深处的秘密。",
                },
            ],
            "location_updates": [
                {
                    "name": "旧档案馆",
                    "status": "藏有一份带隐藏线索的错放文件",
                }
            ],
            "plot_threads": [
                {
                    "name": "不该存在的日期",
                    "status": "introduced",
                    "description": "档案馆里出现了一个隐藏日期，但它不属于任何已知历法。",
                }
            ],
            "relations": [
                {
                    "source": "林发现错放文件中的线索",
                    "target": "一份错放的文件里藏着日期。",
                    "relation_type": "REVEALS",
                    "description": "事件直接揭示了文件中藏有日期这一知识。",
                    "chapter": 1,
                },
                {
                    "source": "一份错放的文件里藏着日期。",
                    "target": "不该存在的日期",
                    "relation_type": "FORESHADOWS",
                    "description": "隐藏日期引出了后续伏笔。",
                    "chapter": 1,
                },
                {
                    "source": "隐藏日期与档案馆历法不符。",
                    "target": "不该存在的日期",
                    "relation_type": "RELATED_TO",
                    "description": "历法矛盾强化了伏笔的重要性。",
                    "chapter": 1,
                },
                {
                    "source": "不该存在的日期",
                    "target": "林 目标变化：调查那个不该存在的日期。",
                    "relation_type": "MOTIVATES",
                    "description": "伏笔推动林改变调查目标。",
                    "chapter": 1,
                },
                {
                    "source": "林发现错放文件中的线索",
                    "target": "不该存在的日期",
                    "relation_type": "PROGRESSES",
                    "description": "该事件推进了日期伏笔。",
                    "chapter": 1,
                },
            ],
        }
        return json.dumps(facts, ensure_ascii=False, indent=2)

    if "CHAPTER_PLAN_JSON" in prompt:
        plan = {
            "chapter_goal": "介绍主角、旧档案馆和第一条线索。",
            "characters": ["林", "玛拉"],
            "main_conflict": "林想找到答案，玛拉却在保护档案馆的秘密。",
            "key_events": [
                "林来到旧档案馆。",
                "玛拉警告林不要轻信每一份记录。",
                "林在错放的文件中发现隐藏线索。",
            ],
            "scenes": [
                {
                    "scene_id": 1,
                    "location": "旧档案馆",
                    "characters": ["林", "玛拉"],
                    "goal": "建立林的调查动机，以及玛拉谨慎的协助。",
                    "conflict": "玛拉拒绝解释这条线索为何重要。",
                    "required_event": "林找到第一条线索。",
                    "mood": "安静而紧绷",
                },
                {
                    "scene_id": 2,
                    "location": "旧档案馆",
                    "characters": ["林"],
                    "goal": "让林解读线索，并决定继续追查。",
                    "conflict": "线索与档案馆的正式记录互相矛盾。",
                    "required_event": "林决定调查这个矛盾。",
                    "mood": "不安但坚定",
                },
            ],
            "ending_hook": "那条线索指向了一个不该存在的日期。",
            "constraints": [
                "不要把章节正文存入图记忆。",
                "沿用已经建立的人物性格和地点设定。",
            ],
        }
        return json.dumps(plan, ensure_ascii=False, indent=2)

    if "WRITE_SCENE" in prompt:
        scene_id = _extract_scene_id(prompt)
        if scene_id == 2:
            return (
                "玛拉的脚步声消失在书架之间后，林仍留在原地。那份错放的文件看上去平平无奇，"
                "直到灯光斜斜擦过纸面，页边下方才浮出一行浅淡的日期。它不属于档案馆里任何一套历法。"
                "林还是把它抄了下来，在寂静里感觉到谜团露出了第一道清晰的边。"
            )
        return (
            "林推门走进旧档案馆时，尘埃和纸张的气味一同涌了出来。玛拉坐在柜台后，双手压着一本"
            "她似乎并没有阅读的账簿。林问起那份失踪记录时，玛拉把一个薄薄的文件夹推过木质柜台，"
            "只说有些答案总被放在没人会看的地方。"
        )

    return "模拟回复"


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


def _call_openai_compatible(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str | None,
    timeout: int,
) -> str:
    messages = _messages(prompt, system_prompt)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": _temperature(),
    }
    data = _post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        payload,
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        timeout,
    )
    _debug_usage("openai_compatible", model, data)
    return data["choices"][0]["message"]["content"]


def _call_anthropic(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str | None,
    timeout: int,
) -> str:
    payload = {
        "model": model,
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "4096")),
        "temperature": _temperature(),
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt:
        payload["system"] = system_prompt
    data = _post_json(
        f"{base_url.rstrip('/')}/messages",
        payload,
        {
            "x-api-key": api_key,
            "anthropic-version": os.getenv("ANTHROPIC_VERSION", "2023-06-01"),
            "Content-Type": "application/json",
        },
        timeout,
    )
    _debug_usage("anthropic", model, data)
    return "".join(
        block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"
    )


def _call_gemini(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str | None,
    timeout: int,
) -> str:
    text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": text}],
            }
        ],
        "generationConfig": {"temperature": _temperature()},
    }
    url = (
        f"{base_url.rstrip('/')}/models/"
        f"{model}:generateContent?key={api_key}"
    )
    data = _post_json(url, payload, {"Content-Type": "application/json"}, timeout)
    _debug_usage("gemini", model, data)
    parts = data["candidates"][0]["content"].get("parts", [])
    return "".join(part.get("text", "") for part in parts)


def _call_ollama(
    base_url: str,
    model: str,
    prompt: str,
    system_prompt: str | None,
    timeout: int,
) -> str:
    payload = {
        "model": model,
        "messages": _messages(prompt, system_prompt),
        "stream": False,
        "options": {"temperature": _temperature()},
    }
    data = _post_json(
        f"{base_url.rstrip('/')}/api/chat",
        payload,
        {"Content-Type": "application/json"},
        timeout,
    )
    _debug_usage("ollama", model, data)
    return data["message"]["content"]


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: int,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP error {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"LLM connection error: {error}") from error


def _resolve_provider(provider: str | None) -> ModelProvider:
    provider_name = (provider or os.getenv("LLM_PROVIDER") or "mock").lower()
    if provider_name == "openai-compatible":
        provider_name = "openai_compatible"
    if provider_name == "openai_compatible":
        return ModelProvider(
            "openai_compatible",
            "openai_compatible",
            "LLM_API_KEY",
            os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            os.getenv("LLM_MODEL", "gpt-4o-mini"),
        )
    return PROVIDERS.get(provider_name, PROVIDERS["mock"])


def _base_url_for(config: ModelProvider) -> str:
    provider_key = config.name.upper().replace("-", "_")
    return (
        os.getenv(f"{provider_key}_BASE_URL")
        or os.getenv("LLM_BASE_URL")
        or config.default_base_url
    )


def _api_key_for(config: ModelProvider) -> str:
    if config.api_key_env is None:
        return ""
    return os.getenv(config.api_key_env) or os.getenv("LLM_API_KEY") or ""


def _messages(prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _temperature() -> float:
    raw_value = os.getenv("LLM_TEMPERATURE", "0.7")
    try:
        return float(raw_value)
    except ValueError:
        return 0.7


def _debug_usage(provider: str, model: str, data: dict[str, Any]) -> None:
    if os.getenv("LLM_CACHE_DEBUG") != "1":
        return

    usage = data.get("usage") or data.get("usageMetadata") or {}
    if not usage:
        print(
            f"[LLM usage] provider={provider} model={model} usage=未返回",
            file=sys.stderr,
        )
        return

    fields = [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "cached_tokens",
        "input_tokens",
        "output_tokens",
    ]
    visible_usage = {
        field: usage[field]
        for field in fields
        if field in usage
    }

    prompt_tokens_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_tokens_details, dict):
        visible_usage["prompt_tokens_details"] = prompt_tokens_details

    print(
        f"[LLM usage] provider={provider} model={model} "
        f"{json.dumps(visible_usage or usage, ensure_ascii=False)}",
        file=sys.stderr,
    )


def _extract_scene_id(prompt: str) -> int:
    match = re.search(r'"scene_id"\s*:\s*(\d+)', prompt)
    if match:
        return int(match.group(1))
    return 1
