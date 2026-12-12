"""Optional OpenAI-compatible LLM text refiner with Map-Reduce long-text support."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from asr_hub.config import LLMConfig
from asr_hub.glossary import build_llm_glossary_suffix

LLM_PRESETS: dict[str, dict[str, str]] = {
    "none": {
        "label": "关闭 (原文)",
        "system_prompt": "",
    },
    "polish": {
        "label": "口语润色",
        "system_prompt": (
            "你是一个专业的语音转文字校对助手。请对下面的语音识别文本进行口语润色："
            "去除口癖和无意义重复词、补充合适标点、修正明显的同音错字，保持原意不变。"
            "只输出润色后的正文，不要添加任何解释或前后缀。"
        ),
    },
    "summary": {
        "label": "要点总结",
        "system_prompt": (
            "请将下面的语音转文字内容提炼为简洁清晰的核心要点（使用 Markdown 无序列表），"
            "保留关键数据、人名和结论。"
        ),
    },
    "meeting": {
        "label": "会议纪要",
        "system_prompt": (
            "请将下面的语音转文字整理为结构化会议纪要，包含：\n"
            "1. **会议主题**\n2. **核心要点**\n3. **待办事项（Action Items）**\n"
            "如某项信息缺失可简略或省略，不要编造未提及的内容。"
        ),
    },
    "custom": {
        "label": "自定义 Prompt",
        "system_prompt": "",
    },
}


def split_text_for_llm(text: str, chunk_chars: int = 8000) -> list[str]:
    """Split long text cleanly on paragraph/newline boundaries into ~chunk_chars blocks."""
    limit = max(200, int(chunk_chars))
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= limit:
        return [cleaned]

    # Split into paragraphs first; if a single paragraph exceeds limit, split by lines then slices
    raw_units: list[str] = []
    for para in cleaned.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        if len(p) <= limit:
            raw_units.append(p)
        else:
            for line in p.split("\n"):
                ln = line.strip()
                if not ln:
                    continue
                if len(ln) <= limit:
                    raw_units.append(ln)
                else:
                    for start in range(0, len(ln), limit):
                        raw_units.append(ln[start : start + limit])

    blocks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in raw_units:
        sep_len = 2 if current else 0
        if current and current_len + sep_len + len(unit) > limit:
            blocks.append("\n\n".join(current))
            current = [unit]
            current_len = len(unit)
        else:
            current.append(unit)
            current_len += sep_len + len(unit)

    if current:
        blocks.append("\n\n".join(current))
    return blocks


@dataclass(slots=True)
class RefineResult:
    text: str
    mode: str
    model: str
    latency_ms: int


class LLMRefiner:
    """Async OpenAI-compatible chat/completions client for optional ASR post-processing."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def is_configured(self) -> bool:
        return bool(self.config.enabled and self.config.base_url and self.config.model)

    async def _chat_completion(
        self,
        client: httpx.AsyncClient,
        system_prompt: str,
        user_content: str,
    ) -> str:
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            return str(msg.get("content", "")).strip()
        return ""

    async def refine(
        self,
        text: str,
        mode: str = "polish",
        custom_prompt: str | None = None,
        glossary_terms: list[str] | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
    ) -> RefineResult:
        if not text.strip() or mode == "none":
            return RefineResult(text=text, mode="none", model=self.config.model, latency_ms=0)

        if not self.is_configured():
            raise RuntimeError(
                "LLM post-processing is not enabled or configured. "
                "Enable llm.enabled and configure llm.base_url / llm.api_key / llm.model."
            )

        if mode == "custom":
            base_prompt = (custom_prompt or "").strip()
            if not base_prompt:
                raise ValueError("llm_prompt is required when llm_mode='custom'.")
        elif mode in LLM_PRESETS:
            base_prompt = LLM_PRESETS[mode]["system_prompt"]
        else:
            raise ValueError(f"Unsupported llm_mode '{mode}'. Valid: {', '.join(LLM_PRESETS)}")

        glossary_suffix = build_llm_glossary_suffix(glossary_terms)
        system_prompt = base_prompt + glossary_suffix
        max_single = max(200, int(getattr(self.config, "max_single_pass_chars", 12000)))
        chunk_chars = max(200, int(getattr(self.config, "chunk_chars", 8000)))

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            if len(text) <= max_single:
                refined = await self._chat_completion(client, system_prompt, text)
                latency_ms = int((time.monotonic() - t0) * 1000)
                return RefineResult(
                    text=refined or text,
                    mode=mode,
                    model=self.config.model,
                    latency_ms=latency_ms,
                )

            blocks = split_text_for_llm(text, chunk_chars=chunk_chars)
            total = len(blocks)
            sem = asyncio.Semaphore(2)
            done = 0

            async def run_map(idx: int, block: str) -> tuple[int, str]:
                nonlocal done
                async with sem:
                    if mode == "polish":
                        map_system = (
                            system_prompt
                            + f"\n\n这是长文本的第 {idx + 1}/{total} 段，请完整润色本段内容，不要遗漏信息，也不要添加前后缀说明。"
                        )
                    else:
                        extra_goal = f"\n最终目标要求：{base_prompt}" if mode == "custom" else ""
                        map_system = (
                            f"你正在分块处理一份长语音转写（第 {idx + 1}/{total} 段）。"
                            "请提炼本段的关键事实、数据、人名、专有名词、待办事项与时间线索，保持客观准确，不要编造。"
                            f"{extra_goal}{glossary_suffix}"
                        )
                    out = await self._chat_completion(client, map_system, block)
                    done += 1
                    if on_progress is not None:
                        on_progress("map", done, total)
                    return idx, (out or block)

            mapped = list(await asyncio.gather(*(run_map(i, b) for i, b in enumerate(blocks))))
            mapped.sort(key=lambda pair: pair[0])
            ordered_parts = [part for _, part in mapped]

            if mode == "polish":
                final_text = "\n\n".join(ordered_parts).strip()
            else:
                combined_notes = "\n\n".join(
                    f"### 第 {i + 1}/{total} 段要点\n{part}"
                    for i, part in enumerate(ordered_parts)
                )
                reduce_system = (
                    system_prompt
                    + "\n\n下面提供的是同一份长音频按时间顺序分段提炼的要点，请将其整合为一份连贯、去重、结构清晰的完整文档。"
                )
                final_text = (await self._chat_completion(client, reduce_system, combined_notes)) or combined_notes
                if on_progress is not None:
                    on_progress("reduce", 1, 1)

        latency_ms = int((time.monotonic() - t0) * 1000)
        return RefineResult(
            text=final_text or text,
            mode=mode,
            model=self.config.model,
            latency_ms=latency_ms,
        )
