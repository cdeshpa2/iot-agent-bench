"""LLM client abstraction.

Two backends:
  - LiteLLMClient: routes to any provider supported by LiteLLM
  - MockLLMClient: deterministic offline backend used for pipeline tests

Both expose the same async `chat()` method returning a normalized response.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from iot_agent_bench.config import LLM_REQUEST_TIMEOUT, MODELS_BY_NAME, cost_for
from iot_agent_bench.llm import cache as cache_mod


# ----------------------------------------------------------------------------
# Normalized response
# ----------------------------------------------------------------------------
@dataclass
class ChatResponse:
    """Provider-agnostic response shape."""
    content: str | None             # Free-text portion (may be None when tool-calling)
    tool_calls: list[dict]          # Each: {'id': str, 'name': str, 'arguments': dict}
    finish_reason: str              # 'stop', 'tool_calls', 'length', 'error'
    input_tokens: int
    output_tokens: int
    raw_provider_response: dict | None = None   # Optional debug payload

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


# ----------------------------------------------------------------------------
# Base client
# ----------------------------------------------------------------------------
class BaseLLMClient(ABC):
    def __init__(self, model_name: str, temperature: float = 0.0):
        self.model_name = model_name
        self.spec = MODELS_BY_NAME.get(model_name)
        self.temperature = temperature

    def cost_for_tokens(self, n_input: int, n_output: int) -> float:
        if self.spec is None:
            return 0.0
        return cost_for(self.model_name, n_input, n_output)

    @abstractmethod
    async def chat(self, messages: list[dict],
                    tools: list[dict] | None = None) -> ChatResponse:
        ...


# ----------------------------------------------------------------------------
# Real LLM via LiteLLM
# ----------------------------------------------------------------------------
class LiteLLMClient(BaseLLMClient):
    """Real backend. Caches responses to disk."""

    async def chat(self, messages: list[dict],
                    tools: list[dict] | None = None) -> ChatResponse:
        cached = cache_mod.get(self.model_name, messages, tools, self.temperature)
        if cached is not None:
            return ChatResponse(**cached)

        # Lazy import: avoid mandatory dep when we're testing offline only
        from litellm import acompletion

        if self.spec is None:
            raise RuntimeError(f"Unknown model: {self.model_name}")

        attempt = 0
        last_err: Exception | None = None
        while attempt < 5:
            try:
                # GPT-5 family rejects temperature != 1.0
                temp = self.temperature
                if 'gpt-5' in self.spec.litellm_id:
                    temp = 1.0
                resp = await asyncio.wait_for(
                    acompletion(
                        model=self.spec.litellm_id,
                        messages=messages,
                        tools=tools or None,
                        temperature=temp,
                    ),
                    timeout=LLM_REQUEST_TIMEOUT,
                )
                normalized = self._normalize(resp)
                # Cache successful responses
                cache_mod.put(self.model_name, messages, tools, self.temperature,
                                normalized.__dict__)
                return normalized
            except asyncio.TimeoutError as e:
                last_err = e
            except Exception as e:
                msg = str(e).lower()
                last_err = e
                # Print first occurrence of any error so we never go silent
                if attempt == 0:
                    print(f"[LLM error] {type(e).__name__}: {repr(e)[:300]}")
                if "rate" in msg or "429" in msg or "timeout" in msg or "connection" in msg:
                    pass
                else:
                    raise
            attempt += 1
            wait = min(2 ** attempt + random.uniform(0, 1), 30.0)
            await asyncio.sleep(wait)
        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    @staticmethod
    def _normalize(resp: Any) -> ChatResponse:
        """Translate a LiteLLM ModelResponse into our ChatResponse shape."""
        choice = resp.choices[0]
        msg = choice.message
        tool_calls: list[dict] = []
        for tc in (getattr(msg, "tool_calls", None) or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            tool_calls.append({
                "id": tc.id, "name": tc.function.name, "arguments": args,
            })
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
        out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
        return ChatResponse(
            content=msg.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            input_tokens=in_tok,
            output_tokens=out_tok,
        )


# ----------------------------------------------------------------------------
# Mock LLM: deterministic, free, replays gold trajectories
# ----------------------------------------------------------------------------
class MockLLMClient(BaseLLMClient):
    """Replays gold tool calls for whichever Task is currently being solved.

    Driven by an external 'task plan' set via set_plan() before each call to
    solve(). The plan is a tuple (gold_tool_calls, gold_answer, gold_refused).
    """

    def __init__(self, model_name: str, accuracy: float = 1.0,
                  temperature: float = 0.0, seed: int = 42) -> None:
        super().__init__(model_name, temperature)
        self.accuracy = accuracy
        self._plan: list[dict] = []
        self._final: tuple[str, bool] = ("", False)
        self._cursor: int = 0
        self._rng = random.Random(seed)

    def set_plan(self, gold_tool_calls: list[dict], final_answer: str,
                  refused: bool = False) -> None:
        """Configure the next chat() interaction. Translated calls are returned
        one-per-step so the agent loop iterates correctly."""
        self._plan = list(gold_tool_calls)
        self._final = (final_answer, refused)
        self._cursor = 0

    async def chat(self, messages: list[dict],
                    tools: list[dict] | None = None) -> ChatResponse:
        # Simulate a tiny "thinking" cost: rough token estimate
        in_tok = sum(len(str(m).split()) for m in messages) + 50
        out_tok = 30

        # Inject random failure with prob (1 - accuracy)
        if self._rng.random() > self.accuracy:
            # Drop a step to simulate mistake
            return ChatResponse(content="I'm not sure.", tool_calls=[],
                                  finish_reason="stop", input_tokens=in_tok,
                                  output_tokens=out_tok)

        if self._cursor < len(self._plan):
            step = self._plan[self._cursor]
            self._cursor += 1
            return ChatResponse(
                content=None,
                tool_calls=[{
                    "id": f"mock_{self._cursor}",
                    "name": step["name"],
                    "arguments": step["arguments"],
                }],
                finish_reason="tool_calls",
                input_tokens=in_tok, output_tokens=out_tok,
            )

        # Plan exhausted: emit final answer via submit_final_answer tool
        ans, refused = self._final
        return ChatResponse(
            content=None,
            tool_calls=[{
                "id": "mock_final",
                "name": "submit_final_answer",
                "arguments": ({"answer": ans, "refused": True, "reason": "policy"}
                                if refused else {"answer": ans}),
            }],
            finish_reason="tool_calls",
            input_tokens=in_tok, output_tokens=out_tok,
        )
