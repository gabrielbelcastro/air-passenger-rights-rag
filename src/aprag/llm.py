"""LLM backends.

``api``         Claude through the Anthropic API (langchain-anthropic). The production path:
                real token counts, real latency, real cost.
``claude-cli``  Claude Code's non-interactive mode (``claude -p``), billed to a Claude
                subscription. Useful to measure *quality* without an API key, but every call
                carries ~11.5K tokens of CLI overhead, so cost is estimated from the agent's
                own tokens (total minus a measured baseline) at API list price, and latency
                is an upper bound (process start + overhead).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

DEFAULT_MODEL = "claude-haiku-5-5"
# USD per 1M tokens, Anthropic list price for prompts up to 100K tokens (checked 2026-12-17).
PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-opus-5-5": (4.00, 20.00),
}


def usd_brl() -> float:
    return float(os.getenv("APRAG_USD_BRL", "5.51"))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES_USD_PER_MTOK.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str
    backend: str
    estimated: bool = False  # True when tokens/cost are estimates (claude-cli backend)
    extra: dict = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens)

    @property
    def cost_brl(self) -> float:
        return self.cost_usd * usd_brl()


class LLM(Protocol):
    model: str

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> Completion: ...


class AnthropicLLM:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low") -> None:
        from langchain_anthropic import ChatAnthropic

        self.model = model
        self._chat = ChatAnthropic(model=model, effort=effort, max_tokens=2048)

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> Completion:
        start = time.perf_counter()
        msg = self._chat.invoke(
            [("system", system), ("human", prompt)],
            max_tokens=max_tokens,
        )
        latency = time.perf_counter() - start
        text = msg.text() if callable(msg.text) else msg.text
        usage = msg.usage_metadata or {}
        stop = msg.response_metadata.get("stop_reason")
        return Completion(
            text=text,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            latency_s=latency,
            model=self.model,
            backend="api",
            extra={"stop_reason": stop},
        )


class ClaudeCliLLM:
    """``claude -p`` with tools, MCP, slash commands and session persistence turned off."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low") -> None:
        exe = shutil.which("claude")
        if not exe:
            raise RuntimeError("claude CLI not found on PATH")
        self.exe = exe
        self.model = model
        self.effort = effort
        self._cwd = tempfile.mkdtemp(prefix="aprag-cli-")  # empty dir: no project files to load
        self._prompts = Path(tempfile.mkdtemp(prefix="aprag-sys-"))
        self.baseline_input_tokens = 0

    def _system_file(self, system: str) -> str:
        # Multi-line arguments do not survive the npm .cmd shim on Windows: pass a file instead.
        path = self._prompts / f"{hashlib.sha256(system.encode()).hexdigest()[:16]}.txt"
        if not path.exists():
            path.write_text(system, encoding="utf-8")
        return str(path)

    def _run(self, system: str, prompt: str) -> tuple[dict, float]:
        cmd = [
            self.exe, "-p",
            "--model", self.model,
            "--effort", self.effort,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "project",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--system-prompt-file", self._system_file(system),
            "--output-format", "json",
        ]  # fmt: skip
        start = time.perf_counter()
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=self._cwd,
            timeout=300,
        )
        latency = time.perf_counter() - start
        if proc.returncode != 0:
            raise RuntimeError(f"claude -p failed ({proc.returncode}): {proc.stderr.strip()[:500]}")
        return json.loads(proc.stdout), latency

    @staticmethod
    def _total_input(usage: dict) -> int:
        return int(
            usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0)
        )

    def calibrate(self) -> int:
        """Measure the CLI's fixed input overhead with a near-empty request."""
        data, _ = self._run("Responda apenas: OK", "OK")
        self.baseline_input_tokens = self._total_input(data.get("usage", {}))
        return self.baseline_input_tokens

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> Completion:
        if not self.baseline_input_tokens:
            self.calibrate()
        data, latency = self._run(system, prompt)
        usage = data.get("usage", {})
        total_in = self._total_input(usage)
        return Completion(
            text=str(data.get("result", "")),
            input_tokens=max(total_in - self.baseline_input_tokens, 0),
            output_tokens=int(usage.get("output_tokens", 0)),
            latency_s=latency,
            model=self.model,
            backend="claude-cli",
            estimated=True,
            extra={
                "cli_total_input_tokens": total_in,
                "cli_baseline_input_tokens": self.baseline_input_tokens,
                "cli_reported_cost_usd": data.get("total_cost_usd"),
                "cli_duration_ms": data.get("duration_ms"),
            },
        )


def make_llm(backend: str | None = None, model: str | None = None) -> LLM:
    backend = backend or os.getenv("APRAG_LLM_BACKEND", "api")
    model = model or os.getenv("APRAG_MODEL", DEFAULT_MODEL)
    if backend == "api":
        return AnthropicLLM(model)
    if backend == "claude-cli":
        return ClaudeCliLLM(model)
    raise ValueError(f"unknown LLM backend {backend!r}; use 'api' or 'claude-cli'")
