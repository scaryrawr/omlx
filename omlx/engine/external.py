# SPDX-License-Identifier: Apache-2.0
"""Managed loopback inference servers with OpenAI streaming responses."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import signal
import socket
import subprocess
import time
import uuid
from abc import abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..exceptions import InvalidRequestError, RequestAbortedError
from ..prefill_progress import get_prefill_tracker
from ..request import DecodeMarks, add_decode_mark, live_decode_rate
from ..utils.proc_memory import list_process_group_pids
from .base import BaseEngine, GenerationOutput

logger = logging.getLogger(__name__)
EXTERNAL_ENGINES = {
    "splash": "Splash",
    "actual": "Actual (llama.cpp)",
    "llama_cpp": "llama.cpp",
}
STARTUP_TIMEOUT_SECONDS = 600  # the first start hashes the model files once
STARTUP_POLL_SECONDS = 0.5
STOP_TIMEOUT_SECONDS = 60
STOP_POLL_SECONDS = 0.2
REQUEST_TIMEOUT_SECONDS = 3600
LOG_TAIL_LINES = 5
_UNSUPPORTED_MEDIA_TYPES = frozenset({"video_url", "input_audio", "audio_url"})


def openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize tool arguments and convert Responses images to chat parts."""
    converted = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            message = {**message, "content": [_chat_part(p) for p in content]}
        calls = message.get("tool_calls")
        if not calls:
            converted.append(message)
            continue
        fixed = []
        for call in calls:
            function = dict(call.get("function") or {})
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                function["arguments"] = json.dumps(arguments or {})
            fixed.append({**call, "type": "function", "function": function})
        converted.append({**message, "tool_calls": fixed})
    return converted


def _chat_part(part: Any) -> Any:
    """A Responses ``input_image`` part as a chat ``image_url`` part."""
    if not isinstance(part, dict) or part.get("type") != "input_image":
        return part
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    image_url = {"url": url}
    if part.get("detail"):
        image_url["detail"] = part["detail"]
    return {"type": "image_url", "image_url": image_url}


def _check_media(messages: list[dict[str, Any]], *, allow_video: bool = False) -> None:
    unsupported = _UNSUPPORTED_MEDIA_TYPES
    allowed = "text and image"
    if allow_video:
        unsupported -= {"video_url"}
        allowed = "text, image and video"
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in unsupported:
                raise InvalidRequestError(
                    f"External models take {allowed} input only, "
                    f"not {part['type']!r} content"
                )


@dataclass
class _LiveRequest:
    """One in-flight request with monotonic timestamps."""

    started_at: float
    max_tokens: int | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    processed_tokens: int = 0
    prefill_ms: float = 0.0
    first_token_at: float | None = None
    last_token_at: float | None = None
    generated_tokens: int = 0
    decode_marks: DecodeMarks = ()
    abort_reason: str | None = None

    def add_progress(self, progress: dict[str, Any]) -> None:
        self.prompt_tokens = int(progress.get("total", self.prompt_tokens))
        self.cached_tokens = int(progress.get("cache", self.cached_tokens))
        self.processed_tokens = int(progress.get("processed", self.processed_tokens))
        self.prefill_ms = float(progress.get("time_ms", self.prefill_ms))

    def add_tokens(self, count: int, now: float) -> None:
        self.decode_marks = add_decode_mark(
            self.decode_marks, self.generated_tokens, self.last_token_at, now
        )
        self.first_token_at = self.first_token_at or now
        self.last_token_at = now
        self.generated_tokens += count

    def prefill_row(self, request_id: str, now: float) -> dict[str, Any]:
        # Tokens reused from the prefix cache cost no prefill time.
        computed = self.processed_tokens - self.cached_tokens
        speed = computed / (self.prefill_ms / 1000) if self.prefill_ms > 0 else 0.0
        remaining = self.prompt_tokens - self.processed_tokens
        return {
            "request_id": request_id,
            "processed": self.processed_tokens,
            "total": self.prompt_tokens,
            "speed": speed,
            "eta": remaining / speed if speed > 0 else None,
            "elapsed": now - self.started_at,
            "detail": None,
        }

    def generating_row(self, request_id: str, now: float) -> dict[str, Any]:
        assert self.first_token_at is not None and self.last_token_at is not None
        elapsed = max(0.0, now - self.first_token_at)
        return {
            "request_id": request_id,
            "elapsed_seconds": elapsed,
            "generated_tokens": self.generated_tokens,
            "tokens_per_second": live_decode_rate(
                self.decode_marks,
                self.generated_tokens,
                self.last_token_at,
                self.first_token_at,
                now,
            ),
            "last_activity_age_seconds": max(0.0, now - self.last_token_at),
            "prompt_tokens": self.prompt_tokens,
            "max_tokens": self.max_tokens,
        }


class _StreamState:
    """Accumulates one server response stream into oMLX outputs."""

    def __init__(self) -> None:
        self.text = ""
        self.in_think = False
        self.calls: dict[int, dict[str, str]] = {}
        self.usage: dict[str, Any] = {}
        self.finish_reason = "stop"
        self.first_token_at: float | None = None

    def add_choice(self, choice: dict[str, Any]) -> tuple[str, bool]:
        """Apply one streamed choice; returns (new text, produced output)."""
        self.finish_reason = choice.get("finish_reason") or self.finish_reason
        delta = choice.get("delta") or {"content": choice.get("text")}
        piece = ""
        if delta.get("reasoning_content"):
            piece += ("" if self.in_think else "<think>") + delta["reasoning_content"]
            self.in_think = True
        if delta.get("content"):
            piece += ("</think>" if self.in_think else "") + delta["content"]
            self.in_think = False
        for call in delta.get("tool_calls") or []:
            slot = self.calls.setdefault(
                call.get("index", 0),
                {"id": call.get("id") or "", "name": "", "arguments": ""},
            )
            function = call.get("function") or {}
            slot["name"] += function.get("name") or ""
            slot["arguments"] += function.get("arguments") or ""
        self.text += piece
        return piece, bool(piece or delta.get("tool_calls"))

    def close_think(self) -> str:
        closing = "</think>" if self.in_think else ""
        self.in_think = False
        self.text += closing
        return closing

    def tool_calls(self) -> list[dict[str, str]] | None:
        # oMLX's parser format: flat {"id", "name", "arguments"} dicts.
        calls = [
            {
                "id": slot["id"],
                "name": slot["name"],
                "arguments": slot["arguments"] or "{}",
            }
            for _, slot in sorted(self.calls.items())
        ]
        return calls or None


# -- process management ----------------------------------------------------------


WATCHDOG_POLL_SECONDS = 2


def _watchdog_command(command: list[str]) -> list[str]:
    """Wrap ``command`` in a shell that leads its process group.

    The shell stops the whole group when oMLX (its parent) or the server exits,
    so a crashed or force-killed oMLX never leaves the server holding memory.
    """
    script = (
        'parent=$1; shift; "$@" & child=$!; '
        'while kill -0 "$parent" 2>/dev/null && kill -0 "$child" 2>/dev/null; '
        f"do sleep {WATCHDOG_POLL_SECONDS}; done; "
        'if kill -0 "$child" 2>/dev/null; then trap "" TERM; kill -TERM 0; fi; '
        'wait "$child"'
    )
    return ["/bin/sh", "-c", script, "omlx-watchdog", str(os.getpid()), *command]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _signal_group(group: int, sig: int) -> None:
    # The group already exited, or macOS reports EPERM as it holds only zombies.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, sig)


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):
        # macOS reports EPERM for a group that only holds zombies.
        return False
    return True


async def _wait_group_exit(
    group: int, timeout: float, resend: int | None = None
) -> bool:
    """Whether every process in ``group`` exited within ``timeout``.

    ``resend`` goes to the group again on each poll: a process forked while
    the first signal was in flight never got it.
    """
    deadline = time.monotonic() + timeout
    while _group_alive(group):
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(STOP_POLL_SECONDS)
        if resend is not None:
            _signal_group(group, resend)
    return True


def _failure_summary(path: Path, offset: int) -> str:
    try:
        with open(path, "rb") as log:
            log.seek(offset)
            lines = log.read().decode(errors="replace").splitlines()
    except OSError:
        return ""
    lines = [line.strip() for line in lines if line.strip()]
    errors = [line for line in lines if line.lower().startswith("error")]
    return "\n".join((errors or lines)[-LOG_TAIL_LINES:])


class ExternalEngine(BaseEngine):
    """Manage one local server process and translate its streaming responses."""

    engine_id: str
    _prefill_memory_guard_managed_externally = True
    supports_native_response_format = True

    def __init__(
        self, model_name: str, model_id: str, repo_id: str, log_dir: Path | None
    ):
        self._path = Path(model_name)
        self._model_id = model_id
        self._repo_id = repo_id
        self._label = EXTERNAL_ENGINES[self.engine_id]
        self._process: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._base_url = ""
        self._api_key = secrets.token_urlsafe(32)
        self._log_path = (
            log_dir / (self._repo_id.replace("/", "--") + ".log") if log_dir else None
        )
        self._log_offset = 0
        self._active = 0
        self._requests = 0
        self._live: dict[str, _LiveRequest] = {}
        self._tokenizer: Any = None
        self._model_type: str | None = None
        self._vision = False

    # -- identity ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return str(self._path)

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def model_type(self) -> str | None:
        return self._model_type

    @property
    def accepts_image_input(self) -> bool:
        return self._vision

    @property
    def log_path(self) -> Path | None:
        return self._log_path

    def _log_excerpt(self) -> str:
        if self._log_path is None:
            return "(logs are not saved to disk)"
        return (
            f"{_failure_summary(self._log_path, self._log_offset)} "
            f"(log: {self._log_path})"
        )

    def active_request_count(self) -> int:
        return self._active

    def has_active_requests(self) -> bool:
        return self.active_request_count() > 0

    @property
    def runtime_failed_reason(self) -> str | None:
        """Report unexpected exits so the pool can reload on the next request."""
        process = self._process
        if process is None or process.poll() is None:
            return None
        return f"{self._label} exited with code {process.returncode}: {self._log_excerpt()}"

    @contextlib.contextmanager
    def outside_requests(self, count: int = 1):
        """Keep the model active while the benchmark calls the child directly."""
        self._active += count
        try:
            yield
        finally:
            self._active -= count

    # -- lifecycle -----------------------------------------------------------------

    @abstractmethod
    async def _launch(self, port: int) -> tuple[list[str], dict[str, str]]: ...

    @abstractmethod
    async def _ready(self, client: httpx.AsyncClient, model: dict) -> None: ...

    @abstractmethod
    def _chat_options(self, body: dict, kwargs: dict) -> None: ...

    @abstractmethod
    def _sampling_options(self, body: dict, kwargs: dict) -> None: ...

    @abstractmethod
    def process_memory_bytes(self) -> int: ...

    @abstractmethod
    def reserved_bytes(self) -> int: ...

    def _count_tokens(self, text: str) -> int:
        return 1

    def _request_finished(self) -> None:
        pass

    def _check_chat_media(self, messages: list[dict[str, Any]]) -> None:
        _check_media(messages)

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=REQUEST_TIMEOUT_SECONDS,
            trust_env=False,
        )

    async def start(self) -> None:
        if self._process is not None:
            if self._process.poll() is None:
                return
            raise RuntimeError(self.runtime_failed_reason)
        port = _free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        command, env = await self._launch(port)
        logger.info(
            "%s: starting %s (log: %s)", self._label, " ".join(command), self._log_path
        )
        with contextlib.ExitStack() as stack:
            log = None
            if self._log_path is not None:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                log = stack.enter_context(open(self._log_path, "ab"))
                self._log_offset = log.tell()
            self._process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        try:
            self._client = self._new_client()
            model = await self._wait_until_ready()
            await self._ready(self._client, model)
        except BaseException:
            await self.stop()
            raise

    async def _served_model(self, client: httpx.AsyncClient) -> dict | None:
        try:
            response = await client.get("/v1/models", timeout=2)
            models = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        return next(
            (m for m in models.get("data", []) if m.get("id") == self._repo_id), None
        )

    async def _wait_until_ready(self) -> dict:
        assert self._client is not None and self._process is not None
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"{self._label} exited with code {self._process.returncode} "
                    f"while loading {self._path.name}: {self._log_excerpt()}"
                )
            model = await self._served_model(self._client)
            if model is not None:
                logger.info(
                    "%s: serving %s at %s", self._label, self._repo_id, self._base_url
                )
                return model
            await asyncio.sleep(STARTUP_POLL_SECONDS)
        raise RuntimeError(
            f"{self._label} did not serve {self._path.name} within "
            f"{STARTUP_TIMEOUT_SECONDS}s; see {self._log_path or 'the server output'}"
        )

    async def stop(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        process, self._process = self._process, None
        if process is None:
            return
        # A watchdog may exit before its children release their Metal buffers.
        group = process.pid
        _signal_group(group, signal.SIGTERM)
        if not await _wait_group_exit(
            group, STOP_TIMEOUT_SECONDS, resend=signal.SIGTERM
        ):
            logger.warning("%s: server ignored SIGTERM; killing it", self._label)
            _signal_group(group, signal.SIGKILL)
            await _wait_group_exit(group, STOP_TIMEOUT_SECONDS)
        await asyncio.to_thread(process.wait)

    # -- requests ------------------------------------------------------------------

    async def abort_all_requests(
        self, *, reason: str | None = None, error_code: str | None = None
    ) -> int:
        """End proxied requests by closing their server connections."""
        if reason is None or self._client is None:
            return 0
        aborted = len(self._live)
        for live in self._live.values():
            live.abort_reason = reason
        client, self._client = self._client, self._new_client()
        await client.aclose()
        return aborted

    def _request_body(
        self,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._repo_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
        }
        for key in (
            "frequency_penalty",
            "stop",
            "seed",
            "response_format",
            "ignore_eos",
        ):
            if kwargs.get(key) is not None:
                body[key] = kwargs[key]
        self._sampling_options(body, kwargs)
        return body

    async def _stream(
        self,
        body: dict[str, Any],
        request_id: str | None = None,
        path: str = "/v1/chat/completions",
    ) -> AsyncGenerator[GenerationOutput, None]:
        if self._client is None:
            raise RuntimeError(f"{self._label} engine is not started")
        body = {
            **body,
            "stream": True,
            "return_progress": True,
            "stream_options": {"include_usage": True},
        }
        state = _StreamState()
        request_id = request_id or uuid.uuid4().hex
        tracker = get_prefill_tracker()
        live = _LiveRequest(time.monotonic(), body.get("max_tokens"))
        self._live[request_id] = live
        self._active += 1
        self._requests += 1
        try:
            async with self._client.stream("POST", path, json=body) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")
                    if 400 <= response.status_code < 500:
                        raise InvalidRequestError(f"{self._label}: {detail[:500]}")
                    raise RuntimeError(
                        f"{self._label} returned HTTP {response.status_code}: {detail[:500]}"
                    )
                async for chunk in self._chunks(response):
                    if live.abort_reason is not None:
                        raise RequestAbortedError(
                            live.abort_reason, request_id=request_id
                        )
                    state.usage = chunk.get("usage") or state.usage
                    if isinstance(chunk.get("prompt_progress"), dict):
                        live.add_progress(chunk["prompt_progress"])
                        tracker.update(
                            request_id,
                            live.processed_tokens - live.cached_tokens,
                            live.prompt_tokens - live.cached_tokens,
                            self._model_id,
                            extra={
                                "prompt_tokens": live.prompt_tokens,
                                "cached_tokens": live.cached_tokens,
                                "prefill_started_at": time.monotonic()
                                - live.prefill_ms / 1000,
                            },
                        )
                    for choice in chunk.get("choices") or []:
                        piece, produced = state.add_choice(choice)
                        if not produced:
                            continue
                        live.add_tokens(self._count_tokens(piece), time.monotonic())
                        tracker.remove(request_id)
                        now = time.perf_counter()
                        state.first_token_at = state.first_token_at or now
                        yield GenerationOutput(
                            text=state.text,
                            new_text=piece,
                            finished=False,
                            prompt_tokens=live.prompt_tokens,
                            cached_tokens=live.cached_tokens,
                            first_token_at=state.first_token_at,
                            generated_at=now,
                        )
            yield self._final_output(state)
        except httpx.HTTPError as error:
            if live.abort_reason is None:
                raise
            raise RequestAbortedError(
                live.abort_reason, request_id=request_id
            ) from error
        finally:
            self._live.pop(request_id, None)
            tracker.remove(request_id)
            self._active -= 1
            self._request_finished()

    async def _chunks(self, response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"{self._label} error: {chunk['error']}")
            yield chunk

    @staticmethod
    def _final_output(state: _StreamState) -> GenerationOutput:
        closing = state.close_think()
        details = state.usage.get("prompt_tokens_details") or {}
        return GenerationOutput(
            text=state.text,
            new_text=closing,
            finished=True,
            finish_reason=state.finish_reason,
            prompt_tokens=state.usage.get("prompt_tokens", 0),
            completion_tokens=state.usage.get("completion_tokens", 0),
            cached_tokens=details.get("cached_tokens", 0),
            tool_calls=state.tool_calls(),
            first_token_at=state.first_token_at,
            generated_until=time.perf_counter(),
        )

    @staticmethod
    async def _collect(outputs: AsyncIterator[GenerationOutput]) -> GenerationOutput:
        final = await anext(outputs)
        async for output in outputs:
            final = output
        final.new_text = final.text
        return final

    # -- chat ----------------------------------------------------------------------

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        body = self._request_body(
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            kwargs,
        )
        self._check_chat_media(messages)
        body["messages"] = openai_messages(messages)
        if tools:
            body["tools"] = tools
        self._chat_options(body, kwargs)
        async with contextlib.aclosing(
            self._stream(body, kwargs.get("_request_id"))
        ) as outputs:
            async for output in outputs:
                yield output

    async def chat(
        self, messages: list[dict[str, Any]], *args, **kwargs
    ) -> GenerationOutput:
        return await self._collect(self.stream_chat(messages, *args, **kwargs))

    # -- plain completions -----------------------------------------------------------

    async def stream_generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        body = self._request_body(
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            {**kwargs, "stop": stop},
        )
        body.pop("thinking_token_budget", None)
        body["prompt"] = prompt
        outputs = self._stream(body, kwargs.get("_request_id"), "/v1/completions")
        async with contextlib.aclosing(outputs):
            async for output in outputs:
                yield output

    async def generate(
        self, prompt: str | list[int], *args, **kwargs
    ) -> GenerationOutput:
        return await self._collect(self.stream_generate(prompt, *args, **kwargs))

    # -- stats -----------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        return {
            "engine_type": self.engine_id,
            "model_name": self.model_name,
            "server": self._base_url,
            "log_path": str(self._log_path) if self._log_path else None,
            "running": self._process is not None and self._process.poll() is None,
            "requests": self._requests,
            "active_requests": self._active,
            "memory_budget_bytes": self.reserved_bytes(),
            "process_memory_bytes": self.process_memory_bytes(),
        }

    def get_cache_stats(self) -> dict[str, Any] | None:
        return None

    def benchmark_endpoint(self) -> dict[str, Any]:
        """Direct server access for the admin benchmark.

        Thinking is off so the benchmark measures plain prefill and decode, and
        EOS is ignored so each test decodes its full token budget.
        """
        if self._process is None or self._process.poll() is not None:
            raise RuntimeError(f"{self._label} engine is not started")
        return {
            "base_url": f"{self._base_url}/v1",
            "api_key": self._api_key,
            "model": self._repo_id,
            "extra_body": {"reasoning_effort": "none", "ignore_eos": True},
        }

    def _group_pids(self) -> list[int]:
        if self._process is None or self._process.poll() is not None:
            return []
        return list_process_group_pids(self._process.pid)

    def get_live_requests(self) -> dict[str, list[dict[str, Any]]]:
        """Rows for the admin dashboard's active-models card.

        The same prefilling/generating rows scheduler-backed engines produce,
        built from prompt_progress chunks and the streamed tokens.
        """
        now = time.monotonic()
        live = list(self._live.items())
        return {
            "prefilling": [
                req.prefill_row(rid, now)
                for rid, req in live
                if req.first_token_at is None
            ],
            "generating": [
                req.generating_row(rid, now)
                for rid, req in live
                if req.first_token_at is not None
            ],
        }
