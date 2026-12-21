# SPDX-License-Identifier: Apache-2.0
"""GGUF inference through Actual or upstream llama-server."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import TypeAdapter

from ..exceptions import InvalidRequestError
from ..utils.proc_memory import get_phys_footprint
from .external import ExternalEngine, _watchdog_command, openai_messages

LLAMA_BINARIES = {"actual": "actual-server", "llama_cpp": "llama-server"}
_TOKEN_IDS = TypeAdapter(list[int])


@dataclass(frozen=True)
class LlamaPlan:
    """Context allocation shared by pool admission and server startup."""

    context: int
    parallel: int
    options: dict[str, str]

    def kv_bytes(self, folder: str) -> int:
        """Estimate attention KV storage before the child reports its memory plan."""
        text = json.loads((Path(folder) / "config.json").read_text())["text_config"]
        layers = int(text.get("num_hidden_layers", 0))
        heads = int(text.get("num_key_value_heads", 0))
        dim = int(text.get("head_dim", 0))
        if not dim and text.get("num_attention_heads"):
            dim = int(text.get("hidden_size", 0)) // int(text["num_attention_heads"])
        if not layers or not heads or not dim:
            return 0
        if text.get("full_attention_interval"):
            layers //= int(text["full_attention_interval"])
        # GGML Q8_0 and Q4_0 store a two-byte scale for every 32 values.
        block_bytes = {"f16": 64, "bf16": 64, "q8_0": 34, "q4_0": 18}
        pair = sum(
            block_bytes[self.options.get(key, "f16")]
            for key in ("cache_type_k", "cache_type_v")
        )
        cells = self.context * layers
        if "sliding_kv_layers" in text:
            # llama-kv-cache-iswa adds the default 512-token microbatch to the window
            # and pads each slot to a multiple of 256 cells.
            window = min(self.context, int(text["sliding_window"]) + 512)
            cells = ((self.context + 255) // 256) * 256 * int(text["full_kv_layers"])
            cells += ((window + 255) // 256) * 256 * int(text["sliding_kv_layers"])
        return cells * self.parallel * heads * dim * pair // 32


def find_llama_binary(engine_id: str, configured: str | None) -> str | None:
    """Resolve a server executable, including GUI launches with a minimal PATH."""
    name = LLAMA_BINARIES[engine_id]
    if engine_id == "actual" and configured:
        path = Path(configured).expanduser()
        if not path.is_absolute() or path.name != name:
            return None
        return shutil.which(str(path))
    resources = Path(__file__).resolve().parents[2]
    if engine_id == "actual" and resources.parts[-2:] == ("Contents", "Resources"):
        bundled = shutil.which(str(resources.parent / "Helpers" / name))
        if bundled:
            return bundled
    search = [p for p in os.get_exec_path() if os.path.isabs(p)]
    search.extend(
        [str(Path.home() / ".local/bin"), "/opt/homebrew/bin", "/usr/local/bin"]
    )
    return shutil.which(name, path=os.pathsep.join(search))


class ServerTokenizer:
    """Use the vocabulary and template embedded in the loaded GGUF."""

    def __init__(self, client: httpx.Client, vocab_size: int):
        self.client = client
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.vocab_size

    def post(self, path: str, body: dict) -> dict:
        response = self.client.post(path, json=body)
        if 400 <= response.status_code < 500:
            raise InvalidRequestError(response.text[:500])
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object from {path}")
        return data

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        result = self.post(
            "/tokenize",
            {"content": text, "add_special": add_special_tokens, "parse_special": True},
        )
        return _TOKEN_IDS.validate_python(result["tokens"])

    def decode(self, tokens: list[int], **kwargs) -> str:
        content = self.post("/detokenize", {"tokens": tokens})["content"]
        if not isinstance(content, str):
            raise ValueError("Expected text from /detokenize")
        return content

    def apply_chat_template(
        self, messages, tools=None, tokenize=True, add_generation_prompt=True, **kwargs
    ):
        body = _chat_body(openai_messages(messages), tools, kwargs)
        body["add_generation_prompt"] = add_generation_prompt
        prompt = self.post("/apply-template", body)["prompt"]
        return self.encode(prompt, True) if tokenize else prompt


def _chat_body(messages, tools, template) -> dict:
    body = {"messages": messages}
    if tools:
        body["tools"] = tools
    if template:
        body["chat_template_kwargs"] = template
        if template.get("reasoning_effort"):
            body["reasoning_effort"] = template["reasoning_effort"]
    return body


class LlamaCppEngine(ExternalEngine):
    """Serve one discovered GGUF and its optional vision projector."""

    def __init__(
        self,
        engine_id: str,
        binary: str,
        model_name: str,
        model_id: str,
        log_dir: Path | None,
        plan: LlamaPlan,
        estimated_size: int,
        vision: bool,
    ):
        self.engine_id = engine_id
        super().__init__(model_name, model_id, model_id, log_dir)
        self._binary = binary
        self._plan = plan
        self._context = plan.context
        self._reserved = estimated_size + plan.kv_bytes(model_name)
        self._vision = vision
        self._tokenizer: ServerTokenizer | None = None

    async def _launch(self, port: int) -> tuple[list[str], dict[str, str]]:
        config = json.loads((self._path / "config.json").read_text())
        self._model_type = config["model_type"]
        source = config["omlx_gguf"]
        command = [
            self._binary,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--alias",
            self._repo_id,
            "--model",
            str(self._path / source["parts"][0]),
            "--parallel",
            str(self._plan.parallel),
            "--ctx-size",
            str(self._plan.context * self._plan.parallel),
            "--fit",
            "on",
            "--metrics",
            "--no-webui",
        ]
        if self._vision and source["projectors"]:
            command.extend(["--mmproj", str(self._path / source["projectors"][0])])
        for key, value in self._plan.options.items():
            if key == "spec_auto" and self.engine_id != "actual":
                continue
            command.extend(["--" + key.replace("_", "-"), value])
        if self.engine_id == "actual":
            command.extend(["--parent-pid", str(os.getpid()), "--fit-strict", "on"])
        else:
            command = _watchdog_command(command)
        env = {
            k: v
            for k, v in os.environ.items()
            if k in {"HOME", "PATH", "TMPDIR", "LANG"}
        }
        env["LLAMA_API_KEY"] = self._api_key
        return command, env

    async def _ready(self, client: httpx.AsyncClient, model: dict) -> None:
        response = await client.get("/props")
        response.raise_for_status()
        props = response.json()
        self._context = props["default_generation_settings"]["n_ctx"]
        self._vision = props.get("modalities", {}).get("vision", self._vision)
        if self.engine_id == "actual":
            self._reserved = props["aci"]["memory"]["planned"]["total"]
        self._reserved = max(self._reserved, self.process_memory_bytes())
        self._tokenizer = ServerTokenizer(
            httpx.Client(
                base_url=self._base_url,
                headers=client.headers,
                trust_env=False,
                timeout=client.timeout,
            ),
            model["meta"]["n_vocab"],
        )

    async def stop(self) -> None:
        if self._tokenizer is not None:
            self._tokenizer.client.close()
            self._tokenizer = None
        await super().stop()

    @property
    def max_context_tokens(self) -> int:
        return self._context

    def process_memory_bytes(self) -> int:
        if not self._process or self._process.poll() is not None:
            return 0
        return max(
            self._reserved, sum(get_phys_footprint(pid) for pid in self._group_pids())
        )

    def reserved_bytes(self) -> int:
        return self._reserved

    def _sampling_options(self, body: dict, kwargs: dict) -> None:
        body["repeat_penalty"] = body.pop("repetition_penalty")

    def _chat_options(self, body: dict, kwargs: dict) -> None:
        body.update(
            _chat_body(
                body["messages"], body.get("tools"), kwargs.get("chat_template_kwargs")
            )
        )
        for key in ("tool_choice", "parallel_tool_calls"):
            if kwargs.get(key) is not None:
                body[key] = kwargs[key]
        if kwargs.get("thinking_budget") is not None:
            body["reasoning_budget_tokens"] = kwargs["thinking_budget"]

    def count_chat_tokens(
        self, messages, tools=None, chat_template_kwargs=None, is_partial=None, **kwargs
    ) -> int:
        body = _chat_body(openai_messages(messages), tools, chat_template_kwargs)
        return int(
            self.tokenizer.post("/v1/chat/completions/input_tokens", body)[
                "input_tokens"
            ]
        )

    async def tokenize_chat(
        self,
        messages,
        tools=None,
        chat_template_kwargs=None,
        is_partial=None,
        add_generation_prompt=None,
        add_special_tokens=None,
    ):
        prompt = await asyncio.to_thread(
            self.tokenizer.apply_chat_template,
            messages,
            tools,
            tokenize=False,
            add_generation_prompt=not is_partial
            if add_generation_prompt is None
            else add_generation_prompt,
            **(chat_template_kwargs or {}),
        )
        return await asyncio.to_thread(
            self.tokenizer.encode, prompt, add_special_tokens is not False
        )
