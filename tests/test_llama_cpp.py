# SPDX-License-Identifier: Apache-2.0
"""GGUF launch, native tokenization and streaming contracts."""

import json
import os

import httpx
import pytest

from omlx.engine import llama_cpp
from omlx.engine.llama_cpp import LlamaCppEngine, LlamaPlan, find_llama_binary
from omlx.model_discovery import discover_models
from omlx.model_settings import ModelSettings


def test_app_prefers_embedded_actual_unless_configured(tmp_path, monkeypatch):
    contents = tmp_path / "Moved App.app/Contents"
    module = contents / "Resources/omlx/engine/llama_cpp.py"
    monkeypatch.setattr(llama_cpp, "__file__", str(module))
    system = tmp_path / "bin/actual-server"
    bundled = contents / "Helpers/actual-server"
    for binary in (system, bundled):
        binary.parent.mkdir(parents=True)
        binary.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(system.parent))
    assert find_llama_binary("actual", None) == str(bundled)
    assert find_llama_binary("actual", str(system)) == str(system)
    bundled.unlink()
    assert find_llama_binary("actual", None) == str(system)


@pytest.fixture
def engine(tmp_path, write_gguf):
    folder = tmp_path / "models" / "tiny"
    folder.mkdir(parents=True)
    for index in (1, 2):
        write_gguf(
            folder / f"tiny-{index:05d}-of-00002.gguf",
            {
                "general.architecture": "llama",
                "tokenizer.ggml.tokens": ["a", "b"],
                "llama.block_count": 24,
                "llama.attention.head_count_kv": 2,
                "llama.attention.head_count": 14,
                "llama.embedding_length": 896,
            },
        )
    write_gguf(folder / "mmproj-f16.gguf", {"general.architecture": "clip"})
    model = discover_models(folder.parent, tmp_path / "gguf")["tiny"]
    return LlamaCppEngine(
        "actual",
        "/bin/actual-server",
        model.model_path,
        model.model_id,
        None,
        LlamaPlan(4096, 2, {"cache_type_k": "q8_0"}),
        model.estimated_size,
        True,
    )


async def test_actual_uses_first_shard_and_per_slot_context(engine):
    command, env = await engine._launch(9001)
    args = dict(zip(command[1::2], command[2::2], strict=True))
    assert args["--host"] == "127.0.0.1"
    assert args["--parent-pid"] == str(os.getpid())
    assert args["--fit-strict"] == "on"
    assert args["--model"] == f"{engine.model_name}/split/tiny-00001-of-00002.gguf"
    assert args["--mmproj"] == f"{engine.model_name}/mmproj-f16.gguf"
    assert (args["--ctx-size"], args["--parallel"], args["--cache-type-k"]) == (
        "8192",
        "2",
        "q8_0",
    )
    assert env["LLAMA_API_KEY"] not in command


def test_inkling_kv_counts_repeated_full_and_windowed_layers(tmp_path, write_gguf):
    folder = tmp_path / "models" / "inkling"
    write_gguf(
        folder / "mini.gguf",
        {
            "general.architecture": "inkling2_loop",
            "inkling2_loop.block_count": 24,
            "inkling2_loop.loop.start": 6,
            "inkling2_loop.loop.end": 18,
            "inkling2_loop.loop.count": 3,
            "inkling2_loop.attention.head_count_kv": [8] * 24,
            "inkling2_loop.attention.key_length": 128,
            "inkling2_loop.attention.sliding_window": 1024,
            "inkling2_loop.attention.sliding_window_pattern": ([True] * 5 + [False])
            * 4,
        },
    )
    model = discover_models(folder.parent, tmp_path / "gguf")["mini"]
    assert LlamaPlan(4096, 2, {}).kv_bytes(model.model_path) == 771751936


def test_admission_includes_kv_for_all_slots(engine):
    plan = LlamaPlan(4096, 2, {})
    assert plan.kv_bytes(engine.model_name) == 100663296
    quantized = LlamaPlan(4096, 2, {"cache_type_k": "q8_0"})
    assert quantized.kv_bytes(engine.model_name) == 77070336


def test_launch_options_reject_unknown_flags():
    with pytest.raises(ValueError, match="extra_forbidden"):
        ModelSettings.from_dict({"llama_options": {"host": "0.0.0.0"}})


async def test_chat_counts_native_tokens_and_closes_cancelled_stream(engine):
    seen = {}

    def serve(request):
        path = request.url.path
        if path == "/props":
            return httpx.Response(
                200,
                json={
                    "default_generation_settings": {"n_ctx": 4096},
                    "aci": {"memory": {"planned": {"total": 8192}}},
                },
            )
        seen[path] = json.loads(request.content)
        if path.endswith("/input_tokens"):
            return httpx.Response(200, json={"input_tokens": 37})
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: [DONE]\n\n',
        )

    await engine._launch(9001)
    transport = httpx.MockTransport(serve)
    engine._base_url = "http://actual"
    engine._client = httpx.AsyncClient(base_url=engine._base_url, transport=transport)
    await engine._ready(engine._client, {"meta": {"n_vocab": 2}})
    engine.tokenizer.client.close()
    engine.tokenizer.client = httpx.Client(
        base_url=engine._base_url, transport=transport
    )
    try:
        messages = [{"role": "user", "content": "Hello"}]
        assert len(engine.tokenizer) == 2
        assert engine.count_chat_tokens(messages) == 37
        stream = engine.stream_chat(
            messages, thinking_budget=32, repetition_penalty=1.1
        )
        assert (await anext(stream)).new_text == "a"
        await stream.aclose()
        assert engine.active_request_count() == 0
        body = seen["/v1/chat/completions"]
        assert body["messages"] == seen["/v1/chat/completions/input_tokens"]["messages"]
        assert (body["repeat_penalty"], body["reasoning_budget_tokens"]) == (1.1, 32)
    finally:
        await engine.stop()
