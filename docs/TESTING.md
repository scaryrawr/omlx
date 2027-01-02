# Testing

## Where tests live

| Folder | Covers | Runner |
|---|---|---|
| `tests/` | Server, engines, caches, model patches, oQ, cluster | pytest |
| `tests/integration/` | Running servers and real checkpoints | pytest, opt-in |
| `apps/omlx-web/tests/` | Web UI, in Python and in `*.test.cjs` scripts | pytest, `node --test` |
| `apps/omlx-mac/Tests/python/` | macOS app parts that Python can drive | pytest |
| `apps/omlx-mac/Tests/oMLXTests/` | macOS app | xcodebuild |
| `apps/omlx-cuda-helper/tests/` | Linux Prefill Accelerator helper | pytest |

Tests in `tests/` must not import from `apps/`. CI deletes `apps/` after the main run, then checks that the server still collects its tests and starts in API-only mode.

## Running tests

Run the tests for the code you changed first, then the default suite.

```bash
python -m pytest tests/test_scheduler.py    # the area you changed
python -m pytest                            # default suite
cd apps/omlx-web/tests && node --test       # web UI scripts
```

The default suite runs every pytest folder above. It skips tests marked `slow`, which load real models, and `integration`, which need a running server. Select them with `-m slow` or `-m integration`, and read the test file for the model or environment variable it needs.

The macOS app tests run with Xcode. Add `-only-testing:oMLXTests/<TestClass>` to run one class.

```bash
xcodebuild -project apps/omlx-mac/oMLX.xcodeproj -scheme oMLX -destination 'platform=macOS' test
```

`ServerProcessIntegrationTests` start a real server only with `TEST_RUNNER_OMLX_INTEGRATION=1`. Also set `TEST_RUNNER_OMLX_PYTHON_OVERRIDE` to a Python with the oMLX dependencies, `TEST_RUNNER_PYTHONPATH` to the repository root and `apps/omlx-web`, and `TEST_RUNNER_OMLX_BASE_PATH` to a new empty folder, so the tests never start your own server.

## What skips where

| Tests | Skip unless |
|---|---|
| Custom kernel tests | The kernels are built with `make kernels`. CI does not build them. |
| NAX kernel tests | The GPU has tensor units (M5). |
| Transformers engine tests | PyTorch with MPS is installed. |
| CUDA cases in `apps/omlx-cuda-helper/tests/` | CUDA is available. On a Mac the other cases run the helper stages on Metal. |

## CI

PRs and pushes to `main` run the default suite on Python 3.11 with three workers, then the web UI script tests, the API-only server check, and the macOS app build and tests. A daily run, which can also be started by hand, covers Python 3.11, 3.12, 3.13 and 3.14. Each run lists the 50 slowest tests and uploads `test-results.xml`.

Workers take whole test files. A test that keeps the GPU busy for seconds can hit the Metal GPU timeout while other workers use the GPU. When CI reports `kIOGPUCommandBufferCallbackErrorTimeout` for a test, add it to `_GPU_SERIAL_TESTS` in `tests/conftest.py`, which runs those tests on one worker.

## Writing tests

The general test rules are in `AGENTS.md`. In this repository:

- Build tiny random-weight models from a config. Tests in the default suite never download model weights.
- Reuse the fixtures in `tests/conftest.py`, such as `mock_model`, `mock_tokenizer`, `sample_request_factory`, `tmp_cache_dir`, `write_gguf` and `mock_cluster_ssh`. The autouse `cluster_home` fixture gives each test its own cluster folder.
- Check a kernel or fused path against the plain path on the same inputs, bit for bit when the kernel is meant to be exact.
- Keep recorded reference outputs in `tests/fixtures/`, next to the `record_*.py` script that writes them.

## Special cases

- **Prefill Accelerator contract.** `tests/test_prefill_helper.py` compares each family's arrays with `tests/fixtures/prefill_contract/<family>/`. When the arrays change on purpose, raise the adapter's `contract` and record again with `python tests/fixtures/record_prefill_contract.py <family> --force`. Linux helpers are then refused for that family until their own contract is raised.
- **mlx-lm or mlx-vlm pin changes.** Run `tests/test_vlm_batch_kv_capacity.py`. It compares the patched batch cache with the installed, unpatched one.
- **Cluster mesh.** No test crosses a cable. Check changes to mesh setup on three Macs cabled as a mesh.

## Real-model checks

Unit tests do not replace a real-model check for inference or cache changes. Start the server on a free port with its own `--base-path`. Compare `main` and your branch with the same model, prompt, sampling and cache state, and say what remains untested.

## Fork-specific checks

### Live chat compatibility smoke

Against an isolated server, run
`OMLX_BASE_URL=http://127.0.0.1:18080 OMLX_TEST_MODEL=Qwen3.5-9B-oQ4e-mtp uv run --python python3.12 pytest tests/integration/test_live_tool_calling.py -m integration`.
The selected model must appear in `/v1/models`. Cases cover streaming and
non-streaming tool-call round trips, token usage, chat logprobs and top alternatives,
and chat-backed decision readouts. Enable native MTP in the isolated model settings
to exercise multi-token verification too. Keep the server's base path and `HOME`
isolated so startup cannot overwrite the running service's cluster shim.

Run `uv run --python python3.12 pytest tests/integration/test_responses_tool_merge.py`
for mocked protocol checks. The Anthropic cases verify that generation and token
counting share the same tools, thinking, reasoning effort, and multimodal
processor options, and that template errors remain visible on both endpoints.

### Claude launcher tests

Run `python -m pytest -q tests/test_cli.py tests/test_integrations.py` to check model selection, saved tier precedence, and the final Claude Code environment. Mixed-context cases verify that the selected initial model is passed through `ANTHROPIC_MODEL` and that the process-wide context and auto-compact limits use the smallest known context window across the initial model, configured tiers, and discoverable chat models. Larger models consequently compact at that shared limit; models without reported limits cannot contribute a limit.

Run `UV_PYTHON=python3.12 uv run --python python3.12 pytest tests/test_integrations.py tests/test_cli.py tests/test_v1_models_visibility.py tests/test_server.py` for Claude gateway discovery.
These tests cover the launch environment, discovery filtering and authentication, unchanged standard model IDs, streaming Messages, token counts, and exposed-profile settings.
Gateway IDs wrap the served ID with `omlx-claude/`, including the initial model and configured tiers.

### Batched DFlash drafter

Run `UV_PYTHON=python3.12 uv run --python python3.12 pytest tests/test_mlx_vlm_qwen4_exp_compat.py tests/test_dflash_model_types.py tests/test_model_loading.py -q -k "dflash or native_verify_starts or mtp_one_row_step"` for Qwen3.8 Flash Next.
The tiny Qwen4 tests check completed-layer stream means with two/four streams, deferred writes on/off, and prefill, single-token, and batched inputs. They also cover capture ordering, final logits and native MTP residuals, rejection rollback, unequal batch acceptance, scoped decode observation, DFlash2 proposals, and failed-forward cleanup.
The loader test requires DFlash dispatch with native MTP disabled.
The native MTP tests retain raw hyperstream hidden states and one transaction per verification.
These tests do not load real checkpoints or measure speed.

### LoRA adapters

Run `python -m pytest -q tests/test_lora_adapter.py tests/test_lora_adapters.py tests/test_oqh.py -k "lora or adapter or fold"` after `make kernels`, plus `tests/test_admin_model_settings.py tests/test_model_settings.py tests/test_model_discovery.py tests/test_accuracy_upload.py tests/test_engine_pool.py -k "lora or adapter"`. Tiny models check that PEFT and mlx-format adapters add the scaled update (per-module `alpha_pattern` included) on dense and quantized projections, that routed expert `down_proj` factors match the merged per-expert weights on float and quantized switch layers, that a refused adapter leaves the model unchanged, which PEFT options and targets are refused, and that the SSD cache numerics change with the adapter. The oQh cases wrap the MLP and routed expert projections of tiny oQh Qwen3.5 checkpoints and require the fused MLP to be released and the output to match the float twin with the same adapter; a trellis MoE case adapts the shared expert, which then runs outside the fused launch, and compares it with the unfused projections. The engine pool cases check that adapter entries keep native MTP and refuse the settings the LoRA conflict list names. The settings cases verify that legacy paths are ignored and new writes are rejected. For a real adapter, compare each wrapped projection with the PEFT tensors read by key. Send a deterministic prompt to the base, adapter and base again through the API. Check that the adapter changes logprobs and that both base runs agree.
