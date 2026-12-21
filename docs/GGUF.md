# Serve GGUF models with oMLX

oMLX can run [Actual](https://github.com/actual-computer/actual-cpp), [llama.cpp](https://github.com/ggml-org/llama.cpp), or [Splash](Splash.md) in a separate process for each loaded GGUF language model. Clients use the same oMLX address, API key, and model IDs as for MLX. Actual's standalone server works without the Actual client or an account.

## Install a server on Apple Silicon

**macOS app:** A build made with `make app WITH_ACTUAL=1` contains the server. Leave **Settings → Integrations → External engines → Actual** on automatic detection. An explicit path overrides the copy inside the app. See [macOS packaging](../packaging/README.md) for build requirements.

**Homebrew:** Install the fork and Actual together with:

```sh
brew tap scaryrawr/formulae
brew install --HEAD --with-actual-server scaryrawr/formulae/omlx
```

The default installation skips Actual. If you already run a compatible oMLX build, `brew install scaryrawr/formulae/actual-server` installs just the [helper](https://github.com/scaryrawr/homebrew-formulae/blob/main/Formula/actual-server.rb). Both servers can coexist because the formula leaves the `llama-server` name to upstream llama.cpp.

**Local development:**

To build the pinned Actual revision with Metal, install the Xcode command line tools, then run this from the oMLX checkout with CMake installed:

```sh
make actual
```

With uv, you can instead run `make actual CMAKE='uvx --python 3.12 cmake'`. The build downloads the pinned source into `build/` and produces `build/actual/bin/actual-server`. In **Settings → Integrations → External engines**, enter the absolute path to that executable and click **Apply**. Keep it in place or install it in a permanent location before configuring the path. Only select an executable you trust: it runs as the oMLX user. **Detect automatically** clears the override.

For upstream llama.cpp, install a recent `llama-server` (e.g. `brew install llama.cpp`). The server must support `/v1/chat/completions/input_tokens`, `/apply-template`, `/tokenize`, and `/detokenize`. After checking the app bundle for Actual, oMLX looks for launchers on its `PATH`, in `~/.local/bin`, `/opt/homebrew/bin`, and `/usr/local/bin`. A menu bar app may have a different `PATH` from your terminal.

## Choose a model and engine

1. Use the dashboard's **GGUF only** download filter, or put the files in a subdirectory of a configured model directory. Keep all numbered shards together. For image input, include the matching `mmproj-*.gguf` projector. See [GGUF file discovery](Splash.md#gguf-models).
2. Open **Model Settings → Advanced → Engine**. **Auto** keeps Splash for models it can serve, then looks for Actual, then upstream llama.cpp. Select an engine explicitly to require it. The picker checks launcher availability; the server checks architecture, quantization, template, and projector support at load or request time.
3. Save and use the ID from `/v1/models`. Chat, completions, Responses, and Messages use the existing oMLX routes. Tool calling and structured responses depend on the model's template and server support.

## Memory and performance

**Concurrent requests** defaults to the oMLX scheduler setting. oMLX requests one context window per slot. For example, two slots with a 4,096-token window request 8,192 tokens of KV storage. Long contexts with many slots can require considerably more memory than the weight file alone. Lower the slot count or context window if loading fails.

Before loading, oMLX estimates KV storage from the model header when it supplies the attention dimensions. Actual uses strict memory fitting and reports its planned memory to oMLX. For upstream llama.cpp, oMLX tracks the process group footprint with the file and KV estimate as a lower bound. These estimates can differ from actual usage, particularly for hybrid and sliding-window architectures.

Set **GPU layers** to zero for CPU inference or leave it on Auto for server placement. **Flash Attention** and the K and V cache precisions apply to both engines. Quantized V caches can require Flash Attention. **MTP** controls Actual's automatic use of an embedded prediction head; enabling it requires a checkpoint and server with matching support to see speculative decoding. Each server owns its batching, tokenizer, and KV cache. MLX-specific cache and speculation settings do not apply.

## Comparing backends

Use one GGUF for both Actual and upstream llama.cpp, with the same context, number of slots, GPU placement, K/V precision, and Flash Attention setting. Measure Actual with MTP off and on separately; the server log reports whether a head loaded and how many drafts were accepted. For an MLX comparison, use the same base model and record the checkpoint's quantization. An MLX 4-bit checkpoint and a Q4_K_M GGUF can differ in precision, size, tokenization, and output.

Measure time to first content separately from decode speed, keep the output token count fixed, and record any cached prompt tokens. Compare a warmed single stream and concurrent streams separately. Short prompts on a single Mac do not establish performance for long contexts, sustained batches, mixed-model workloads, other Apple GPU generations, or model quality.

The child listens on loopback with a per-process API key. Unloading the model stops the child. If disk logging is enabled, check the `actual/` or `llama_cpp/` subdirectory of the configured log directory for launch and model errors.
