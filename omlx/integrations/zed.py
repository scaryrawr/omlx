# SPDX-License-Identifier: Apache-2.0
"""Zed editor integration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import json5

from omlx.integrations.base import (
    Integration,
    IntegrationContext,
    backup_then_write,
    chat_models,
)
from omlx.integrations.codex import is_codex_chat_model
from omlx.utils.install import get_cli_command_prefix

PROVIDER_ID = "omlx"
# The reasoning_effort values Zed accepts on OpenAI-compatible models; the
# server's "off"/"on" thinking stops are not expressible in Zed.
_ZED_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
# Zed requires a context window per model; an unknown window must not
# overstate a local limit the way Zed's large hosted defaults do.
_FALLBACK_CONTEXT_WINDOW = 32768


def zed_settings_path() -> Path:
    """Return Zed's settings file location."""
    return Path.home() / ".config" / "zed" / "settings.json"


def _zed_is_running() -> bool:
    """True when the Zed desktop app is running (never launches it)."""
    try:
        proc = subprocess.run(
            ["osascript", "-e", 'application "Zed" is running'],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and proc.stdout.strip().lower() == "true"


def zed_reasoning_effort(info: dict) -> str | None:
    """Return the effort Zed sends when thinking is enabled, or None."""
    if info.get("enable_thinking") is False:
        return None
    efforts = [
        level for level in info.get("reasoning_levels") or () if level in _ZED_EFFORTS
    ]
    if not efforts:
        return None
    return "high" if "high" in efforts else efforts[0]


def zed_provider_config(ctx: IntegrationContext) -> dict:
    """Build the omlx entry for Zed's language_models.openai_compatible."""
    entries = []
    for model_id, info in chat_models(ctx, prefer_public_inventory=True).items():
        if not is_codex_chat_model(info):
            continue
        context_window = info.get("max_context_window")
        if not isinstance(context_window, int) or context_window <= 0:
            context_window = _FALLBACK_CONTEXT_WINDOW
        entry: dict = {
            "name": model_id,
            "max_tokens": context_window,
            "capabilities": {
                "tools": True,
                "images": info.get("model_type") == "vlm",
                "parallel_tool_calls": False,
                "prompt_cache_key": False,
                "chat_completions": True,
                "interleaved_reasoning": False,
                "max_tokens_parameter": False,
            },
        }
        max_tokens = info.get("max_tokens")
        if isinstance(max_tokens, int) and max_tokens > 0:
            entry["max_output_tokens"] = max_tokens
        effort = zed_reasoning_effort(info)
        if effort is not None:
            entry["reasoning_effort"] = effort
        entries.append(entry)
    return {"api_url": ctx.openai_base_url, "available_models": entries}


class ZedIntegration(Integration):
    """Register the oMLX model catalog in Zed's global settings."""

    def __init__(self):
        super().__init__(
            name="zed",
            display_name="Zed",
            type="config_file",
            install_check="zed",
            install_hint="brew install --cask zed",
            # Zed switches models in its agent panel; there is no config or
            # CLI default model for the launcher to seed.
            requires_model_selection=False,
        )

    def get_command(self, ctx: IntegrationContext) -> str:
        command = f"{get_cli_command_prefix()} launch zed"
        return f"{command} --model {ctx.model}" if ctx.model else command

    def configure(self, ctx: IntegrationContext) -> None:
        provider = zed_provider_config(ctx)
        if not provider["available_models"]:
            print(
                "Warning: the oMLX server reported no chat models; "
                "the Zed configuration was not changed."
            )
            return
        # The catalog lists alias display ids; resolve the requested model
        # the same way so an alias never reads as "missing".
        selected_id = (
            ctx.models_status_map.get(ctx.model, {}).get("model_alias") or ctx.model
        )
        if ctx.model and selected_id not in {
            entry["name"] for entry in provider["available_models"]
        }:
            print(
                f"Warning: model '{ctx.model}' is not in the oMLX catalog; "
                "Zed will not list it."
            )
        path = zed_settings_path()
        if path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink: {path}")
        try:
            original = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            original = None
        try:
            existing = (
                json5.loads(original, allow_duplicate_keys=False)
                if original is not None and original.strip()
                else {}
            )
            if not isinstance(existing, dict):
                raise ValueError("config must contain one JSON object")
            language_models = existing.get("language_models", {})
            if not isinstance(language_models, dict):
                raise ValueError("language_models must be an object")
            providers = language_models.get("openai_compatible", {})
            if not isinstance(providers, dict):
                raise ValueError("openai_compatible must be an object")
            providers = {**providers, PROVIDER_ID: provider}
            existing["language_models"] = {
                **language_models,
                "openai_compatible": providers,
            }
            payload = (
                json.dumps(existing, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
        except ValueError as exc:
            raise ValueError(
                f"Cannot update {path}: {exc}. Config was not changed."
            ) from exc
        if original == payload:
            return
        backup_then_write(path, payload, note="Zed config")

    def launch(self, ctx: IntegrationContext) -> None:
        self.configure(ctx)
        env = self._scrubbed_env()
        # Zed reads the provider key from the environment derived from the
        # provider id; settings.json never holds it. A running Zed keeps the
        # environment it started with, so only a restart picks the key up.
        env["OMLX_API_KEY"] = ctx.auth_token
        if ctx.api_key and _zed_is_running():
            print("Zed is already running — restart it to load the oMLX API key.")
        sys.stdout.flush()
        sys.stderr.flush()
        os.execvpe("zed", ["zed", *ctx.extra_args], env)
