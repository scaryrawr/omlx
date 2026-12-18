# SPDX-License-Identifier: Apache-2.0
"""Reasoning settings at completed chat prompt boundaries."""

import hashlib
import json
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass

from PIL import Image
from pydantic import BaseModel

from ..utils.image import compute_image_hash


@dataclass(frozen=True)
class EffortPlan:
    fingerprint: bytes
    changes: tuple[tuple[int, str], ...]


def _fingerprint_value(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    if isinstance(value, Image.Image):
        return compute_image_hash([value])
    raise TypeError(f"Unsupported message value: {type(value).__name__}")


class EffortHistory(ABC):
    """Remember effort changes for one loaded model without retaining messages."""

    def __init__(self, enable_thinking: bool | None):
        self._entries: OrderedDict[bytes, EffortPlan | None] = OrderedDict()
        self._lock = threading.Lock()
        self._enable_thinking = enable_thinking

    @abstractmethod
    def _effort(self, options: dict) -> str | None: ...

    @abstractmethod
    def template_kwargs(self, plan: EffortPlan, kwargs: dict | None) -> dict | None: ...

    def plan(
        self, messages: list[dict], tools: list[dict] | None, kwargs: dict | None
    ) -> EffortPlan | None:
        options = kwargs or {}
        if (
            not messages
            or messages[-1]["role"] not in ("user", "tool")
            or "chat_template" in options
        ):
            return None
        first = next(
            (i for i, msg in enumerate(messages) if msg["role"] == "user"), None
        )
        effort = self._effort(options)
        if first is None or effort is None:
            return None
        digest = hashlib.sha256(
            json.dumps(
                tools or [], ensure_ascii=False, default=_fingerprint_value
            ).encode()
        )
        prefixes = []
        for i, message in enumerate(messages):
            if i > first and message["role"] == "assistant":
                prefixes.append(digest.digest())
            digest.update(
                json.dumps(
                    message,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=_fingerprint_value,
                ).encode()
            )
        key = digest.digest()
        with self._lock:
            exact = self._entries.get(key)
            if exact and exact.changes[-1][1] == effort:
                return exact
            previous = next(
                (self._entries[k] for k in reversed(prefixes) if k in self._entries),
                None,
            )
        # Qwen4's leading off instruction suppresses even later thinking requests.
        if previous is None or previous.changes[0][1] == "off":
            return EffortPlan(key, ((first, effort),))
        changes = previous.changes
        if changes[-1][1] != effort:
            boundary = len(messages) - 1
            # Keep parallel tool results together for call-ID ordering.
            while (
                boundary > first
                and messages[boundary]["role"]
                == messages[boundary - 1]["role"]
                == "tool"
            ):
                boundary -= 1
            changes += ((boundary, effort),)
        return EffortPlan(key, changes)

    def remember(self, plan: EffortPlan) -> None:
        with self._lock:
            key = plan.fingerprint
            # The same messages can be generated with different settings. A
            # stateless continuation cannot identify the winning branch.
            self._entries[key] = plan if self._entries.get(key, plan) == plan else None
            self._entries.move_to_end(key)
            if len(self._entries) > 256:
                self._entries.popitem(last=False)
