# SPDX-License-Identifier: Apache-2.0
from types import MethodType

from mlx_vlm.tools.parsers import qwen3_coder

from ..effort_history import EffortHistory, EffortPlan
from ..ernie5_5.processing import TokenizedPrompt

QWEN4_MOE_EFFORT_ALIASES = {
    "off": "off",
    "none": "off",
    "no_think": "off",
    "minimal": "low",
    "low": "low",
    "moderate": "high",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "maximum": "xhigh",
    "ultra": "xhigh",
}

AGNES_MOE_EFFORT_ALIASES = {
    **QWEN4_MOE_EFFORT_ALIASES,
    "moderate": "medium",
    "medium": "medium",
}


class Qwen4EffortHistory(EffortHistory):
    _aliases = QWEN4_MOE_EFFORT_ALIASES
    _default = "high"

    def _effort(self, options: dict) -> str:
        effort = str(options.get("reasoning_effort", "")).strip().lower()
        thinking = options.get("enable_thinking", self._enable_thinking)
        return self._aliases.get(effort, "off" if thinking is False else self._default)

    def template_kwargs(self, plan: EffortPlan, kwargs: dict | None) -> dict | None:
        if len(plan.changes) == 1:
            return kwargs
        return {
            **(kwargs or {}),
            "reasoning_effort": plan.changes[0][1],
            "_effort_plan": plan,
        }


class AgnesEffortHistory(Qwen4EffortHistory):
    _aliases = AGNES_MOE_EFFORT_ALIASES
    _default = "xhigh"


_TURN_END = "<|im_end|>\n"


def install_segment_chat(processor) -> None:
    tokenizer = processor.tokenizer
    render = type(tokenizer).apply_chat_template

    def apply_chat_template(
        tokenizer, messages, tokenize=False, continue_final_message=False, **kwargs
    ):
        partial = (
            continue_final_message and messages and messages[-1]["role"] == "assistant"
        )
        if partial:
            kwargs["add_generation_prompt"] = False
        plan = kwargs.pop("_effort_plan", None)
        close_think = False
        if isinstance(plan, EffortPlan):
            messages = list(messages)
            for index, effort in reversed(plan.changes[1:]):
                if index < len(messages):
                    instruction = (
                        "Reasoning effort is set to high."
                        if effort == "medium"
                        else f"Reasoning effort is set to {effort}."
                    )
                    messages.insert(
                        index,
                        {
                            "role": "system",
                            "content": instruction,
                        },
                    )
            # The native encoder opens <think> for every non-off leading instruction.
            close_think = (
                kwargs.get("add_generation_prompt", True)
                and plan.changes[-1][1] == "off"
            )
        token_ids = render(
            tokenizer, messages, tokenize=True, return_dict=False, **kwargs
        )
        if partial:
            token_ids = token_ids[: -len(tokenizer.encode(_TURN_END))]
        if close_think:
            token_ids.extend(tokenizer.tokenize_segment("</think>", allow_special=True))
        if tokenize:
            return token_ids
        text = render(tokenizer, messages, tokenize=False, **kwargs)
        if partial:
            text = text.removesuffix(_TURN_END)
        return TokenizedPrompt(text + "</think>" if close_think else text, token_ids)

    tokenizer.apply_chat_template = MethodType(apply_chat_template, tokenizer)
    processor.apply_chat_template = tokenizer.apply_chat_template
    tokenizer.has_tool_calling = True
    tokenizer.tool_call_start = qwen3_coder.tool_call_start
    tokenizer.tool_call_end = qwen3_coder.tool_call_end
    tokenizer.tool_parser = qwen3_coder.parse_tool_call
