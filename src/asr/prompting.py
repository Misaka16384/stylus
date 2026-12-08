"""Single source of truth for completion prompt formatting (train & serve parity).

Native Brain -> Guardrail -> Brush framing (`SKELETON -> PARAGRAPH`):
- Uses pure ASCII completion markers rather than chat templates or added special tokens.
- Works identically across Gemma 4 Base, Qwen3.5 Base, Qwen3 Base, and Ministral 3 Base.
- Avoids `<think>` leakage, AI-slop copy-bias, and conversational preambles.
- Keeps `embed_tokens` / `lm_head` untouched so LoRA GGUF adapters stay small and portable.
"""

from __future__ import annotations

END_MARKER = "<|end_paragraph|>"

STOP_SEQUENCES: tuple[str, ...] = (
    END_MARKER,
    "<|end_rewrite|>",
    "\n### ",
    "<|endoftext|>",
    "<eos>",
    "<end_of_turn>",
    "<|im_end|>",
)


def format_completion_prompt(style: str, masked_skeleton: str) -> str:
    """Format the inference/training prompt prefix (everything before target paragraph)."""
    skeleton = masked_skeleton.strip()
    return f"<|style:{style}|>\n### SKELETON\n{skeleton}\n### PARAGRAPH\n"


def format_training_example(style: str, masked_skeleton: str, masked_target: str) -> dict[str, str]:
    """Return prompt + completion fields for output-only-loss SFT trainers."""
    return {
        "prompt": format_completion_prompt(style, masked_skeleton),
        "completion": f"{masked_target.strip()}\n{END_MARKER}",
    }


def strip_completion_markers(text: str) -> str:
    """Remove trailing end marker and surrounding whitespace from raw model output."""
    out = text
    for stop in STOP_SEQUENCES:
        idx = out.find(stop)
        if idx != -1:
            out = out[:idx]
    return out.strip()

