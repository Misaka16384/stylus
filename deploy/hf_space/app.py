"""Stylus — Hugging Face Spaces (ZeroGPU + Gradio 5) App.

Standalone deployment serving `google/gemma-4-12B` Base + Comet champion PEFT LoRA
adapters (`Comet-4.1-Prelude` for `prl` and `Comet-4.1-Fugue` for `prb_prx`) with dynamic
per-request adapter switching via `peft` (`load_adapter` + `set_adapter`).

Privacy & Architecture:
- When invoked locally via `stylus draft --backend hf_space --base-url https://<user>-<space>.hf.space`
  (legacy alias: `asr`), the local `stylus` CLI runs deterministic LaTeX masking (`mask_text`)
  FIRST so this Space only ever sees placeholder-masked skeletons (`<MATH_1>`, `<CITE_1>`, etc.),
  never raw unpublished equations or BibTeX keys.
- Designed to be cleanly importable WITHOUT `torch`, `transformers`, `peft`, `spaces`,
  or `gradio` installed so all pure-Python helpers can be unit-tested offline.
"""

from __future__ import annotations

import inspect
import json
import os
import threading
from collections.abc import Mapping, Sequence
from typing import Any

# ---------------------------------------------------------------------------
# Inlined prompting constants & helpers (standalone parity with asr.prompting)
# ---------------------------------------------------------------------------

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

DEFAULT_BASE_MODEL = "google/gemma-4-12B"
DEFAULT_GPU_DURATION = 60
MAX_PROMPT_CHARS = 24_000
MAX_CANDIDATES = 8
MAX_NEW_TOKENS_CAP = 1024

SUPPORTED_STYLES: tuple[str, ...] = ("prl", "prb_prx")
STYLE_ALIASES: dict[str, str] = {
    "prl": "prl",
    "prb_prx": "prb_prx",
    "prb": "prb_prx",
    "prx": "prb_prx",
}

SAMPLE_MASKED_SKELETON = """[ROLE] derivation
[POINTS]
- We study the tight-binding Hamiltonian <MATH_1> on a two-dimensional square lattice of size <MATH_2> under periodic boundary conditions <CITE_1>.
- In the weak-coupling regime <MATH_3>, the single-particle gap remains finite and scales linearly with <MATH_4>.
- Numerical diagonalization up to <MATH_5> confirms that the low-energy spectrum agrees with the analytical estimate in <REF_1>."""


def format_completion_prompt(style: str, masked_skeleton: str) -> str:
    """Format the inference prompt prefix (exact parity with `asr.prompting`)."""
    skeleton = masked_skeleton.strip()
    return f"<|style:{style}|>\n### SKELETON\n{skeleton}\n### PARAGRAPH\n"


def strip_completion_markers(text: str) -> str:
    """Remove trailing end marker, stop sequences, and surrounding whitespace."""
    out = text
    for stop in STOP_SEQUENCES:
        idx = out.find(stop)
        if idx != -1:
            out = out[:idx]
    return out.strip()


def truncate_at_stop_sequences(text: str, *, keep_end_marker: bool = True) -> str:
    """Truncate generated text at the earliest stop sequence.

    If the earliest stop sequence is `END_MARKER` and `keep_end_marker` is True,
    keeps everything up to and including `END_MARKER` so callers can observe raw
    termination before running `strip_completion_markers`.
    """
    earliest_idx = -1
    earliest_stop = ""
    for stop in STOP_SEQUENCES:
        idx = text.find(stop)
        if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
            earliest_idx = idx
            earliest_stop = stop
    if earliest_idx == -1:
        return text
    if keep_end_marker and earliest_stop == END_MARKER:
        return text[: earliest_idx + len(END_MARKER)]
    return text[:earliest_idx]


def ensure_formatted_prompt(text: str, style: str) -> str:
    """Wrap raw skeleton text in the ASR completion template unless already formatted."""
    cleaned = (text or "").strip()
    if "<|style:" in cleaned and "### PARAGRAPH" in cleaned:
        return cleaned + "\n"
    return format_completion_prompt(style, cleaned)


# ---------------------------------------------------------------------------
# Configuration & validation helpers (pure Python, zero GPU/ML imports)
# ---------------------------------------------------------------------------


def parse_bool_env(value: str | None, default: bool = False) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def parse_adapter_spec(
    raw: str,
    explicit_subfolder: str | None = None,
) -> tuple[str, str | None]:
    """Parse an adapter spec supporting `repo_id`, `repo_id::subfolder`, or local paths."""
    spec = (raw or "").strip()
    if not spec:
        return "", None
    if "::" in spec:
        repo_or_path, sub = spec.split("::", 1)
        sub_clean = sub.strip().strip("/") or None
        return repo_or_path.strip(), sub_clean
    sub_clean = (explicit_subfolder or "").strip().strip("/") or None
    return spec, sub_clean


def get_runtime_config(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Read Space runtime settings from environment variables."""
    source = env if env is not None else os.environ
    base_model = (source.get("ASR_BASE_MODEL") or DEFAULT_BASE_MODEL).strip() or DEFAULT_BASE_MODEL

    adapters: dict[str, tuple[str, str | None]] = {}
    prl_repo, prl_sub = parse_adapter_spec(
        source.get("ASR_PRL_LORA", ""),
        source.get("ASR_PRL_LORA_SUBFOLDER"),
    )
    if prl_repo:
        adapters["prl"] = (prl_repo, prl_sub)

    prb_repo, prb_sub = parse_adapter_spec(
        source.get("ASR_PRB_LORA", ""),
        source.get("ASR_PRB_LORA_SUBFOLDER"),
    )
    if prb_repo:
        adapters["prb_prx"] = (prb_repo, prb_sub)

    try:
        gpu_duration = max(15, min(int(source.get("ASR_GPU_DURATION", DEFAULT_GPU_DURATION)), 300))
    except (TypeError, ValueError):
        gpu_duration = DEFAULT_GPU_DURATION

    hf_token = (source.get("HF_TOKEN") or source.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None

    return {
        "base_model": base_model,
        "adapters": adapters,
        "load_in_4bit": parse_bool_env(source.get("ASR_LOAD_IN_4BIT"), default=False),
        "sequential_seed": parse_bool_env(source.get("ASR_SEQUENTIAL_SEED"), default=False),
        "gpu_duration": gpu_duration,
        "hf_token": hf_token,
    }


def resolve_requested_style(
    style: str,
    available_adapters: Sequence[str] | None = None,
) -> str:
    """Normalize requested style and validate against loaded PEFT adapters (if any)."""
    raw = (style or "").strip().lower()
    if not raw:
        raw = "prl"

    avail = list(available_adapters) if available_adapters else []
    if avail and raw in avail:
        return raw

    resolved = STYLE_ALIASES.get(raw, raw)
    if avail:
        if resolved in avail:
            return resolved
        loaded_str = ", ".join(avail)
        raise ValueError(
            f"Requested style/adapter '{style}' is not loaded on this Space. "
            f"Loaded adapters: {loaded_str}. Check ASR_PRL_LORA / ASR_PRB_LORA Space variables."
        )

    return resolved


def clamp_generation_params(
    n: int,
    base_seed: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Clamp sampling parameters to safe bounds for shared ZeroGPU hosting."""
    return {
        "n": max(1, min(int(n), MAX_CANDIDATES)),
        "base_seed": int(base_seed),
        "temperature": max(0.0, min(float(temperature), 2.0)),
        "top_p": max(0.05, min(float(top_p), 1.0)),
        "max_tokens": max(32, min(int(max_tokens), MAX_NEW_TOKENS_CAP)),
    }


def build_response_payload(
    style: str,
    model_id: str,
    candidates: list[dict[str, Any]],
    *,
    adapter: str | None = None,
) -> str:
    """Serialize the standardized JSON response string returned by `generate_candidates`."""
    payload: dict[str, Any] = {
        "style": style,
        "model": model_id,
        "candidates": candidates,
    }
    if adapter is not None:
        payload["adapter"] = adapter
    return json.dumps(payload, ensure_ascii=False)


def format_candidates_markdown(payload_json: str) -> str:
    """Render JSON candidate payload into clean Markdown cards for the Gradio Web UI."""
    try:
        data = json.loads(payload_json)
    except json.JSONDecodeError:
        return f"```text\n{payload_json}\n```"

    style = data.get("style", "unknown")
    model = data.get("model", "unknown")
    adapter = data.get("adapter")
    cands = data.get("candidates", [])

    header_parts = [f"**Style:** `{style}`", f"**Base Model:** `{model}`"]
    if adapter:
        header_parts.append(f"**Active LoRA:** `{adapter}`")
    else:
        header_parts.append("**Active LoRA:** `none (base model)`")
    sections = [" | ".join(header_parts)]

    for cand in cands:
        idx = cand.get("index", 0)
        seed = cand.get("seed", 0)
        cleaned = strip_completion_markers(str(cand.get("raw_text", "")))
        sections.append(f"### Candidate {idx + 1} (`seed={seed}`)\n\n{cleaned}")

    return "\n\n---\n\n".join(sections)


# ---------------------------------------------------------------------------
# Hugging Face ZeroGPU `@spaces.GPU` safe fallback
# ---------------------------------------------------------------------------

try:
    import spaces  # type: ignore[import-not-found]

    HAS_SPACES = True
except ImportError:
    HAS_SPACES = False

    class _SpacesFallback:
        """No-op `@spaces.GPU` stub when `spaces` is not installed (local unit tests)."""

        @staticmethod
        def GPU(*args: Any, **kwargs: Any):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def _decorator(fn):
                return fn

            return _decorator

    spaces = _SpacesFallback()  # type: ignore[assignment]


_BOOT_CFG = get_runtime_config()
GPU_DURATION: int = int(_BOOT_CFG["gpu_duration"])

# ---------------------------------------------------------------------------
# Lazy / startup model + multi-adapter PEFT loader (ZeroGPU optimized)
# ---------------------------------------------------------------------------

_MODEL_LOCK = threading.Lock()
_MODEL: Any = None
_TOKENIZER: Any = None
_LOADED_ADAPTERS: list[str] = []
_ACTIVE_CONFIG: dict[str, Any] = _BOOT_CFG


def _load_base_model(
    base_model: str,
    *,
    load_in_4bit: bool,
    hf_token: str | None,
) -> Any:
    """Load `google/gemma-4-12B` Base (multimodal-aware) or any CausalLM in bf16 or 4-bit."""
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    # ZeroGPU GPUs (Blackwell / H200) natively support bf16; never probe CUDA
    # in the main process outside `@spaces.GPU` when `spaces` is installed.
    compute_dtype = torch.bfloat16
    if not HAS_SPACES and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        compute_dtype = torch.float16

    quant_cfg = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    cfg = AutoConfig.from_pretrained(base_model, token=hf_token)
    archs = list(getattr(cfg, "architectures", None) or [])
    is_mm = any(
        ("ConditionalGeneration" in a or "Multimodal" in a or "Gemma4" in a) for a in archs
    ) or str(getattr(cfg, "model_type", "")).startswith("gemma4")

    loader_cls = AutoModelForCausalLM
    if is_mm:
        for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
            if hasattr(transformers, cls_name):
                loader_cls = getattr(transformers, cls_name)
                break

    kwargs: dict[str, Any] = {
        "attn_implementation": "sdpa",
        "token": hf_token,
    }
    if quant_cfg is not None:
        kwargs["quantization_config"] = quant_cfg
        kwargs["device_map"] = {"": 0}
    elif HAS_SPACES or torch.cuda.is_available():
        # Per HF ZeroGPU guidance: place weights on CUDA at module startup so ZeroGPU
        # packs weights cleanly and streams them into VRAM on `@spaces.GPU` entry.
        kwargs["device_map"] = {"": "cuda"}
    else:
        kwargs["device_map"] = "auto"

    sig = inspect.signature(loader_cls.from_pretrained)
    if "dtype" in sig.parameters:
        kwargs["dtype"] = compute_dtype
    else:
        kwargs["torch_dtype"] = compute_dtype

    return loader_cls.from_pretrained(base_model, **kwargs)


def ensure_model_loaded() -> tuple[Any, Any, list[str], dict[str, Any]]:
    """Load the shared base model + configured PEFT LoRA adapters once (thread-safe)."""
    global _MODEL, _TOKENIZER, _LOADED_ADAPTERS, _ACTIVE_CONFIG

    if _MODEL is not None and _TOKENIZER is not None:
        return _MODEL, _TOKENIZER, _LOADED_ADAPTERS, _ACTIVE_CONFIG

    with _MODEL_LOCK:
        if _MODEL is not None and _TOKENIZER is not None:
            return _MODEL, _TOKENIZER, _LOADED_ADAPTERS, _ACTIVE_CONFIG

        import torch
        from transformers import AutoTokenizer

        cfg = get_runtime_config()
        base_model = cfg["base_model"]
        hf_token = cfg["hf_token"]

        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True, token=hf_token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model = _load_base_model(
            base_model,
            load_in_4bit=cfg["load_in_4bit"],
            hf_token=hf_token,
        )

        loaded_adapters: list[str] = []
        adapters_cfg: dict[str, tuple[str, str | None]] = cfg["adapters"]
        target_cuda = HAS_SPACES or torch.cuda.is_available()
        if adapters_cfg:
            from peft import PeftModel

            for adapter_name, (repo_or_path, subfolder) in adapters_cfg.items():
                adapter_kwargs: dict[str, Any] = {"adapter_name": adapter_name}
                if subfolder:
                    adapter_kwargs["subfolder"] = subfolder
                if hf_token:
                    adapter_kwargs["token"] = hf_token

                if not loaded_adapters:
                    model = PeftModel.from_pretrained(model, repo_or_path, **adapter_kwargs)
                else:
                    load_sig = inspect.signature(model.load_adapter)
                    if target_cuda and "torch_device" in load_sig.parameters:
                        adapter_kwargs["torch_device"] = "cuda:0" if cfg["load_in_4bit"] else "cuda"
                    model.load_adapter(repo_or_path, **adapter_kwargs)
                loaded_adapters.append(adapter_name)

            model.set_adapter(loaded_adapters[0])

        # Guarantee base + all loaded adapter weights reside on CUDA at startup for ZeroGPU packing
        if not cfg["load_in_4bit"] and target_cuda:
            model.to("cuda")

        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
            model.config.text_config.use_cache = True

        _MODEL = model
        _TOKENIZER = tokenizer
        _LOADED_ADAPTERS = loaded_adapters
        _ACTIVE_CONFIG = cfg
        return _MODEL, _TOKENIZER, _LOADED_ADAPTERS, _ACTIVE_CONFIG


def _resolve_model_device(model: Any) -> Any:
    import torch

    if hasattr(model, "device") and str(model.device) != "meta":
        return model.device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# ZeroGPU Inference Endpoint (`api_name="generate_candidates"`)
# ---------------------------------------------------------------------------


@spaces.GPU(duration=GPU_DURATION)
def generate_candidates_endpoint(
    prompt: str,
    style: str = "prl",
    n: int = 4,
    base_seed: int = 42,
    temperature: float = 0.45,
    top_p: float = 0.88,
    max_tokens: int = 640,
) -> str:
    """Generate Best-of-N candidates for a masked ASR completion prompt and return JSON."""
    if not prompt or not prompt.strip():
        raise ValueError("Prompt must not be empty.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(
            f"Prompt length ({len(prompt)} chars) exceeds limit ({MAX_PROMPT_CHARS} chars). "
            "Draft one paragraph skeleton at a time."
        )

    params = clamp_generation_params(n, base_seed, temperature, top_p, max_tokens)

    import torch

    model, tokenizer, loaded_adapters, cfg = ensure_model_loaded()
    resolved_style = resolve_requested_style(style, loaded_adapters)
    active_adapter = resolved_style if resolved_style in loaded_adapters else None

    stop_list = list(STOP_SEQUENCES)
    candidates: list[dict[str, Any]] = []

    with _MODEL_LOCK:
        if active_adapter is not None and hasattr(model, "set_adapter"):
            model.set_adapter(active_adapter)

        device = _resolve_model_device(model)
        encoded = tokenizer(prompt, return_tensors="pt").to(device)
        in_len = int(encoded["input_ids"].shape[-1])

        def _call_generate(gen_kwargs: dict[str, Any]):
            try:
                return model.generate(**gen_kwargs)
            except TypeError:
                # Fallback for transformers versions without stop_strings support
                fallback_kwargs = {
                    k: v for k, v in gen_kwargs.items() if k not in {"stop_strings", "tokenizer"}
                }
                return model.generate(**fallback_kwargs)

        do_sample = params["temperature"] > 0.0
        base_gen_kwargs: dict[str, Any] = {
            **encoded,
            "max_new_tokens": params["max_tokens"],
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "stop_strings": stop_list,
            "tokenizer": tokenizer,
        }
        if do_sample:
            base_gen_kwargs["temperature"] = params["temperature"]
            base_gen_kwargs["top_p"] = params["top_p"]

        with torch.inference_mode():
            if not do_sample:
                torch.manual_seed(params["base_seed"])
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(params["base_seed"])
                out_ids = _call_generate(base_gen_kwargs)
                decoded = tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True)
                raw_text = truncate_at_stop_sequences(decoded, keep_end_marker=True)
                for i in range(params["n"]):
                    candidates.append(
                        {"index": i, "seed": params["base_seed"] + i, "raw_text": raw_text}
                    )
            elif cfg["sequential_seed"] or params["n"] == 1:
                for i in range(params["n"]):
                    seed_i = params["base_seed"] + i
                    torch.manual_seed(seed_i)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed_i)
                    out_ids = _call_generate(base_gen_kwargs)
                    decoded = tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True)
                    raw_text = truncate_at_stop_sequences(decoded, keep_end_marker=True)
                    candidates.append({"index": i, "seed": seed_i, "raw_text": raw_text})
            else:
                # Fast batched Best-of-N generation (1 ZeroGPU batch instead of N sequential passes)
                torch.manual_seed(params["base_seed"])
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(params["base_seed"])
                batched_kwargs = {**base_gen_kwargs, "num_return_sequences": params["n"]}
                out_ids = _call_generate(batched_kwargs)
                for i in range(params["n"]):
                    decoded = tokenizer.decode(out_ids[i][in_len:], skip_special_tokens=True)
                    raw_text = truncate_at_stop_sequences(decoded, keep_end_marker=True)
                    candidates.append(
                        {"index": i, "seed": params["base_seed"] + i, "raw_text": raw_text}
                    )

    return build_response_payload(
        resolved_style,
        cfg["base_model"],
        candidates,
        adapter=active_adapter,
    )


def draft_skeleton_ui(
    skeleton: str,
    style: str = "prl",
    n: int = 4,
    base_seed: int = 42,
    temperature: float = 0.45,
    top_p: float = 0.88,
    max_tokens: int = 640,
) -> tuple[str, str]:
    """Web UI handler: wrap a skeleton in the ASR prompt template and return (markdown, raw_json)."""
    prompt = ensure_formatted_prompt(skeleton, style)
    payload_json = generate_candidates_endpoint(
        prompt=prompt,
        style=style,
        n=int(n),
        base_seed=int(base_seed),
        temperature=float(temperature),
        top_p=float(top_p),
        max_tokens=int(max_tokens),
    )
    return format_candidates_markdown(payload_json), payload_json


# ---------------------------------------------------------------------------
# Gradio 5 Web UI + Programmatic Endpoint (`build_gradio_app`)
# ---------------------------------------------------------------------------


def build_gradio_app():
    """Build the Gradio 5 Blocks application exposing Web UI + `generate_candidates` API."""
    import gradio as gr

    cfg = get_runtime_config()
    loaded_note = ", ".join(cfg["adapters"].keys()) if cfg["adapters"] else "none configured (base model only)"

    with gr.Blocks(title="Stylus — Comet-12B ZeroGPU") as demo:
        gr.Markdown(
            f"""# Stylus — Comet (*COndensed Matter Exposition Transformer*) on ZeroGPU

Draft **Physical Review Letters (`Comet-4.1-Prelude` / `prl`)** and **Physical Review B / X (`Comet-4.1-Fugue` / `prb_prx`)** LaTeX paragraphs from a Paragraph Skeleton IR using **`{cfg["base_model"]}`** (Base) + hot-swapped PEFT LoRAs (`{loaded_note}`).

> **Privacy Notice:** Do **NOT** paste confidential or unpublished raw LaTeX equations into a public Space!
> When calling this Space from the local CLI (`stylus draft --backend hf_space --base-url https://<user>-<space>.hf.space`, legacy alias `asr`), local `stylus` runs deterministic masking **first** so this Space only ever sees opaque placeholders (`<MATH_1>`, `<CITE_1>`, `<NUM_1>`), never your equations or BibTeX keys.

> **ZeroGPU Quota Tip:** Free Hugging Face accounts share daily ZeroGPU quota. Pass your own `HF_TOKEN` (Hugging Face PRO gets 8x daily quota & priority queue) via `export HF_TOKEN=hf_...` (or `$env:HF_TOKEN="hf_..."` in PowerShell).
"""
        )

        with gr.Tabs():
            with gr.Tab("Draft Paragraph"):
                with gr.Row():
                    ui_style = gr.Dropdown(
                        choices=list(SUPPORTED_STYLES),
                        value="prl",
                        label="Journal Style LoRA",
                    )
                    ui_n = gr.Slider(
                        minimum=1,
                        maximum=MAX_CANDIDATES,
                        step=1,
                        value=4,
                        label="Best-of-N Candidates",
                    )
                ui_skeleton = gr.Textbox(
                    lines=8,
                    value=SAMPLE_MASKED_SKELETON,
                    label="Paragraph Skeleton IR (use placeholders like <MATH_1> for confidential drafts)",
                    placeholder="Paste a masked Paragraph Skeleton IR or bullet notes...",
                )
                with gr.Accordion("Sampling Parameters", open=False):
                    with gr.Row():
                        ui_seed = gr.Number(value=42, precision=0, label="Base Seed")
                        ui_temp = gr.Slider(
                            minimum=0.0, maximum=1.5, step=0.05, value=0.45, label="Temperature"
                        )
                        ui_top_p = gr.Slider(
                            minimum=0.1, maximum=1.0, step=0.02, value=0.88, label="Top-p"
                        )
                        ui_max_tokens = gr.Slider(
                            minimum=64,
                            maximum=MAX_NEW_TOKENS_CAP,
                            step=32,
                            value=640,
                            label="Max New Tokens",
                        )

                ui_btn = gr.Button("Draft Candidates", variant="primary")
                ui_markdown = gr.Markdown(label="Drafted Candidates")
                with gr.Accordion("Raw JSON Output", open=False):
                    ui_json = gr.Code(language="json", label="JSON Payload")

                ui_btn.click(
                    fn=draft_skeleton_ui,
                    inputs=[ui_skeleton, ui_style, ui_n, ui_seed, ui_temp, ui_top_p, ui_max_tokens],
                    outputs=[ui_markdown, ui_json],
                    api_name="draft_skeleton",
                )

            with gr.Tab("Programmatic API (CLI / MCP)"):
                gr.Markdown(
                    """### Local CLI / MCP Integration (`POST /gradio_api/call/generate_candidates`)

Connect your local `stylus` CLI (legacy alias `asr`) so masking, hard-gate validation, unmasking, and cross-step drift auditing stay 100% local on your machine:

```bash
export HF_TOKEN="hf_..."   # Optional: private Spaces & HF PRO 8x ZeroGPU quota
stylus draft --backend hf_space --base-url https://<user>-<space>.hf.space --style prl --n 4 --input skeleton.txt
```

This tab also binds the exact programmatic Gradio 5 endpoint `api_name="generate_candidates"`.
"""
                )
                api_prompt = gr.Textbox(
                    lines=8,
                    value=format_completion_prompt("prl", SAMPLE_MASKED_SKELETON),
                    label="Formatted Masked Completion Prompt",
                )
                with gr.Row():
                    api_style = gr.Textbox(value="prl", label="style")
                    api_n = gr.Number(value=4, precision=0, label="n")
                    api_seed = gr.Number(value=42, precision=0, label="base_seed")
                with gr.Row():
                    api_temp = gr.Number(value=0.45, label="temperature")
                    api_top_p = gr.Number(value=0.88, label="top_p")
                    api_max_tokens = gr.Number(value=640, precision=0, label="max_tokens")

                api_btn = gr.Button("Call generate_candidates", variant="secondary")
                api_output = gr.Textbox(lines=10, label="JSON Response")

                api_btn.click(
                    fn=generate_candidates_endpoint,
                    inputs=[
                        api_prompt,
                        api_style,
                        api_n,
                        api_seed,
                        api_temp,
                        api_top_p,
                        api_max_tokens,
                    ],
                    outputs=[api_output],
                    api_name="generate_candidates",
                )

    return demo


def main() -> None:
    """Preload base model + LoRAs onto ZeroGPU CUDA emulation, then launch Gradio."""
    ensure_model_loaded()
    demo = build_gradio_app()
    demo.queue().launch()


if __name__ == "__main__":
    main()
