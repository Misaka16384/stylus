"""Tests for Hugging Face Spaces (ZeroGPU / Gradio 5+) backend and standalone Space app."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx
import pytest
import yaml

from asr.config import AppConfig, SamplingConfig, ServingConfig, StyleProfile, load_config
from asr.hf_space import (
    HfSpaceBackend,
    normalize_space_url,
    parse_sse_lines,
    resolve_adapter_style,
)
from asr.pipeline import draft_paragraph
from asr.prompting import (
    END_MARKER,
    STOP_SEQUENCES,
    format_completion_prompt,
    strip_completion_markers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy" / "hf_space"


def _load_deploy_app_module():
    app_path = DEPLOY_DIR / "app.py"
    spec = importlib.util.spec_from_file_location("asr_hf_space_deploy_app", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_style(
    *,
    lora_id: int = 0,
    lora_path: str = "models/loras/asr-prl.gguf",
    model_name: str | None = None,
    n: int = 4,
) -> StyleProfile:
    return StyleProfile(
        display_name="PRL Short Letter" if lora_id == 0 else "PRB / PRX Long Paper",
        description="Test style profile",
        lora_id=lora_id,
        lora_path=lora_path,
        model_name=model_name,
        sampling=SamplingConfig(
            n=n,
            temperature=0.45,
            top_p=0.88,
            max_tokens=640,
        ),
    )


def _sse_complete_body(payload_obj: dict) -> str:
    payload_str = json.dumps(payload_obj, ensure_ascii=False)
    gradio_list = json.dumps([payload_str], ensure_ascii=False)
    return (
        ": keepalive comment\n\n"
        "event: heartbeat\n"
        "data: null\n\n"
        "event: generating\n"
        "data: [\"...\"]\n\n"
        "event: complete\n"
        f"data: {gradio_list}\n\n"
    )


async def test_hf_space_generate_candidates_sse_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    seen_requests: list[tuple[str, str, dict, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization")
        if request.method == "POST" and request.url.path == "/gradio_api/call/generate_candidates":
            body = json.loads(request.content.decode("utf-8"))
            seen_requests.append((request.method, str(request.url), body, auth))
            return httpx.Response(200, json={"event_id": "evt-42"})

        if (
            request.method == "GET"
            and request.url.path == "/gradio_api/call/generate_candidates/evt-42"
        ):
            seen_requests.append((request.method, str(request.url), {}, auth))
            space_payload = {
                "style": "prl",
                "model": "google/gemma-4-12B",
                "adapter": "prl",
                "candidates": [
                    {
                        "index": 0,
                        "seed": 42,
                        "raw_text": "We analyze <MATH_1> on a square lattice <CITE_1>.\n<|end_paragraph|>",
                    },
                    {
                        "index": 1,
                        "seed": 43,
                        "raw_text": "We examine <MATH_1> on a square lattice <CITE_1>.\n### SKELETON\nextra",
                    },
                    {
                        "index": 2,
                        "seed": 44,
                        "raw_text": "We study <MATH_1> on a square lattice <CITE_1>.<|end_paragraph|> trailing",
                    },
                    {
                        "index": 3,
                        "seed": 45,
                        "raw_text": "  We investigate <MATH_1> on a square lattice <CITE_1>.  ",
                    },
                ],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=_sse_complete_body(space_payload),
            )

        return httpx.Response(404, text="not found")

    serving = ServingConfig(base_url="https://alice-asr-space.hf.space/", timeout_seconds=90.0)
    backend = HfSpaceBackend(serving, transport=httpx.MockTransport(handler))
    prompt = format_completion_prompt("prl", "- Study <MATH_1> on a square lattice <CITE_1>.")
    style = _make_style(lora_id=0, lora_path="models/loras/asr-prl.gguf", n=4)

    candidates = await backend.generate_candidates(prompt, style, n=4, base_seed=42)

    assert len(candidates) == 4
    assert [c.index for c in candidates] == [0, 1, 2, 3]
    assert [c.seed for c in candidates] == [42, 43, 44, 45]
    assert candidates[0].raw_text.endswith("<|end_paragraph|>")
    assert candidates[0].cleaned_text == "We analyze <MATH_1> on a square lattice <CITE_1>."
    assert candidates[1].cleaned_text == "We examine <MATH_1> on a square lattice <CITE_1>."
    assert candidates[2].cleaned_text == "We study <MATH_1> on a square lattice <CITE_1>."
    assert candidates[3].cleaned_text == "We investigate <MATH_1> on a square lattice <CITE_1>."

    assert len(seen_requests) == 2
    post_method, post_url, post_body, post_auth = seen_requests[0]
    assert post_method == "POST"
    assert post_url == "https://alice-asr-space.hf.space/gradio_api/call/generate_candidates"
    assert post_body == {"data": [prompt, "prl", 4, 42, 0.45, 0.88, 640]}
    assert post_auth is None

    get_method, get_url, _get_body, get_auth = seen_requests[1]
    assert get_method == "GET"
    assert get_url == "https://alice-asr-space.hf.space/gradio_api/call/generate_candidates/evt-42"
    assert get_auth is None


async def test_hf_space_privacy_pipeline_only_transmits_masked_placeholders() -> None:
    """Verify `draft_paragraph` masks locally BEFORE calling HfSpaceBackend and unmasks cleanly."""
    captured_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            captured_prompts.append(body["data"][0])
            assert body["data"][1] == "prb_prx"
            return httpx.Response(200, json={"event_id": "evt-priv"})

        space_payload = {
            "style": "prb_prx",
            "model": "google/gemma-4-12B",
            "candidates": [
                {
                    "index": 0,
                    "seed": 100,
                    "raw_text": (
                        "We consider the effective model <MATH_1> at coupling <NUM_1> "
                        "following the construction in <CITE_1>, where the bulk gap "
                        "remains finite throughout the topological phase.\n<|end_paragraph|>"
                    ),
                },
                {
                    "index": 1,
                    "seed": 101,
                    "raw_text": (
                        "Following <CITE_1>, we analyze <MATH_1> at <NUM_1> and find "
                        "a finite bulk gap across the topological phase.\n<|end_paragraph|>"
                    ),
                },
            ],
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_sse_complete_body(space_payload),
        )

    cfg: AppConfig = load_config()
    serving = ServingConfig(base_url="https://lab-asr.hf.space", timeout_seconds=60.0)
    backend = HfSpaceBackend(serving, transport=httpx.MockTransport(handler))

    raw_skeleton = (
        "[ROLE] derivation\n"
        "[POINTS]\n"
        "- Consider effective model $H_{\\text{secret}} = -J \\sum_i \\sigma_i^z \\sigma_{i+1}^z$ "
        "at coupling 1.25 meV following \\cite{UnpublishedLab2026}.\n"
        "- The bulk gap remains finite throughout the topological phase."
    )

    resp = await draft_paragraph(
        raw_skeleton,
        "prb_prx",
        cfg,
        backend=backend,
        n=2,
        base_seed=100,
    )

    # Privacy guarantee: remote Space NEVER received raw equation, citation key, or number
    assert len(captured_prompts) == 1
    sent_prompt = captured_prompts[0]
    assert "H_{\\text{secret}}" not in sent_prompt
    assert "UnpublishedLab2026" not in sent_prompt
    assert "1.25" not in sent_prompt
    assert "<MATH_1>" in sent_prompt
    assert "<CITE_1>" in sent_prompt
    assert "<NUM_1>" in sent_prompt

    # Local lossless unmasking restored exact LaTeX
    assert resp.passed_count == 2
    assert "$H_{\\text{secret}} = -J \\sum_i \\sigma_i^z \\sigma_{i+1}^z$" in resp.candidates[0].unmasked_text
    assert "\\cite{UnpublishedLab2026}" in resp.candidates[0].unmasked_text
    assert "1.25 meV" in resp.candidates[0].unmasked_text


async def test_hf_space_bearer_auth_from_env_and_explicit_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth_headers.append(request.headers.get("authorization"))
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "evt-auth"})
        return httpx.Response(
            200,
            text=_sse_complete_body(
                {
                    "style": "prl",
                    "model": "google/gemma-4-12B",
                    "candidates": [{"index": 0, "seed": 7, "raw_text": "Clean prose."}],
                }
            ),
        )

    serving = ServingConfig(base_url="https://priv-asr.hf.space")
    style = _make_style(n=1)

    # 1. Pick up HF_TOKEN from environment automatically
    monkeypatch.setenv("HF_TOKEN", "hf_env_secret_token")
    backend_env = HfSpaceBackend(serving, transport=httpx.MockTransport(handler))
    res_env = await backend_env.generate_candidates("prompt", style, n=1, base_seed=7)
    assert len(res_env) == 1
    assert auth_headers == ["Bearer hf_env_secret_token", "Bearer hf_env_secret_token"]

    # 2. Explicit api_key overrides HF_TOKEN
    auth_headers.clear()
    backend_explicit = HfSpaceBackend(
        serving,
        api_key="hf_explicit_override",
        transport=httpx.MockTransport(handler),
    )
    await backend_explicit.generate_candidates("prompt", style, n=1, base_seed=7)
    assert auth_headers == ["Bearer hf_explicit_override", "Bearer hf_explicit_override"]


@pytest.mark.parametrize(
    ("sse_data", "expected_substrings"),
    [
        (
            '"You have exceeded your GPU quota (60s requested vs. 12s left). Sign up for PRO."',
            ["ZeroGPU quota exceeded", "HF_TOKEN"],
        ),
        (
            '{"message": "CUDA out of memory while loading batch"}',
            ["generation failed", "CUDA out of memory"],
        ),
        (
            "null",
            ["generation failed", "unknown Space error"],
        ),
    ],
)
async def test_hf_space_sse_error_raises_clear_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    sse_data: str,
    expected_substrings: list[str],
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "evt-err"})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"event: error\ndata: {sse_data}\n\n",
        )

    backend = HfSpaceBackend(
        ServingConfig(base_url="https://user-asr.hf.space"),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError) as exc_info:
        await backend.generate_candidates("prompt", _make_style(n=2), n=2)

    msg = str(exc_info.value)
    for sub in expected_substrings:
        assert sub in msg


@pytest.mark.parametrize(
    ("status_code", "body", "expected_substrings"),
    [
        (401, "Unauthorized", ["HTTP 401", "HF_TOKEN"]),
        (403, "Forbidden", ["HTTP 403", "HF_TOKEN"]),
        (404, "Not Found", ["HTTP 404", "generate_candidates"]),
        (429, "Too Many Requests", ["HTTP 429", "ZeroGPU quota"]),
        (503, "Space is sleeping", ["HTTP 503", "sleeping"]),
    ],
)
async def test_hf_space_http_errors_raise_actionable_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    body: str,
    expected_substrings: list[str],
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=body)

    backend = HfSpaceBackend(
        ServingConfig(base_url="https://user-asr.hf.space"),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError) as exc_info:
        await backend.generate_candidates("prompt", _make_style(n=1), n=1)

    msg = str(exc_info.value)
    for sub in expected_substrings:
        assert sub in msg


async def test_hf_space_connect_error_timeout_and_incomplete_stream() -> None:
    def connect_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("DNS lookup failed", request=request)

    backend_conn = HfSpaceBackend(
        ServingConfig(base_url="https://nonexistent-asr.hf.space"),
        transport=httpx.MockTransport(connect_fail),
    )
    with pytest.raises(RuntimeError, match="Could not connect to Hugging Face Space"):
        await backend_conn.generate_candidates("prompt", _make_style(n=1), n=1)

    def timeout_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out waiting for ZeroGPU", request=request)

    backend_to = HfSpaceBackend(
        ServingConfig(base_url="https://slow-asr.hf.space", timeout_seconds=30.0),
        transport=httpx.MockTransport(timeout_fail),
    )
    with pytest.raises(RuntimeError, match="timed out after 30s"):
        await backend_to.generate_candidates("prompt", _make_style(n=1), n=1)

    def truncated_stream(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "evt-trunc"})
        return httpx.Response(200, text="event: heartbeat\ndata: null\n\n")

    backend_trunc = HfSpaceBackend(
        ServingConfig(base_url="https://trunc-asr.hf.space"),
        transport=httpx.MockTransport(truncated_stream),
    )
    with pytest.raises(RuntimeError, match="closed before emitting"):
        await backend_trunc.generate_candidates("prompt", _make_style(n=1), n=1)


async def test_hf_space_health_info_and_config_fallback() -> None:
    def info_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/gradio_api/info"
        assert request.headers.get("authorization") == "Bearer hf_tok"
        return httpx.Response(
            200,
            json={
                "named_endpoints": {
                    "/draft_skeleton": {"parameters": []},
                    "/generate_candidates": {"parameters": []},
                }
            },
        )

    backend = HfSpaceBackend(
        ServingConfig(base_url="https://user-asr.hf.space"),
        api_key="hf_tok",
        transport=httpx.MockTransport(info_handler),
    )
    status = await backend.health()
    assert status["status"] == "ok"
    assert status["backend"] == "hf_space"
    assert status["endpoint_available"] is True
    assert "/generate_candidates" in status["endpoints"]

    # Fallback to /config when /gradio_api/info returns 404
    def config_fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/gradio_api/info":
            return httpx.Response(404, text="not found")
        if request.url.path == "/config":
            return httpx.Response(200, json={"version": "5.29.1", "title": "ASR"})
        return httpx.Response(404)

    backend_fb = HfSpaceBackend(
        ServingConfig(base_url="https://user-asr.hf.space"),
        transport=httpx.MockTransport(config_fallback_handler),
    )
    fb_status = await backend_fb.health()
    assert fb_status["status"] == "ok"
    assert fb_status["gradio_version"] == "5.29.1"


def test_normalize_space_url_and_adapter_style_resolution() -> None:
    assert normalize_space_url("https://alice-asr.hf.space/") == "https://alice-asr.hf.space"
    assert (
        normalize_space_url("https://huggingface.co/spaces/Alice_Lab/ASR.Space")
        == "https://alice-lab-asr-space.hf.space"
    )
    assert (
        normalize_space_url("https://alice-asr.hf.space/gradio_api/call/generate_candidates")
        == "https://alice-asr.hf.space"
    )
    with pytest.raises(ValueError, match="empty"):
        normalize_space_url("   ")

    # Style resolution precedence
    assert resolve_adapter_style(_make_style(lora_id=0, lora_path="models/loras/asr-prl.gguf")) == "prl"
    assert (
        resolve_adapter_style(_make_style(lora_id=1, lora_path="models/loras/asr-prb_prx.gguf"))
        == "prb_prx"
    )
    assert (
        resolve_adapter_style(
            _make_style(lora_id=0, lora_path="models/loras/asr-prl.gguf", model_name="custom_nature")
        )
        == "custom_nature"
    )
    assert resolve_adapter_style(_make_style(lora_id=1, lora_path="models/loras/other.gguf")) == "prb_prx"
    assert (
        resolve_adapter_style(
            _make_style(lora_id=2, lora_path="models/loras/other.gguf"),
            prompt="<|style:nature_phys|>\n### SKELETON\n- test\n### PARAGRAPH\n",
        )
        == "nature_phys"
    )

    # Pure SSE parser test
    parsed = parse_sse_lines(
        [
            ": comment",
            "",
            "event: heartbeat",
            "data: null",
            "",
            "event: complete",
            'data: ["line1"]',
            "",
        ]
    )
    assert parsed == [("heartbeat", "null"), ("complete", '["line1"]')]


def test_deploy_app_imports_cleanly_without_torch_or_spaces_and_matches_prompting() -> None:
    """Import `deploy/hf_space/app.py` cleanly without torch/spaces/gradio and verify helpers."""
    app_mod = _load_deploy_app_module()

    # Exact parity with asr.prompting and canonical Skeleton IR tags
    assert app_mod.END_MARKER == END_MARKER
    assert app_mod.STOP_SEQUENCES == STOP_SEQUENCES
    assert "[ROLE]" in app_mod.SAMPLE_MASKED_SKELETON
    assert "[POINTS]" in app_mod.SAMPLE_MASKED_SKELETON
    assert "[CLAIMS]" not in app_mod.SAMPLE_MASKED_SKELETON

    sample_skel = "- Show <MATH_1> vanishes in the thermodynamic limit <CITE_1>."
    assert app_mod.format_completion_prompt("prl", sample_skel) == format_completion_prompt(
        "prl", sample_skel
    )
    raw_out = "We show <MATH_1> vanishes <CITE_1>.\n<|end_paragraph|>\n### SKELETON"
    assert app_mod.strip_completion_markers(raw_out) == strip_completion_markers(raw_out)

    # Safe fallback `@spaces.GPU` decorator acts as no-op locally
    @app_mod.spaces.GPU(duration=60)
    def _dummy_fn(x: int) -> int:
        return x + 1

    assert _dummy_fn(41) == 42
    assert callable(app_mod.generate_candidates_endpoint)

    # Prompt formatting & stop truncation helpers
    assert app_mod.ensure_formatted_prompt(sample_skel, "prb_prx").startswith("<|style:prb_prx|>\n")
    already_fmt = format_completion_prompt("prl", sample_skel)
    assert app_mod.ensure_formatted_prompt(already_fmt, "prl") == already_fmt
    assert (
        app_mod.truncate_at_stop_sequences("Prose.<|end_paragraph|>extra junk", keep_end_marker=True)
        == "Prose.<|end_paragraph|>"
    )
    assert (
        app_mod.truncate_at_stop_sequences("Prose.\n### SKELETON\nmore", keep_end_marker=True)
        == "Prose."
    )

    # Adapter spec & runtime env config parsing
    assert app_mod.parse_adapter_spec("alice/asr-loras::prl") == ("alice/asr-loras", "prl")
    assert app_mod.parse_adapter_spec("alice/asr-prl") == ("alice/asr-prl", None)
    assert app_mod.parse_adapter_spec("alice/asr-loras", "prb_prx") == ("alice/asr-loras", "prb_prx")

    cfg = app_mod.get_runtime_config(
        {
            "ASR_BASE_MODEL": "google/gemma-4-12B",
            "ASR_PRL_LORA": "alice/v36-loras::prl",
            "ASR_PRB_LORA": "alice/v36-loras::prb_prx",
            "ASR_LOAD_IN_4BIT": "1",
            "ASR_GPU_DURATION": "90",
        }
    )
    assert cfg["base_model"] == "google/gemma-4-12B"
    assert cfg["adapters"] == {
        "prl": ("alice/v36-loras", "prl"),
        "prb_prx": ("alice/v36-loras", "prb_prx"),
    }
    assert cfg["load_in_4bit"] is True
    assert cfg["gpu_duration"] == 90

    # Style validation & parameter clamping
    assert app_mod.resolve_requested_style("prb", ["prl", "prb_prx"]) == "prb_prx"
    with pytest.raises(ValueError, match="not loaded"):
        app_mod.resolve_requested_style("nature", ["prl", "prb_prx"])

    clamped = app_mod.clamp_generation_params(n=99, base_seed=42, temperature=5.0, top_p=0.0, max_tokens=9999)
    assert clamped == {
        "n": app_mod.MAX_CANDIDATES,
        "base_seed": 42,
        "temperature": 2.0,
        "top_p": 0.05,
        "max_tokens": app_mod.MAX_NEW_TOKENS_CAP,
    }

    # Payload builder & UI markdown renderer
    payload_str = app_mod.build_response_payload(
        "prl",
        "google/gemma-4-12B",
        [{"index": 0, "seed": 42, "raw_text": "Clean <MATH_1> prose.<|end_paragraph|>"}],
        adapter="prl",
    )
    parsed = json.loads(payload_str)
    assert parsed["style"] == "prl"
    assert parsed["model"] == "google/gemma-4-12B"
    assert parsed["candidates"][0]["seed"] == 42
    md = app_mod.format_candidates_markdown(payload_str)
    assert "Candidate 1 (`seed=42`)" in md
    assert "Clean <MATH_1> prose." in md
    assert "<|end_paragraph|>" not in md


def test_deploy_hf_space_readme_frontmatter_and_requirements() -> None:
    readme_text = (DEPLOY_DIR / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---\n")
    parts = readme_text.split("---\n", 2)
    assert len(parts) == 3, "README.md must start with a valid YAML frontmatter block"
    meta = yaml.safe_load(parts[1])
    assert isinstance(meta, dict)
    assert meta["title"]
    assert meta["sdk"] == "gradio"
    assert str(meta["sdk_version"]).startswith("5.")
    assert meta["app_file"] == "app.py"
    assert meta["suggested_hardware"] == "zero-a10g"
    assert str(meta["python_version"]) == "3.11"

    # Verify required deployment instructions are documented
    body = parts[2]
    assert "adapter_prl_dpo_v3_7" in body
    assert "adapter_prb_prx_dpo_v3_6_2x" in body
    assert "ASR_PRL_LORA" in body
    assert "ASR_PRB_LORA" in body
    assert "--backend hf_space" in body
    assert "dedicated CUDA Spaces" in body

    req_lines = [
        line.strip().lower()
        for line in (DEPLOY_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    req_names = {
        line.split(">=")[0].split("==")[0].split("<")[0].strip()
        for line in req_lines
    }
    for pkg in (
        "gradio",
        "spaces",
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "safetensors",
        "huggingface_hub",
        "sentencepiece",
        "protobuf",
    ):
        assert pkg in req_names, f"Missing required dependency '{pkg}' in deploy/hf_space/requirements.txt"

    # google/gemma-4-12B (Gemma4UnifiedForConditionalGeneration) requires transformers>=5.5.0
    tf_lines = [line for line in req_lines if line.startswith("transformers")]
    assert len(tf_lines) == 1
    assert ">=" in tf_lines[0]
    min_ver = tuple(int(part) for part in tf_lines[0].split(">=", 1)[1].split(",")[0].split(".")[:3])
    assert min_ver >= (5, 5, 0), f"Gemma 4 requires transformers>=5.5.0, got {tf_lines[0]}"


def test_deploy_app_zerogpu_load_base_model_skips_main_process_cuda_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_load_base_model` never calls `torch.cuda.is_bf16_supported()` under ZeroGPU."""
    import sys
    import types

    app_mod = _load_deploy_app_module()
    monkeypatch.setattr(app_mod, "HAS_SPACES", True)

    def _forbidden_cuda_probe() -> bool:
        raise AssertionError("CUDA must not be initialized in the main process on ZeroGPU")

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=_forbidden_cuda_probe,
        is_bf16_supported=_forbidden_cuda_probe,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    captured_calls: list[tuple[str, str, dict]] = []

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(model_id: str, token=None):
            return types.SimpleNamespace(
                architectures=["Gemma4UnifiedForConditionalGeneration"],
                model_type="gemma4",
            )

    class _FakeMultimodalLoader:
        @staticmethod
        def from_pretrained(model_id: str, *, dtype=None, **kwargs):
            captured_calls.append(("AutoModelForMultimodalLM", model_id, {"dtype": dtype, **kwargs}))
            return "fake-gemma4-model"

    class _FakeCausalLoader:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs):
            raise AssertionError("Should select AutoModelForMultimodalLM for Gemma 4")

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = _FakeAutoConfig  # type: ignore[attr-defined]
    fake_transformers.AutoModelForCausalLM = _FakeCausalLoader  # type: ignore[attr-defined]
    fake_transformers.AutoModelForMultimodalLM = _FakeMultimodalLoader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    model = app_mod._load_base_model("google/gemma-4-12B", load_in_4bit=False, hf_token=None)
    assert model == "fake-gemma4-model"
    assert len(captured_calls) == 1
    loader_name, loaded_id, call_kwargs = captured_calls[0]
    assert loader_name == "AutoModelForMultimodalLM"
    assert loaded_id == "google/gemma-4-12B"
    assert call_kwargs["dtype"] == "bf16"
    assert call_kwargs["device_map"] == {"": "cuda"}



async def test_hf_space_step2_http_error_missing_event_id_and_dict_payload() -> None:
    # Step 2 (GET SSE stream) returning HTTP 503 after Step 1 POST succeeds
    def step2_503_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "evt-503"})
        return httpx.Response(503, text="Space restarting")

    backend_503 = HfSpaceBackend(
        ServingConfig(base_url="https://user-asr.hf.space"),
        transport=httpx.MockTransport(step2_503_handler),
    )
    with pytest.raises(RuntimeError, match="HTTP 503"):
        await backend_503.generate_candidates("prompt", _make_style(n=1), n=1)

    # Step 1 POST returning JSON without event_id
    def missing_id_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "queued"})

    backend_noid = HfSpaceBackend(
        ServingConfig(base_url="https://user-asr.hf.space"),
        transport=httpx.MockTransport(missing_id_handler),
    )
    with pytest.raises(RuntimeError, match="event_id"):
        await backend_noid.generate_candidates("prompt", _make_style(n=1), n=1)

    # SSE returning dict-in-list directly (Gradio gr.JSON compatibility)
    def dict_payload_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "evt-dict"})
        payload_list = json.dumps(
            [
                {
                    "style": "prl",
                    "model": "google/gemma-4-12B",
                    "candidates": [{"index": 0, "seed": 9, "raw_text": "Direct dict.<|end_paragraph|>"}],
                }
            ]
        )
        return httpx.Response(200, text=f"event: complete\ndata: {payload_list}\n\n")

    backend_dict = HfSpaceBackend(
        ServingConfig(base_url="https://user-asr.hf.space"),
        transport=httpx.MockTransport(dict_payload_handler),
    )
    res = await backend_dict.generate_candidates("prompt", _make_style(n=1), n=1, base_seed=9)
    assert len(res) == 1
    assert res[0].cleaned_text == "Direct dict."


def test_deploy_app_generate_candidates_endpoint_adapter_switch_and_seeding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise `generate_candidates_endpoint` with lightweight fake torch/model/tokenizer."""
    import contextlib
    import sys
    import types

    app_mod = _load_deploy_app_module()

    recorded_seeds: list[int] = []
    recorded_adapters: list[str] = []
    recorded_gen_kwargs: list[dict] = []

    fake_torch = types.ModuleType("torch")
    fake_torch.manual_seed = lambda s: recorded_seeds.append(int(s))  # type: ignore[attr-defined]
    fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        manual_seed_all=lambda _s: None,
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.device = lambda d: d  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeTensor:
        def __init__(self, rows: list[list[int]]):
            self._rows = rows
            self.shape = (len(rows), len(rows[0]) if rows else 0)

        def __getitem__(self, idx):
            return self._rows[idx]

    class _FakeEncoding(dict):
        def to(self, _device):
            return self

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, prompt: str, return_tensors: str = "pt"):
            return _FakeEncoding(input_ids=_FakeTensor([[10, 11, 12]]))

        def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
            return f"Draft candidate {token_ids[0]} with <MATH_1>.\n<|end_paragraph|>\n### EXTRA"

    class _FakeModel:
        device = "cpu"

        def set_adapter(self, name: str) -> None:
            recorded_adapters.append(name)

        def generate(self, **kwargs):
            recorded_gen_kwargs.append(kwargs)
            n_ret = int(kwargs.get("num_return_sequences", 1))
            return [[10, 11, 12, 100 + i] for i in range(n_ret)]

    fake_cfg = {
        "base_model": "google/gemma-4-12B",
        "adapters": {"prl": ("u/r", "prl"), "prb_prx": ("u/r", "prb_prx")},
        "load_in_4bit": False,
        "sequential_seed": False,
        "gpu_duration": 60,
        "hf_token": None,
    }
    monkeypatch.setattr(
        app_mod,
        "ensure_model_loaded",
        lambda: (_FakeModel(), _FakeTokenizer(), ["prl", "prb_prx"], fake_cfg),
    )

    # 1. Batched Best-of-3 with prb_prx adapter
    out_json = app_mod.generate_candidates_endpoint(
        prompt="<|style:prb_prx|>\n### SKELETON\n- test <MATH_1>\n### PARAGRAPH\n",
        style="prb_prx",
        n=3,
        base_seed=50,
        temperature=0.45,
        top_p=0.88,
        max_tokens=256,
    )
    data = json.loads(out_json)
    assert data["style"] == "prb_prx"
    assert data["adapter"] == "prb_prx"
    assert data["model"] == "google/gemma-4-12B"
    assert len(data["candidates"]) == 3
    assert [c["seed"] for c in data["candidates"]] == [50, 51, 52]
    assert data["candidates"][0]["raw_text"] == "Draft candidate 100 with <MATH_1>.\n<|end_paragraph|>"
    assert recorded_adapters == ["prb_prx"]
    assert recorded_seeds == [50]
    assert recorded_gen_kwargs[-1]["num_return_sequences"] == 3

    # 2. Sequential per-candidate seeding with prl adapter
    fake_cfg["sequential_seed"] = True
    recorded_seeds.clear()
    recorded_adapters.clear()
    out_seq = json.loads(
        app_mod.generate_candidates_endpoint(
            prompt="<|style:prl|>\n### SKELETON\n- test\n### PARAGRAPH\n",
            style="prl",
            n=2,
            base_seed=10,
            temperature=0.45,
            top_p=0.88,
            max_tokens=128,
        )
    )
    assert [c["seed"] for c in out_seq["candidates"]] == [10, 11]
    assert recorded_seeds == [10, 11]
    assert recorded_adapters == ["prl"]

    # 3. Greedy decoding (temperature=0.0)
    recorded_gen_kwargs.clear()
    out_greedy = json.loads(
        app_mod.generate_candidates_endpoint(
            prompt="<|style:prl|>\n### SKELETON\n- test\n### PARAGRAPH\n",
            style="prl",
            n=2,
            base_seed=7,
            temperature=0.0,
            top_p=0.88,
            max_tokens=128,
        )
    )
    assert len(out_greedy["candidates"]) == 2
    assert recorded_gen_kwargs[-1]["do_sample"] is False

    # 4. Empty prompt rejected cleanly
    with pytest.raises(ValueError, match="must not be empty"):
        app_mod.generate_candidates_endpoint(prompt="   ", style="prl")

