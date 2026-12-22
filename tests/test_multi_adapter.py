"""Unit tests for zero-retraining multi-adapter serving (additive multi-LoRA & Mixed-Adapter Best-of-N)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from asr.backend import (
    LlamaServerBackend,
    MockBackend,
    RawCandidate,
    build_llama_server_command,
    generate_mixed_candidates,
    parse_mix_spec,
)
from asr.config import (
    AppConfig,
    LoraAdapterWeight,
    SamplingConfig,
    ServingConfig,
    StyleProfile,
    load_config,
)
from asr.prompting import format_completion_prompt


def _make_config_with_blend() -> AppConfig:
    return AppConfig(
        serving=ServingConfig(
            backend="llama_server",
            base_url="http://127.0.0.1:8080",
            base_model_gguf="models/base.gguf",
            parallel_slots=4,
            ctx_size=4096,
        ),
        styles={
            "prl": StyleProfile(
                display_name="PRL Short Letter",
                description="Crisp PRL prose",
                lora_id=0,
                lora_path="models/loras/asr-prl.gguf",
                lora_scale=1.0,
                sampling=SamplingConfig(n=4, temperature=0.45, top_p=0.88, max_tokens=640),
            ),
            "prb_prx": StyleProfile(
                display_name="PRB / PRX Long Paper",
                description="Rigorous PRB/PRX prose",
                lora_id=1,
                lora_path="models/loras/asr-prb_prx.gguf",
                lora_scale=0.95,
                sampling=SamplingConfig(n=4, temperature=0.45, top_p=0.88, max_tokens=768),
            ),
            "prb_blend": StyleProfile(
                display_name="PRB Additive Blend",
                description="Zero-cross-term additive blend of PRB/PRX and PRL",
                lora_adapters=[
                    LoraAdapterWeight(id=1, scale=0.65),
                    LoraAdapterWeight(id=0, scale=0.35),
                ],
                mix_styles={"prb_prx": 2, "prl": 2},
                sampling=SamplingConfig(n=4, temperature=0.45, top_p=0.88, max_tokens=768),
            ),
        },
    )


def test_lora_adapter_weight_and_style_profile_resolved_payload(tmp_path: Path) -> None:
    default_weight = LoraAdapterWeight()
    assert default_weight.id == 0
    assert default_weight.scale == 1.0

    custom_weight = LoraAdapterWeight(id=2, scale=0.35)
    assert custom_weight.id == 2
    assert custom_weight.scale == 0.35

    # Zero or negative scale (e.g., disabled or subtractive LoRA) is allowed; negative id is not
    assert LoraAdapterWeight(id=0, scale=0.0).scale == 0.0
    assert LoraAdapterWeight(id=1, scale=-0.2).scale == -0.2
    with pytest.raises(ValidationError):
        LoraAdapterWeight(id=-1, scale=1.0)

    # Backward compatibility: default configs/styles.yaml loads cleanly
    default_cfg = load_config()
    assert default_cfg.styles["prl"].lora_adapters == []
    assert default_cfg.styles["prl"].mix_styles == {}
    assert default_cfg.styles["prl"].resolved_lora_payload() == [{"id": 0, "scale": 1.0}]
    assert default_cfg.styles["prb_prx"].resolved_lora_payload() == [{"id": 1, "scale": 1.0}]

    # Multi-adapter blend overrides single (lora_id, lora_scale)
    blend_cfg = _make_config_with_blend()
    assert blend_cfg.styles["prb_prx"].resolved_lora_payload() == [{"id": 1, "scale": 0.95}]
    assert blend_cfg.styles["prb_blend"].resolved_lora_payload() == [
        {"id": 1, "scale": 0.65},
        {"id": 0, "scale": 0.35},
    ]
    assert blend_cfg.styles["prb_blend"].mix_styles == {"prb_prx": 2, "prl": 2}
    assert blend_cfg.styles["prb_blend"].lora_path == ""

    # YAML round-trip including virtual composite style without lora_path
    yaml_file = tmp_path / "styles_multi.yaml"
    yaml_file.write_text(
        """
serving:
  backend: llama_server
  base_url: "http://127.0.0.1:8080"
styles:
  prl:
    display_name: "PRL"
    description: "PRL style"
    lora_id: 0
    lora_path: "models/loras/asr-prl.gguf"
  prb_prx:
    display_name: "PRB"
    description: "PRB style"
    lora_id: 1
    lora_path: "models/loras/asr-prb_prx.gguf"
  prb_blend:
    display_name: "PRB Blend"
    description: "Additive multi-LoRA"
    lora_adapters:
      - id: 1
        scale: 0.65
      - id: 0
        scale: 0.35
    mix_styles:
      prb_prx: 2
      prl: 2
""",
        encoding="utf-8",
    )
    loaded = load_config(yaml_file)
    assert loaded.styles["prb_blend"].resolved_lora_payload() == [
        {"id": 1, "scale": 0.65},
        {"id": 0, "scale": 0.35},
    ]
    assert loaded.styles["prb_blend"].mix_styles == {"prb_prx": 2, "prl": 2}

    # Invalid mix_styles rejected on StyleProfile
    with pytest.raises(ValidationError):
        StyleProfile(display_name="Bad", description="Bad", mix_styles={"prl": 0})
    with pytest.raises(ValidationError):
        StyleProfile(display_name="Bad", description="Bad", mix_styles={"prl": -2})
    with pytest.raises(ValidationError):
        StyleProfile(display_name="Bad", description="Bad", mix_styles={"   ": 2})


def test_raw_candidate_adapter_label_backward_compatible() -> None:
    legacy_pos = RawCandidate(0, 42, "raw<|end_paragraph|>", "raw")
    legacy_kw = RawCandidate(index=1, seed=43, raw_text="raw", cleaned_text="raw")
    labeled = RawCandidate(
        index=2,
        seed=44,
        raw_text="raw",
        cleaned_text="raw",
        adapter_label="prb_prx",
    )
    assert legacy_pos.adapter_label == ""
    assert legacy_kw.adapter_label == ""
    assert labeled.adapter_label == "prb_prx"


async def test_llama_server_backend_sends_resolved_lora_payload_and_adapter_label() -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/completion"
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json={"content": f"Draft seed={body['seed']} lora={len(body['lora'])}.<|end_paragraph|>"},
        )

    cfg = _make_config_with_blend()
    backend = LlamaServerBackend(cfg.serving, transport=httpx.MockTransport(handler))

    # 1. Single-adapter profile -> 1-element lora payload & display_name adapter_label
    single_cands = await backend.generate_candidates(
        "prompt-prb",
        cfg.styles["prb_prx"],
        n=2,
        base_seed=10,
    )
    assert len(single_cands) == 2
    assert [c.index for c in single_cands] == [0, 1]
    assert [c.seed for c in single_cands] == [10, 11]
    assert [c.adapter_label for c in single_cands] == [
        "PRB / PRX Long Paper",
        "PRB / PRX Long Paper",
    ]
    assert single_cands[0].cleaned_text == "Draft seed=10 lora=1."
    assert captured_payloads[0]["lora"] == [{"id": 1, "scale": 0.95}]
    assert captured_payloads[1]["lora"] == [{"id": 1, "scale": 0.95}]

    # 2. Additive multi-LoRA profile -> multi-element lora payload (zero cross-terms)
    captured_payloads.clear()
    blend_cands = await backend.generate_candidates(
        "prompt-blend",
        cfg.styles["prb_blend"],
        n=2,
        base_seed=50,
    )
    assert len(blend_cands) == 2
    assert [c.seed for c in blend_cands] == [50, 51]
    assert [c.adapter_label for c in blend_cands] == ["PRB Additive Blend", "PRB Additive Blend"]
    assert blend_cands[0].cleaned_text == "Draft seed=50 lora=2."
    for body in captured_payloads:
        assert body["lora"] == [{"id": 1, "scale": 0.65}, {"id": 0, "scale": 0.35}]

    # 3. Direct _sample_one allows explicit adapter_label override
    async with backend._make_client(timeout=10.0) as client:
        custom_cand = await backend._sample_one(
            client,
            "prompt-custom",
            cfg.styles["prb_blend"],
            index=7,
            seed=99,
            adapter_label="prb_blend_custom",
        )
    assert custom_cand.index == 7
    assert custom_cand.seed == 99
    assert custom_cand.adapter_label == "prb_blend_custom"


@pytest.mark.parametrize(
    ("spec", "total_n", "expected"),
    [
        ("prb_prx:2,prl:2", 4, [("prb_prx", 2), ("prl", 2)]),
        ("prb_prx:3,prl:1", 4, [("prb_prx", 3), ("prl", 1)]),
        (" prb_prx : 2 , prl : 3 ", 4, [("prb_prx", 2), ("prl", 3)]),
        ("prl:4", 4, [("prl", 4)]),
        ("prb_prx,prl", 4, [("prb_prx", 2), ("prl", 2)]),
        ("prb_prx,prl", 5, [("prb_prx", 3), ("prl", 2)]),
        ("a,b,c", 5, [("a", 2), ("b", 2), ("c", 1)]),
        ("a,b,c", 3, [("a", 1), ("b", 1), ("c", 1)]),
        ("prb_prx", 4, [("prb_prx", 4)]),
        ("prb-v3.6:2,prb-v3.7:2", 4, [("prb-v3.6", 2), ("prb-v3.7", 2)]),
    ],
)
def test_parse_mix_spec_valid(spec: str, total_n: int, expected: list[tuple[str, int]]) -> None:
    assert parse_mix_spec(spec, total_n=total_n) == expected


@pytest.mark.parametrize(
    ("spec", "total_n"),
    [
        ("", 4),
        ("   ", 4),
        (",", 4),
        (",prl", 4),
        ("prl,", 4),
        ("prb_prx,,prl", 4),
        (":2", 4),
        (" :2,prl:2", 4),
        ("prb_prx:", 4),
        ("prb_prx: ,prl:2", 4),
        ("prb_prx:0,prl:2", 4),
        ("prb_prx:-1,prl:2", 4),
        ("prb_prx:two,prl:2", 4),
        ("prb_prx:1.5,prl:2", 4),
        ("prb_prx:2:3", 4),
        ("prb_prx:2,prl", 4),
        ("prb_prx,prl:2", 4),
        ("prb prx:2", 4),
        ("prb prx,prl", 4),
        ("a,b,c", 2),
        ("prb_prx,prl", 0),
        ("prb_prx,prl", -3),
        ("prb_prx,prl", False),
    ],
)
def test_parse_mix_spec_invalid_raises_value_error(spec: str, total_n: int) -> None:
    with pytest.raises(ValueError):
        parse_mix_spec(spec, total_n=total_n)


async def test_generate_mixed_candidates_concurrent_dict_and_str_prompts() -> None:
    cfg = _make_config_with_blend()

    class _ConcurrentRecordingBackend:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, int | None, int]] = []
            self.in_flight = 0
            self.max_in_flight = 0

        async def generate_candidates(
            self,
            prompt: str,
            style: StyleProfile,
            *,
            n: int | None = None,
            base_seed: int = 42,
        ) -> list[RawCandidate]:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.calls.append((prompt, style.display_name, n, base_seed))
            try:
                await asyncio.sleep(0.02)
                count = n if n is not None else style.sampling.n
                return [
                    RawCandidate(
                        index=idx,
                        seed=base_seed + idx,
                        raw_text=f"[{style.display_name}] seed={base_seed + idx} prompt={prompt}",
                        cleaned_text=f"[{style.display_name}] seed={base_seed + idx}",
                        adapter_label=style.display_name,
                    )
                    for idx in range(count)
                ]
            finally:
                self.in_flight -= 1

    # 1. Dict prompt_by_style: distinct prompts, distinct seeds, concurrent execution, sequential indices
    backend = _ConcurrentRecordingBackend()
    mix_plan = parse_mix_spec("prb_prx:2,prl:3")
    prompts = {
        "prb_prx": format_completion_prompt("prb_prx", "- Derive <MATH_1>."),
        "prl": format_completion_prompt("prl", "- Derive <MATH_1>."),
    }
    res = await generate_mixed_candidates(backend, prompts, cfg, mix_plan, base_seed=100)

    assert backend.max_in_flight == 2, "Expected concurrent generate_candidates execution"
    assert len(res) == 5
    assert [c.index for c in res] == [0, 1, 2, 3, 4]
    assert [c.seed for c in res] == [100, 101, 102, 103, 104]
    assert [c.adapter_label for c in res] == ["prb_prx", "prb_prx", "prl", "prl", "prl"]
    assert res[0].raw_text.endswith(prompts["prb_prx"])
    assert res[2].raw_text.endswith(prompts["prl"])

    # 2. Shared str prompt_by_style
    backend2 = _ConcurrentRecordingBackend()
    shared_prompt = "SHARED_SKELETON_PROMPT"
    res2 = await generate_mixed_candidates(
        backend2,
        shared_prompt,
        cfg,
        [("prl", 2), ("prb_blend", 2)],
        base_seed=7,
    )
    assert len(res2) == 4
    assert [c.index for c in res2] == [0, 1, 2, 3]
    assert [c.seed for c in res2] == [7, 8, 9, 10]
    assert [c.adapter_label for c in res2] == ["prl", "prl", "prb_blend", "prb_blend"]
    assert all(call_prompt == shared_prompt for call_prompt, *_ in backend2.calls)


async def test_generate_mixed_candidates_with_llama_server_and_mock_backend() -> None:
    cfg = _make_config_with_blend()
    seen_by_seed: dict[int, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_by_seed[body["seed"]] = body
        return httpx.Response(
            200,
            json={"content": f"Out seed={body['seed']}<|end_paragraph|>"},
        )

    llama_backend = LlamaServerBackend(cfg.serving, transport=httpx.MockTransport(handler))
    mix_plan = parse_mix_spec("prb_blend,prl", total_n=4)
    prompts = {"prb_blend": "PROMPT_BLEND", "prl": "PROMPT_PRL"}

    cands = await generate_mixed_candidates(llama_backend, prompts, cfg, mix_plan, base_seed=42)
    assert [(c.index, c.seed, c.adapter_label, c.cleaned_text) for c in cands] == [
        (0, 42, "prb_blend", "Out seed=42"),
        (1, 43, "prb_blend", "Out seed=43"),
        (2, 44, "prl", "Out seed=44"),
        (3, 45, "prl", "Out seed=45"),
    ]
    assert seen_by_seed[42]["lora"] == [{"id": 1, "scale": 0.65}, {"id": 0, "scale": 0.35}]
    assert seen_by_seed[42]["prompt"] == "PROMPT_BLEND"
    assert seen_by_seed[44]["lora"] == [{"id": 0, "scale": 1.0}]
    assert seen_by_seed[44]["prompt"] == "PROMPT_PRL"

    # MockBackend compatibility
    mock_backend = MockBackend(["Candidate A<|end_paragraph|>", "Candidate B<|end_paragraph|>"])
    mock_cands = await generate_mixed_candidates(
        mock_backend,
        "SHARED",
        cfg,
        [("prb_prx", 2), ("prl", 1)],
        base_seed=20,
    )
    assert [(c.index, c.seed, c.adapter_label, c.cleaned_text) for c in mock_cands] == [
        (0, 20, "prb_prx", "Candidate A"),
        (1, 21, "prb_prx", "Candidate B"),
        (2, 22, "prl", "Candidate A"),
    ]


async def test_generate_mixed_candidates_validation_errors_fail_fast() -> None:
    cfg = _make_config_with_blend()
    called = False

    class _NeverCalledBackend:
        async def generate_candidates(
            self,
            prompt: str,
            style: StyleProfile,
            *,
            n: int | None = None,
            base_seed: int = 42,
        ) -> list[RawCandidate]:
            nonlocal called
            called = True
            return []

    backend = _NeverCalledBackend()

    with pytest.raises(ValueError, match="mix_plan"):
        await generate_mixed_candidates(backend, "prompt", cfg, [])

    with pytest.raises(ValueError, match="positive integer"):
        await generate_mixed_candidates(backend, "prompt", cfg, [("prl", 0)])

    with pytest.raises(ValueError, match="positive integer"):
        await generate_mixed_candidates(backend, "prompt", cfg, [("prl", True)])

    with pytest.raises(KeyError, match="Unknown style"):
        await generate_mixed_candidates(backend, "prompt", cfg, [("prl", 2), ("nonexistent", 2)])

    with pytest.raises(KeyError, match="Missing prompt"):
        await generate_mixed_candidates(
            backend,
            {"prl": "only-prl"},
            cfg,
            [("prl", 2), ("prb_prx", 2)],
        )

    with pytest.raises(TypeError, match="prompt_by_style"):
        await generate_mixed_candidates(
            backend,
            123,  # type: ignore[arg-type]
            cfg,
            [("prl", 2)],
        )

    assert not called, "Validation errors should fail fast before invoking backend"


def test_build_llama_server_command_handles_lora_adapters_cleanly() -> None:
    # 1. Virtual blended profile with empty lora_path does not add empty entries
    cfg_virtual = _make_config_with_blend()
    cmd_virtual = build_llama_server_command(cfg_virtual)
    lora_idx = cmd_virtual.index("--lora")
    assert cmd_virtual[lora_idx + 1] == "models/loras/asr-prl.gguf,models/loras/asr-prb_prx.gguf"

    # 2. Virtual blended profile duplicating an existing lora_path (with default lora_id=0)
    #    must not duplicate the GGUF or shift adapter IDs
    cfg_dup = _make_config_with_blend()
    cfg_dup.styles["prb_blend"].lora_path = "models/loras/asr-prb_prx.gguf"
    cfg_dup.styles["prb_blend"].lora_id = 0
    cmd_dup = build_llama_server_command(cfg_dup)
    assert cmd_dup[cmd_dup.index("--lora") + 1] == (
        "models/loras/asr-prl.gguf,models/loras/asr-prb_prx.gguf"
    )

    # 3. Existing style that owns its own unique lora_path AND configures lora_adapters
    #    still keeps its GGUF loaded at its lora_id slot
    cfg_inline = load_config()
    cfg_inline.styles["prb_prx"].lora_adapters = [
        LoraAdapterWeight(id=1, scale=0.65),
        LoraAdapterWeight(id=0, scale=0.35),
    ]
    cmd_inline = build_llama_server_command(cfg_inline)
    assert cmd_inline[cmd_inline.index("--lora") + 1] == (
        "models/loras/comet-4.1-prelude-f16.gguf,models/loras/comet-4.1-fugue-f16.gguf"
    )

    # 4. Three physical adapters + a virtual blend -> ordered strictly by lora_id (0, 1, 2)
    cfg_three = _make_config_with_blend()
    cfg_three.styles["prb_v37"] = StyleProfile(
        display_name="PRB v3.7",
        description="Secondary PRB adapter",
        lora_id=2,
        lora_path="models/loras/asr-prb_prx-v3_7.gguf",
    )
    cfg_three.styles["prb_blend"].lora_adapters = [
        LoraAdapterWeight(id=1, scale=0.65),
        LoraAdapterWeight(id=2, scale=0.35),
    ]
    cmd_three = build_llama_server_command(cfg_three)
    assert cmd_three[cmd_three.index("--lora") + 1] == (
        "models/loras/asr-prl.gguf,"
        "models/loras/asr-prb_prx.gguf,"
        "models/loras/asr-prb_prx-v3_7.gguf"
    )


def test_compute_dynamic_max_tokens_scales_safely_with_skeleton_length() -> None:
    from asr.backend import compute_dynamic_max_tokens

    short_skel = "[ROLE] setup\n[POINTS]\n- Define <MATH_1> on chain <MATH_2>."
    short_budget = compute_dynamic_max_tokens(short_skel, 768)
    assert short_budget == 192

    med_skel = (
        "[ROLE] derivation\n[POINTS]\n"
        + "- "
        + " ".join(["excitation"] * 75)
        + " <MATH_1> <MATH_2> <MATH_3> <MATH_4> <CITE_1> <REF_1>.\n"
    )
    med_budget = compute_dynamic_max_tokens(med_skel, 768)
    assert 250 < med_budget < 500

    long_skel = (
        "[ROLE] result\n[POINTS]\n"
        + "- "
        + " ".join(["symmetry"] * 220)
        + " "
        + " ".join(f"<MATH_{i}>" for i in range(1, 21))
    )
    assert compute_dynamic_max_tokens(long_skel, 640) == 640
    assert compute_dynamic_max_tokens(long_skel, 768) == 768
    # Respects small style cap below floor
    assert compute_dynamic_max_tokens(short_skel, 128) == 128


async def test_max_tokens_override_across_backends_and_legacy_signature_safety() -> None:
    from asr.backend import OpenAICompatBackend, call_generate_candidates

    cfg = _make_config_with_blend()

    # 1. LlamaServerBackend sends overridden n_predict
    llama_payloads: list[dict] = []

    def llama_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        llama_payloads.append(body)
        return httpx.Response(200, json={"content": "Ok.<|end_paragraph|>"})

    llama_backend = LlamaServerBackend(cfg.serving, transport=httpx.MockTransport(llama_handler))
    await llama_backend.generate_candidates(
        "p", cfg.styles["prb_prx"], n=2, base_seed=1, max_tokens_override=256
    )
    assert [p["n_predict"] for p in llama_payloads] == [256, 256]

    # Mixed candidates also forward max_tokens_override
    llama_payloads.clear()
    await generate_mixed_candidates(
        llama_backend,
        "shared",
        cfg,
        [("prl", 1), ("prb_prx", 1)],
        base_seed=10,
        max_tokens_override=224,
    )
    assert [p["n_predict"] for p in llama_payloads] == [224, 224]

    # 2. OpenAICompatBackend sends overridden max_tokens
    oai_payloads: list[dict] = []

    def oai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        oai_payloads.append(body)
        return httpx.Response(200, json={"choices": [{"text": "Ok.<|end_paragraph|>"}]})

    oai_backend = OpenAICompatBackend(cfg.serving, transport=httpx.MockTransport(oai_handler))
    await oai_backend.generate_candidates(
        "p", cfg.styles["prl"], n=2, base_seed=5, max_tokens_override=300
    )
    assert [p["max_tokens"] for p in oai_payloads] == [300, 300]

    # 3. MockBackend records max_tokens_override
    mock_b = MockBackend(["Draft."])
    await mock_b.generate_candidates("p", cfg.styles["prl"], n=1, max_tokens_override=240)
    assert mock_b.last_max_tokens_override == 240

    # 4. Legacy backend (without max_tokens_override param, e.g. HfSpaceBackend) never breaks
    called_legacy: list[tuple[int | None, int]] = []

    class _LegacyBackend:
        async def generate_candidates(
            self,
            prompt: str,
            style: StyleProfile,
            *,
            n: int | None = None,
            base_seed: int = 42,
        ) -> list[RawCandidate]:
            called_legacy.append((n, base_seed))
            return [RawCandidate(0, base_seed, "Legacy.", "Legacy.")]

    legacy_b = _LegacyBackend()
    out = await call_generate_candidates(
        legacy_b, "p", cfg.styles["prl"], n=1, base_seed=9, max_tokens_override=256
    )
    assert len(out) == 1 and out[0].cleaned_text == "Legacy."
    assert called_legacy == [(1, 9)]

    mixed_legacy = await generate_mixed_candidates(
        legacy_b,
        "p",
        cfg,
        [("prl", 1)],
        base_seed=11,
        max_tokens_override=256,
    )
    assert len(mixed_legacy) == 1
    assert called_legacy[-1] == (1, 11)

