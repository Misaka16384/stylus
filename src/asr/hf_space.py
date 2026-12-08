"""Hugging Face Spaces (ZeroGPU / Gradio 5+) remote inference backend.

Privacy-first remote architecture:
- When invoked via `asr draft --backend hf_space` (or `asr.pipeline.draft_paragraph`),
  local `asr` ALWAYS runs deterministic LaTeX masking (`asr.masker.mask_text`) BEFORE
  calling this backend.
- Consequently, the remote Hugging Face Space only receives placeholder-masked
  skeletons (`<MATH_1>`, `<DMATH_1>`, `<CITE_1>`, `<NUM_1>`, ...) — never raw
  unpublished equations, numbers, or BibTeX keys.
- Uses ONLY `httpx` (already a core dependency — zero `gradio_client` bloat) against
  Gradio 5's standard 2-step HTTP + SSE API:
    1. `POST {base_url}/gradio_api/call/generate_candidates` -> `{"event_id": "..."}`
    2. `GET  {base_url}/gradio_api/call/generate_candidates/{event_id}` (SSE stream)
- Callers can pass an explicit `api_key` or set `HF_TOKEN` (for private Spaces or
  Hugging Face PRO 8x daily ZeroGPU quota).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import httpx

from asr.config import ServingConfig, StyleProfile
from asr.prompting import strip_completion_markers

if TYPE_CHECKING:
    from asr.backend import RawCandidate

DEFAULT_API_NAME = "generate_candidates"

_HF_SPACE_HUB_URL_RE = re.compile(
    r"^https?://(?:www\.)?huggingface\.co/spaces/([^/]+)/([^/?#]+)",
    re.IGNORECASE,
)
_PROMPT_STYLE_TAG_RE = re.compile(r"^\s*<\|style:([^|>]+)\|>")


def normalize_space_url(base_url: str) -> str:
    """Normalize a Hugging Face Space URL to its direct `https://<owner>-<space>.hf.space` origin."""
    raw = (base_url or "").strip()
    if not raw:
        raise ValueError(
            "Hugging Face Space base_url is empty. Pass `--base-url https://<user>-<space>.hf.space`."
        )

    hub_match = _HF_SPACE_HUB_URL_RE.match(raw)
    if hub_match:
        owner = re.sub(r"[_.]+", "-", hub_match.group(1).strip().lower()).strip("-")
        space = re.sub(r"[_.]+", "-", hub_match.group(2).strip().lower()).strip("-")
        return f"https://{owner}-{space}.hf.space"

    # Strip accidental /gradio_api/... suffix if a user copied the full endpoint path
    gradio_idx = raw.find("/gradio_api")
    if gradio_idx != -1:
        raw = raw[:gradio_idx]

    return raw.rstrip("/")


def resolve_adapter_style(
    style: StyleProfile,
    *,
    prompt: str = "",
    style_name: str | None = None,
) -> str:
    """Resolve the remote Space LoRA adapter key (`prl`, `prb_prx`, or custom `style.model_name`)."""
    if style_name and style_name.strip():
        return style_name.strip()

    if style.model_name and style.model_name.strip():
        return style.model_name.strip()

    lora_path_low = (style.lora_path or "").lower()
    if "prb" in lora_path_low or "prx" in lora_path_low:
        return "prb_prx"
    if "prl" in lora_path_low:
        return "prl"

    if style.lora_id == 1:
        return "prb_prx"
    if style.lora_id == 0:
        return "prl"

    tag_match = _PROMPT_STYLE_TAG_RE.match(prompt or "")
    if tag_match:
        return tag_match.group(1).strip()

    display_low = (style.display_name or "").lower()
    if "prb" in display_low or "prx" in display_low:
        return "prb_prx"

    return "prl"


def parse_sse_lines(lines: Iterable[str]) -> list[tuple[str, str]]:
    """Parse Server-Sent Events (SSE) lines into a list of `(event_name, data_str)` tuples."""
    events: list[tuple[str, str]] = []
    current_event = "message"
    data_chunks: list[str] = []

    def _flush() -> None:
        nonlocal current_event, data_chunks
        if data_chunks or current_event != "message":
            events.append((current_event, "\n".join(data_chunks)))
        current_event = "message"
        data_chunks = []

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            _flush()
            continue
        if line.startswith(":"):
            # SSE comment / keepalive
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""

        if field == "event":
            current_event = value.strip() or "message"
        elif field == "data":
            data_chunks.append(value)

    _flush()
    return events


def _truncate_detail(text: str, limit: int = 240) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) > limit:
        return cleaned[:limit] + "..."
    return cleaned


def _format_http_error(
    status_code: int,
    detail: str,
    base_url: str,
    *,
    has_token: bool,
) -> RuntimeError:
    snippet = _truncate_detail(detail)
    suffix = f" Details: {snippet}" if snippet else ""

    if status_code in (401, 403):
        if has_token:
            return RuntimeError(
                f"Hugging Face Space at {base_url} rejected authentication (HTTP {status_code}). "
                f"Verify your HF_TOKEN / api_key is valid and has access to this Space.{suffix}"
            )
        return RuntimeError(
            f"Hugging Face Space at {base_url} requires authentication (HTTP {status_code}). "
            f"Set `HF_TOKEN` (e.g. `export HF_TOKEN=hf_...`) or pass `api_key` to access private "
            f"Spaces or use your Hugging Face PRO ZeroGPU quota.{suffix}"
        )

    if status_code == 404:
        return RuntimeError(
            f"Hugging Face Space endpoint not found at {base_url} (HTTP 404). "
            f"Check `--base-url https://<user>-<space>.hf.space` and confirm the Space is "
            f"deployed from `deploy/hf_space/app.py` exposing `generate_candidates`.{suffix}"
        )

    if status_code == 429:
        token_tip = (
            "Wait for your ZeroGPU quota to reset or reduce `--n` (e.g. `--n 2`)."
            if has_token
            else "Set `HF_TOKEN` with a Hugging Face PRO account (8x ZeroGPU quota), reduce `--n`, or retry later."
        )
        return RuntimeError(
            f"Hugging Face Space at {base_url} rate-limited or exceeded ZeroGPU quota "
            f"(HTTP 429). {token_tip}{suffix}"
        )

    if status_code in (502, 503, 504):
        return RuntimeError(
            f"Hugging Face Space at {base_url} is sleeping, building, or temporarily unavailable "
            f"(HTTP {status_code}). Open {base_url} in a browser to wake the Space or retry in ~30-60s.{suffix}"
        )

    return RuntimeError(
        f"Hugging Face Space at {base_url} returned HTTP {status_code}.{suffix}"
    )


def _format_sse_error(raw_data: str, base_url: str, *, has_token: bool) -> RuntimeError:
    msg = ""
    stripped = (raw_data or "").strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, str):
                msg = parsed
            elif isinstance(parsed, dict):
                msg = str(
                    parsed.get("message")
                    or parsed.get("error")
                    or parsed.get("detail")
                    or json.dumps(parsed)
                )
            elif isinstance(parsed, list) and parsed:
                msg = str(parsed[0])
            elif parsed is not None:
                msg = str(parsed)
        except json.JSONDecodeError:
            msg = stripped

    low = msg.lower()
    if (
        "quota" in low
        or "zerogpu" in low
        or ("gpu" in low and ("exceeded" in low or "limit" in low))
    ):
        token_tip = (
            "Wait for your ZeroGPU quota to reset or reduce `--n` (e.g. `--n 2`)."
            if has_token
            else "Set `HF_TOKEN` with a Hugging Face PRO account (8x daily ZeroGPU quota), reduce `--n`, or wait for quota reset."
        )
        return RuntimeError(
            f"Hugging Face ZeroGPU quota exceeded at {base_url}: {_truncate_detail(msg)}. {token_tip}"
        )

    return RuntimeError(
        f"Hugging Face Space generation failed at {base_url}: "
        f"{_truncate_detail(msg) or 'unknown Space error (check Space logs)'}"
    )


def _parse_complete_payload(
    raw_data: str,
    base_url: str,
    *,
    base_seed: int,
) -> list[RawCandidate]:
    # Lazy import avoids any circular import when `asr.backend` imports `HfSpaceBackend`.
    from asr.backend import RawCandidate

    try:
        outer = json.loads(raw_data)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Hugging Face Space at {base_url} emitted malformed SSE JSON payload: {exc}"
        ) from exc

    # Gradio 5 wraps endpoint outputs in a JSON list (1 element for single-output endpoints).
    if isinstance(outer, list):
        if not outer:
            raise RuntimeError(
                f"Hugging Face Space at {base_url} returned an empty Gradio output list."
            )
        inner = outer[0]
    else:
        inner = outer

    if isinstance(inner, str):
        try:
            payload = json.loads(inner)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Hugging Face Space at {base_url} returned non-JSON candidate payload: "
                f"{_truncate_detail(inner)}"
            ) from exc
    elif isinstance(inner, dict):
        payload = inner
    else:
        raise RuntimeError(
            f"Hugging Face Space at {base_url} returned unexpected payload type "
            f"({type(inner).__name__}); expected JSON string or object."
        )

    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Hugging Face Space at {base_url} returned unexpected JSON root "
            f"({type(payload).__name__}); expected object with 'candidates'."
        )

    if payload.get("error"):
        raise RuntimeError(
            f"Hugging Face Space at {base_url} returned error: {payload['error']}"
        )

    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise RuntimeError(
            f"Hugging Face Space at {base_url} response missing 'candidates' list."
        )

    candidates: list[RawCandidate] = []
    for pos, entry in enumerate(raw_candidates):
        if not isinstance(entry, dict):
            raise RuntimeError(
                f"Malformed candidate entry at position {pos} in response from {base_url}."
            )
        idx = int(entry.get("index", pos))
        seed = int(entry.get("seed", base_seed + idx))
        raw_text = str(entry.get("raw_text", ""))
        candidates.append(
            RawCandidate(
                index=idx,
                seed=seed,
                raw_text=raw_text,
                cleaned_text=strip_completion_markers(raw_text),
            )
        )

    return candidates


class HfSpaceBackend:
    """Gradio 5+ / Hugging Face Spaces ZeroGPU inference backend using pure `httpx`."""

    def __init__(
        self,
        serving: ServingConfig,
        *,
        api_key: str | None = None,
        api_name: str = DEFAULT_API_NAME,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.serving = serving
        self.base_url = normalize_space_url(serving.base_url)
        self.api_name = api_name.strip().lstrip("/") or DEFAULT_API_NAME
        self._transport = transport

        if api_key is None:
            env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            self.api_key: str | None = (
                env_token.strip() if env_token and env_token.strip() else None
            )
        else:
            self.api_key = api_key.strip() or None

    def _auth_headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def _make_client(self, *, timeout: float) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": True,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    async def _read_sse_result(
        self,
        response: httpx.Response,
    ) -> tuple[str, str]:
        """Incrementally read Gradio 5 SSE lines until `complete` or `error`."""
        current_event = "message"
        data_chunks: list[str] = []

        def _finalize_event() -> tuple[str, str] | None:
            nonlocal current_event, data_chunks
            if not data_chunks and current_event == "message":
                return None
            ev_name = current_event
            ev_data = "\n".join(data_chunks)
            current_event = "message"
            data_chunks = []
            if ev_name in ("complete", "error"):
                return (ev_name, ev_data)
            return None

        async for raw_line in response.aiter_lines():
            line = raw_line.rstrip("\r\n")
            if line == "":
                terminal = _finalize_event()
                if terminal is not None:
                    return terminal
                continue
            if line.startswith(":"):
                continue
            if ":" in line:
                field, value = line.split(":", 1)
                if value.startswith(" "):
                    value = value[1:]
            else:
                field, value = line, ""

            if field == "event":
                current_event = value.strip() or "message"
            elif field == "data":
                data_chunks.append(value)

        terminal = _finalize_event()
        if terminal is not None:
            return terminal

        raise RuntimeError(
            f"Hugging Face Space SSE stream at {self.base_url} closed before emitting "
            f"a 'complete' or 'error' event (Space may have timed out or restarted)."
        )

    async def generate_candidates(
        self,
        prompt: str,
        style: StyleProfile,
        *,
        n: int | None = None,
        base_seed: int = 42,
    ) -> list[RawCandidate]:
        """Call Gradio 5 `/gradio_api/call/generate_candidates` and return parsed `RawCandidate`s."""
        count = n if n is not None else style.sampling.n
        s = style.sampling
        style_name = resolve_adapter_style(style, prompt=prompt)

        call_url = f"{self.base_url}/gradio_api/call/{self.api_name}"
        payload = {
            "data": [
                prompt,
                style_name,
                int(count),
                int(base_seed),
                float(s.temperature),
                float(s.top_p),
                int(s.max_tokens),
            ]
        }
        has_token = bool(self.api_key)

        try:
            async with self._make_client(timeout=self.serving.timeout_seconds) as client:
                # Step 1: Enqueue job and obtain Gradio event_id
                post_headers = {
                    **self._auth_headers(),
                    "Accept": "application/json",
                }
                post_resp = await client.post(call_url, json=payload, headers=post_headers)
                if post_resp.status_code >= 400:
                    raise _format_http_error(
                        post_resp.status_code,
                        post_resp.text,
                        self.base_url,
                        has_token=has_token,
                    )

                try:
                    post_body = post_resp.json()
                except ValueError as exc:
                    raise RuntimeError(
                        f"Hugging Face Space at {self.base_url} returned non-JSON response "
                        f"from POST {call_url}: {_truncate_detail(post_resp.text)}"
                    ) from exc

                event_id = post_body.get("event_id") if isinstance(post_body, dict) else None
                if not event_id or not isinstance(event_id, str):
                    raise RuntimeError(
                        f"Hugging Face Space at {self.base_url} did not return a valid 'event_id' "
                        f"from {call_url}."
                    )

                # Step 2: Stream SSE result for event_id
                stream_url = f"{call_url}/{event_id}"
                stream_headers = {
                    **self._auth_headers(),
                    "Accept": "text/event-stream",
                }
                async with client.stream("GET", stream_url, headers=stream_headers) as stream_resp:
                    if stream_resp.status_code >= 400:
                        await stream_resp.aread()
                        raise _format_http_error(
                            stream_resp.status_code,
                            stream_resp.text,
                            self.base_url,
                            has_token=has_token,
                        )
                    event_name, event_data = await self._read_sse_result(stream_resp)

        except RuntimeError:
            raise
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                f"Request to Hugging Face Space at {self.base_url} timed out after "
                f"{self.serving.timeout_seconds:g}s. ZeroGPU cold starts or Space wake-ups "
                f"can take 30-90s; retry once the Space is warm or increase `timeout_seconds`."
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise RuntimeError(
                f"Could not connect to Hugging Face Space at {self.base_url} ({exc}). "
                f"Verify the Space URL (`https://<user>-<space>.hf.space`) and network access."
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"HTTP transport error talking to Hugging Face Space at {self.base_url}: {exc}"
            ) from exc

        if event_name == "error":
            raise _format_sse_error(event_data, self.base_url, has_token=has_token)

        return _parse_complete_payload(event_data, self.base_url, base_seed=base_seed)

    async def health(self) -> dict[str, Any]:
        """Probe the Hugging Face Space's Gradio 5 API metadata (`/gradio_api/info` or `/config`)."""
        timeout = min(float(self.serving.timeout_seconds), 15.0)
        has_token = bool(self.api_key)
        headers = {**self._auth_headers(), "Accept": "application/json"}

        try:
            async with self._make_client(timeout=timeout) as client:
                info_url = f"{self.base_url}/gradio_api/info"
                resp = await client.get(info_url, headers=headers)

                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except ValueError:
                        data = {}
                    named = data.get("named_endpoints", {}) if isinstance(data, dict) else {}
                    endpoints = sorted(named.keys()) if isinstance(named, dict) else []
                    ep_key = f"/{self.api_name}"
                    has_ep = (
                        ep_key in named or self.api_name in named
                        if isinstance(named, dict)
                        else False
                    )
                    return {
                        "status": "ok",
                        "backend": "hf_space",
                        "base_url": self.base_url,
                        "api_name": self.api_name,
                        "endpoint_available": has_ep,
                        "endpoints": endpoints,
                    }

                if resp.status_code == 404:
                    # Fallback for Spaces where /gradio_api/info is disabled but /config is served
                    cfg_resp = await client.get(f"{self.base_url}/config", headers=headers)
                    if cfg_resp.status_code == 200:
                        try:
                            cfg_data = cfg_resp.json()
                        except ValueError:
                            cfg_data = {}
                        return {
                            "status": "ok",
                            "backend": "hf_space",
                            "base_url": self.base_url,
                            "api_name": self.api_name,
                            "endpoint_available": None,
                            "gradio_version": (
                                cfg_data.get("version") if isinstance(cfg_data, dict) else None
                            ),
                        }
                    raise _format_http_error(
                        cfg_resp.status_code,
                        cfg_resp.text,
                        self.base_url,
                        has_token=has_token,
                    )

                raise _format_http_error(
                    resp.status_code,
                    resp.text,
                    self.base_url,
                    has_token=has_token,
                )

        except RuntimeError:
            raise
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                f"Health check to Hugging Face Space at {self.base_url} timed out after {timeout:g}s."
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise RuntimeError(
                f"Could not reach Hugging Face Space at {self.base_url} ({exc})."
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"HTTP error probing Hugging Face Space at {self.base_url}: {exc}"
            ) from exc
