"""Interactive and non-interactive first-time setup wizard for Stylus (`stylus setup`).

Guides users across Windows, macOS, and Linux to:
1. Inspect detected hardware (GPU/VRAM or Apple Silicon RAM, `llama-server`, `colab` CLI,
   local models) and confirm Phase 1 Whole-Manuscript Review works immediately with 0 GPU.
2. Select target coding agent(s), scope (`user` | `project`), and MCP wiring (`--with-mcp`),
   detecting existing native plugin installs to prevent duplicate loose skills/MCP configs.
3. Choose a Phase-2 compute backend (`local` | `colab` | `hf_space` | `phase1_only`) for
   Comet-4.1-Prelude (PRL) and Comet-4.1-Fugue (PRB/PRX), optionally downloading & verifying
   local GGUF weights, actively calibrating `--device` / `--n-gpu-layers` (preventing the
   8 GB Windows WDDM swap cliff), and saving persistent cross-workspace config so
   `stylus serve` works in 1 command from any paper workspace.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from asr import __version__
from asr import colab as asr_colab
from asr.calibration import calibrate_local_serving, fetch_latest_llama_cpp_release
from asr.colab import COLAB_INSTALL_HINT, DEFAULT_BASE_GGUF_REPO
from asr.env import EnvReport, detect_environment
from asr.installer import (
    NATIVE_PLUGIN_HINTS,
    VALID_AGENTS,
    VALID_SCOPES,
    detect_installed_agents,
    detect_native_plugin_install,
    install_agent_integrations,
    parse_agent_selection,
)
from asr.models_dl import (
    VALID_QUANTS,
    ProgressCallback,
    download_models,
    resolve_quant_choice,
)
from asr.user_config import UserConfig, load_user_config, save_user_config

WIZARD_AGENTS: tuple[str, ...] = (
    "antigravity",
    "claude",
    "codex",
    "cursor",
    "copilot",
    "windsurf",
    "opencode",
    "generic",
)
VALID_SETUP_AGENTS: tuple[str, ...] = ("skip", *VALID_AGENTS)
CONCRETE_SETUP_BACKENDS: tuple[str, ...] = ("local", "colab", "hf_space", "phase1_only")
VALID_SETUP_BACKENDS: tuple[str, ...] = ("auto", *CONCRETE_SETUP_BACKENDS)
NATIVE_PLUGIN_CLIS: tuple[str, ...] = ("agy", "claude", "codex", "gemini")

PromptFn = Callable[[str], str]
EchoFn = Callable[[str], None]
NativeCmdRunner = Callable[[list[str]], tuple[int, str, str]]

_NATIVE_PLUGIN_INSTALL_SPECS: dict[str, tuple[str, list[list[str]]]] = {
    "antigravity": (
        "agy",
        [["agy", "plugin", "install", "https://github.com/Misaka16384/stylus"]],
    ),
    "claude": (
        "claude",
        [
            ["claude", "plugin", "marketplace", "add", "Misaka16384/stylus"],
            ["claude", "plugin", "install", "stylus@stylus-plugins"],
        ],
    ),
    "codex": (
        "codex",
        [["codex", "plugin", "marketplace", "add", "Misaka16384/stylus"]],
    ),
}


@dataclass
class SetupReport:
    interactive: bool
    dry_run: bool
    env: dict[str, Any]
    detected_agents: list[str]
    available_plugin_clis: dict[str, str | None]
    selected_agents: list[str]
    scope: str
    workspace: str
    with_mcp: bool
    selected_backend: str  # "local" | "colab" | "hf_space" | "phase1_only"
    resolved_quant: str
    recommended_preset: str
    agent_install: dict[str, Any] | None = None
    native_plugin_installs: list[dict[str, Any]] = field(default_factory=list)
    model_download: dict[str, Any] | None = None
    native_plugin_commands: dict[str, str] = field(default_factory=dict)
    next_steps: list[str] = field(default_factory=list)
    calibration: dict[str, Any] | None = None
    colab_preflight: dict[str, Any] | None = None
    user_config_path: str | None = None
    llama_release_hint: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_native_plugin_clis() -> dict[str, str | None]:
    """Probe PATH for native plugin manager CLIs (`agy`, `claude`, `codex`, `gemini`)."""
    return {cli: shutil.which(cli) for cli in NATIVE_PLUGIN_CLIS}


def _default_run_native_cmd(argv: list[str]) -> tuple[int, str, str]:
    """Execute a native plugin CLI command safely without interactive stdin."""
    exe = shutil.which(argv[0]) or argv[0]
    try:
        proc = subprocess.run(
            [exe, *argv[1:]],
            capture_output=True,
            text=True,
            timeout=180,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)


def _eligible_native_plugin_agents(
    selected_agents: list[str],
    available_clis: dict[str, str | None],
    *,
    scope: str,
    home_dir: Path,
    workspace: Path,
    force: bool,
) -> list[str]:
    """Return user-scope selected agents that can be installed via an available native plugin CLI."""
    if scope != "user" or force:
        return []
    eligible: list[str] = []
    for ag in selected_agents:
        spec = _NATIVE_PLUGIN_INSTALL_SPECS.get(ag)
        if spec is None:
            continue
        cli_name = spec[0]
        if not available_clis.get(cli_name):
            continue
        if detect_native_plugin_install(ag, home_dir=home_dir, workspace=workspace, scope=scope) is not None:
            continue
        eligible.append(ag)
    return eligible


def _install_via_native_plugin_cli(
    agent: str,
    *,
    dry_run: bool,
    runner: NativeCmdRunner,
) -> dict[str, Any]:
    """Run (or preview) the native plugin install command(s) for a single agent."""
    cli_name, cmd_list = _NATIVE_PLUGIN_INSTALL_SPECS[agent]
    rendered = [" ".join(cmd) for cmd in cmd_list]
    if dry_run:
        return {
            "agent": agent,
            "cli": cli_name,
            "commands": rendered,
            "status": "dry_run",
            "detail": "Dry run — native plugin CLI not executed.",
        }
    for argv in cmd_list:
        rc, stdout, stderr = runner(argv)
        if rc != 0:
            err_msg = (stderr or stdout).strip()[:300] or f"exit code {rc}"
            return {
                "agent": agent,
                "cli": cli_name,
                "commands": rendered,
                "status": "failed",
                "detail": f"Command failed ({' '.join(argv)}): {err_msg}",
            }
    detail = (
        "Installed via native plugin manager (reload/restart Antigravity once for sidebar visibility)."
        if agent == "antigravity"
        else "Installed via native plugin manager."
    )
    return {
        "agent": agent,
        "cli": cli_name,
        "commands": rendered,
        "status": "installed",
        "detail": detail,
    }


def _default_backend_from_env(env_report: EnvReport) -> str:
    rec = (env_report.recommended_backend or "").strip().lower()
    if rec in ("local_gpu_12gb", "local_gpu_8gb", "apple_silicon_24gb", "apple_silicon_16gb"):
        return "local"
    if rec in ("colab", "colab_or_hf_space"):
        return "colab"
    return "colab"


def _default_prompt(prompt_text: str) -> str:
    sys.stdout.write(prompt_text)
    sys.stdout.flush()
    return input()


def _safe_prompt(prompt_fn: PromptFn, prompt_text: str, default: str = "") -> str:
    try:
        answer = prompt_fn(prompt_text)
    except EOFError:
        return default
    return answer.strip() if answer is not None else default


def _parse_yes_no(raw: str, *, default: bool) -> bool:
    val = raw.strip().lower()
    if not val:
        return default
    if val in ("y", "yes", "true", "1"):
        return True
    if val in ("n", "no", "false", "0"):
        return False
    return default


def _parse_wizard_agent_input(
    raw: str,
    *,
    home_dir: Path,
    workspace: Path,
    scope: str,
) -> list[str] | None:
    """Parse numbered or named interactive agent selection. Returns `[]` for `skip`, `None` if invalid."""
    text = raw.strip().lower()
    if not text or text == "auto":
        return detect_installed_agents(home_dir=home_dir, workspace=workspace, scope=scope)
    if text == "skip":
        return []
    if text == "all":
        return list(WIZARD_AGENTS)

    tokens = [tok for tok in text.replace(",", " ").split() if tok]
    if not tokens:
        return detect_installed_agents(home_dir=home_dir, workspace=workspace, scope=scope)
    if tokens == ["skip"]:
        return []

    resolved: list[str] = []
    for tok in tokens:
        if tok == "skip":
            return []
        if tok.isdigit():
            idx = int(tok)
            if 1 <= idx <= len(WIZARD_AGENTS):
                name = WIZARD_AGENTS[idx - 1]
                if name not in resolved:
                    resolved.append(name)
                continue
            return None
        if tok in VALID_AGENTS:
            _, expanded = parse_agent_selection(tok, home_dir=home_dir, workspace=workspace, scope=scope)
            for name in expanded:
                if name not in resolved:
                    resolved.append(name)
            continue
        return None
    return resolved


def _parse_wizard_backend_input(raw: str, *, default_backend: str) -> str | None:
    text = raw.strip().lower()
    if not text or text == "auto":
        return default_backend
    num_map = {
        "1": "local",
        "2": "colab",
        "3": "hf_space",
        "4": "phase1_only",
    }
    if text in num_map:
        return num_map[text]
    if text in CONCRETE_SETUP_BACKENDS:
        return text
    return None


def _collect_native_plugin_commands(
    selected_agents: list[str],
    available_clis: dict[str, str | None],
) -> dict[str, str]:
    cmds: dict[str, str] = {}
    if "antigravity" in selected_agents or available_clis.get("agy"):
        cmds["antigravity"] = NATIVE_PLUGIN_HINTS["antigravity"]
    if "claude" in selected_agents or available_clis.get("claude"):
        cmds["claude"] = NATIVE_PLUGIN_HINTS["claude"]
    if "codex" in selected_agents or available_clis.get("codex"):
        cmds["codex"] = NATIVE_PLUGIN_HINTS["codex"]
    if "antigravity" in selected_agents or available_clis.get("gemini"):
        cmds["gemini"] = NATIVE_PLUGIN_HINTS["gemini"]
    return cmds


def _safe_preflight_colab() -> dict[str, Any] | None:
    """Invoke `asr.colab.preflight_colab_cli()` safely (0 CU billed) without ever raising."""
    fn = getattr(asr_colab, "preflight_colab_cli", None)
    if not callable(fn):
        return None
    try:
        res = fn()
        return res if isinstance(res, dict) else None
    except Exception as exc:
        return {
            "colab_cli_path": None,
            "authenticated": False,
            "usage": "",
            "error": str(exc),
        }


def _build_next_steps(
    *,
    selected_backend: str,
    env_report: EnvReport,
    resolved_quant: str,
    recommended_preset: str,
    models_downloaded_now: bool,
    llama_release_hint: dict[str, str] | None = None,
    colab_preflight: dict[str, Any] | None = None,
) -> list[str]:
    steps: list[str] = []
    if selected_backend == "local":
        if not env_report.llama_server_path:
            if llama_release_hint and llama_release_hint.get("download_url"):
                tag = llama_release_hint.get("tag", "latest")
                asset = llama_release_hint.get("asset_name", "llama.cpp")
                steps.append(
                    f"Install llama-server ({tag} / {asset}): {llama_release_hint['download_url']}"
                )
            elif env_report.llama_install_hint:
                steps.append(f"Install llama-server: {env_report.llama_install_hint}")
        all_local_present = bool(env_report.local_models) and all(env_report.local_models.values())
        if not models_downloaded_now and not all_local_present:
            steps.append(f"Download & verify Comet-12B + Base GGUF: stylus download-models --quant {resolved_quant}")
        steps.append(
            f"Launch local multi-LoRA llama-server in 1 command: stylus serve "
            f"(or inspect exact command: stylus serve-cmd --preset {recommended_preset})"
        )
    elif selected_backend == "colab":
        cli_missing = (not env_report.colab_cli_path) or (
            colab_preflight is not None and not colab_preflight.get("colab_cli_path")
        )
        if cli_missing:
            steps.append(f"Install & authenticate Colab CLI: {COLAB_INSTALL_HINT}")
        elif colab_preflight is not None and not colab_preflight.get("authenticated"):
            steps.append("Authenticate Colab CLI once (0 CU billed): colab login")
        steps.append(
            f"Boot Colab GPU server (auto-fetches Comet 4.1 GGUFs from v5.5.0 weights archive): stylus colab-serve start --gpu T4 --quant {resolved_quant}"
        )
        steps.append("Open private tunnel (auto SSH / exec_bridge): stylus colab-serve tunnel")
        steps.append("Stop Colab GPU when done (0.00 CU/hr): stylus colab-serve stop")
    elif selected_backend == "hf_space":
        steps.append("Configure or deploy a Hugging Face ZeroGPU Space (see deploy/hf_space/README.md)")
        steps.append(
            "Draft remotely with local LaTeX masking: stylus draft --backend hf_space --base-url https://<your-space>.hf.space --style prl --input <skeleton.txt>"
        )
    else:  # phase1_only
        steps.append("Run Phase 1 whole-manuscript review now (0 GPU): stylus scan-paper main.tex")
        steps.append("Check LaTeX build log & page limit (0 GPU): stylus check-build main.tex --page-limit 4")

    steps.append("Verify readiness anytime: stylus detect-env --no-json")
    steps.append("Open your agent and run /stylus or /stylus-setup")
    return steps


def _format_hardware_banner(
    env_report: EnvReport,
    detected_agents: list[str],
    available_clis: dict[str, str | None],
) -> list[str]:
    gpu_vendor = getattr(env_report, "gpu_vendor", None)
    vendor_tag = f" [{gpu_vendor}]" if gpu_vendor else ""
    gpu_str = (
        f"{env_report.gpu_name} ({env_report.gpu_vram_gb:.1f} GB VRAM){vendor_tag}"
        if env_report.gpu_name and env_report.gpu_vram_gb is not None
        else (f"{env_report.gpu_name}{vendor_tag}" if env_report.gpu_name else "none detected")
    )
    ram_str = f"{env_report.system_ram_gb:.1f} GB" if env_report.system_ram_gb is not None else "unknown"
    llama_str = env_report.llama_server_path or "not found"
    colab_str = env_report.colab_cli_path or "not installed"
    models_parts = [
        f"{k}={'OK' if v else 'missing'}" for k, v in env_report.local_models.items()
    ]
    models_str = ", ".join(models_parts) if models_parts else "not checked"
    cli_hits = [name for name, path in available_clis.items() if path]
    cli_str = ", ".join(cli_hits) if cli_hits else "none on PATH"

    lines = [
        f"=== Stylus v{__version__} First-Time Setup (Comet-4.1-Prelude / Comet-4.1-Fugue) ===",
        f"Platform:     {env_report.platform_os} ({env_report.arch}) | GPU: {gpu_str} | RAM: {ram_str}",
        f"Runtimes:     llama-server={llama_str} | colab CLI={colab_str}",
        f"Local models: {models_str}",
        f"Agents found: {', '.join(detected_agents)} | Plugin CLIs: {cli_str}",
    ]
    if env_report.hardware_backend_hint:
        lines.append(f"Backend hint: {env_report.hardware_backend_hint}")
    lines.append(
        "Phase 1 Whole-Manuscript Review works immediately with 0 GPU! (`scan-paper`, `render-pages`, `check-build`, `audit`, `lint`)"
    )
    return lines


def run_setup_wizard(
    *,
    interactive: bool = True,
    agent: str = "auto",
    scope: str = "user",
    workspace: Path | str = ".",
    backend: str = "auto",
    quant: str = "auto",
    with_mcp: bool = True,
    download: bool = False,
    dry_run: bool = False,
    force: bool = False,
    prefer_native_plugin: bool | None = None,
    calibrate: bool = True,
    fetch_llama_release: bool | None = None,
    models_dir: Path | str = Path("models"),
    base_repo: str = DEFAULT_BASE_GGUF_REPO,
    config_path: Path | str | None = None,
    home_dir: Path | None = None,
    env_report: EnvReport | None = None,
    prompt_fn: PromptFn | None = None,
    echo_fn: EchoFn | None = None,
    progress_cb: ProgressCallback | None = None,
    transport: httpx.BaseTransport | None = None,
    run_native_cmd: NativeCmdRunner | None = None,
) -> SetupReport:
    """Run Stylus interactive or non-interactive first-time setup wizard."""
    scope_norm = scope.strip().lower()
    if scope_norm not in VALID_SCOPES:
        raise ValueError(f"Invalid --scope '{scope}'. Expected one of: {', '.join(VALID_SCOPES)}.")

    backend_norm = backend.strip().lower()
    if backend_norm not in VALID_SETUP_BACKENDS:
        raise ValueError(
            f"Invalid --backend '{backend}'. Expected one of: {', '.join(VALID_SETUP_BACKENDS)}."
        )

    quant_raw = quant.strip()
    if quant_raw.lower() != "auto" and quant_raw.upper() not in {q.upper() for q in VALID_QUANTS if q != "auto"}:
        raise ValueError(f"Invalid --quant '{quant}'. Expected one of: {', '.join(VALID_QUANTS)}.")

    home = (home_dir or Path.home()).expanduser()
    ws = Path(workspace).resolve()
    env = (
        env_report
        if env_report is not None
        else detect_environment(ws, config_path=config_path, check_server=False)
    )
    detected_agents = detect_installed_agents(home_dir=home, workspace=ws, scope=scope_norm)
    available_clis = detect_native_plugin_clis()

    default_backend = _default_backend_from_env(env)
    recommended_preset = env.recommended_preset or "default"
    resolved_quant = resolve_quant_choice(quant_raw, env_report=env)

    ask: PromptFn = prompt_fn or _default_prompt
    say: EchoFn = echo_fn or (lambda msg: print(msg))

    selected_agents: list[str]
    chosen_scope = scope_norm
    chosen_mcp = with_mcp
    chosen_backend = default_backend if backend_norm == "auto" else backend_norm
    should_download = download
    use_native_plugin = bool(prefer_native_plugin) if prefer_native_plugin is not None else False
    native_candidates: list[str] = []
    colab_preflight: dict[str, Any] | None = None

    if interactive:
        for line in _format_hardware_banner(env, detected_agents, available_clis):
            say(line)
        say("")

        # Step 1: Choose Agent(s)
        say("Step 1 — Choose Agent(s) to install Stylus Skill + onboarding skill:")
        for idx, ag in enumerate(WIZARD_AGENTS, 1):
            tags: list[str] = []
            if ag in detected_agents:
                tags.append("detected")
            native_at_initial = detect_native_plugin_install(
                ag, home_dir=home, workspace=ws, scope=chosen_scope
            )
            if native_at_initial is not None:
                tags.append(f"native plugin at {native_at_initial}")
            marker = f" [{'; '.join(tags)}]" if tags else ""
            say(f"  {idx}. {ag}{marker}")
        say(f"  auto  -> detected agents ({', '.join(detected_agents)}) [default]")
        say("  all   -> install for all 8 agents")
        say("  skip  -> skip agent installation")

        parsed_agents: list[str] | None = None
        picked_auto = False
        for _ in range(3):
            raw_agents = _safe_prompt(
                ask,
                "Select agents (numbers/names, comma-separated, 'auto', 'all', or 'skip') [auto]: ",
                default="auto",
            )
            picked_auto = raw_agents.strip().lower() in ("", "auto")
            parsed_agents = _parse_wizard_agent_input(
                raw_agents, home_dir=home, workspace=ws, scope=chosen_scope
            )
            if parsed_agents is not None:
                break
            say("  Unrecognized agent selection; enter numbers 1-8, agent names, 'auto', 'all', or 'skip'.")
        selected_agents = (
            parsed_agents
            if parsed_agents is not None
            else detect_installed_agents(home_dir=home, workspace=ws, scope=chosen_scope)
        )

        if selected_agents:
            raw_scope = _safe_prompt(
                ask,
                f"Install scope ('user' or 'project') [{chosen_scope}]: ",
                default=chosen_scope,
            ).lower()
            if raw_scope in VALID_SCOPES and raw_scope != chosen_scope:
                chosen_scope = raw_scope
                if picked_auto:
                    selected_agents = detect_installed_agents(
                        home_dir=home, workspace=ws, scope=chosen_scope
                    )

            mcp_hint = "Y/n" if chosen_mcp else "y/N"
            raw_mcp = _safe_prompt(
                ask,
                f"Wire Stylus MCP server config (--with-mcp)? [{mcp_hint}]: ",
                default="",
            )
            chosen_mcp = _parse_yes_no(raw_mcp, default=chosen_mcp)

            if not force:
                for ag in selected_agents:
                    native_path = detect_native_plugin_install(
                        ag, home_dir=home, workspace=ws, scope=chosen_scope
                    )
                    if native_path is not None:
                        say(
                            f"  [{ag}] already managed by native plugin at {native_path} — "
                            "skipping duplicate loose skill/MCP (pass --force to override)"
                        )

            native_cmds_preview = _collect_native_plugin_commands(selected_agents, available_clis)
            if native_cmds_preview:
                say("Native 1-command plugin installs for your selected/detected agents:")
                for k, cmd in native_cmds_preview.items():
                    say(f"  - {k}: {cmd}")

            native_candidates = _eligible_native_plugin_agents(
                selected_agents,
                available_clis,
                scope=chosen_scope,
                home_dir=home,
                workspace=ws,
                force=force,
            )
            if native_candidates and prefer_native_plugin is None:
                raw_native = _safe_prompt(
                    ask,
                    f"Install via native plugin manager ({', '.join(native_candidates)}) instead of loose skill/MCP files? [Y/n]: ",
                    default="",
                )
                use_native_plugin = _parse_yes_no(raw_native, default=True)
        say("")

        # Step 2: Choose Phase-2 Compute Backend
        say("Step 2 — Choose Phase-2 Compute Backend (Comet-4.1-Prelude PRL / Comet-4.1-Fugue PRB/PRX):")
        rec_local = " [Recommended]" if default_backend == "local" else ""
        rec_colab = " [Recommended]" if default_backend == "colab" else ""
        accel_label = (
            "Vulkan"
            if env.gpu_vendor in ("amd", "intel")
            else ("CUDA" if env.gpu_vendor == "nvidia" else ("Metal" if env.gpu_vendor == "apple" else ""))
        )
        accel_suffix = f", {accel_label}" if accel_label else ""
        say(
            f"  1. local       — Local GPU / Apple Silicon `llama-server` "
            f"(quant={resolved_quant}, --preset {recommended_preset}{accel_suffix}){rec_local}"
        )
        say(
            f"  2. colab       — Google Colab T4/L4 (0 local GPU; auto-fetches Comet 4.1 GGUFs from v5.5.0 weights archive){rec_colab}"
        )
        say("  3. hf_space    — Hugging Face Spaces ZeroGPU (0 local GPU; free hosted, local LaTeX masking)")
        say("  4. phase1_only — Zero GPU right now (whole-manuscript review, audit & build-check immediately)")

        default_num = str(CONCRETE_SETUP_BACKENDS.index(default_backend) + 1)
        parsed_backend: str | None = None
        for _ in range(3):
            raw_be = _safe_prompt(
                ask,
                f"Select compute path (1-4 or name) [{default_num}={default_backend}]: ",
                default=default_backend,
            )
            parsed_backend = _parse_wizard_backend_input(raw_be, default_backend=default_backend)
            if parsed_backend is not None:
                break
            say("  Unrecognized backend; enter 1, 2, 3, 4 or local/colab/hf_space/phase1_only.")
        chosen_backend = parsed_backend or default_backend

        if chosen_backend == "local":
            accel_note = f" via {accel_label}" if accel_label else ""
            say(
                f"  Local setup{accel_note}: recommended quant={resolved_quant}, preset=--preset {recommended_preset}."
            )
            if env.llama_server_path:
                say(f"  llama-server found at: {env.llama_server_path}")
            else:
                say(f"  llama-server not found on PATH. Install hint: {env.llama_install_hint}")
            dl_hint = "Y/n" if should_download else "y/N"
            raw_dl = _safe_prompt(
                ask,
                f"Download & SHA-256-verify Comet LoRAs + google/gemma-4-12B ({resolved_quant}) Base GGUF now? [{dl_hint}]: ",
                default="",
            )
            should_download = _parse_yes_no(raw_dl, default=should_download)
            if not should_download:
                say(f"  Skipped download for now. Run later: stylus download-models --quant {resolved_quant}")
        elif chosen_backend == "colab":
            colab_preflight = _safe_preflight_colab()
            if env.colab_cli_path:
                say(f"  colab CLI found at: {env.colab_cli_path}")
            else:
                say(f"  colab CLI not installed. {COLAB_INSTALL_HINT}")
            if colab_preflight is not None:
                if colab_preflight.get("authenticated"):
                    usage_txt = (colab_preflight.get("usage") or "").strip()
                    say(f"  Colab preflight (0 CU billed): authenticated{f' — {usage_txt}' if usage_txt else ''}")
                elif colab_preflight.get("error"):
                    say(f"  Colab preflight (0 CU billed): {colab_preflight['error']}")
            say(
                f"  Start on Colab (auto-fetches Comet 4.1 GGUFs from v5.5.0 weights archive): "
                f"stylus colab-serve start --gpu T4 --quant {resolved_quant}"
            )
        elif chosen_backend == "hf_space":
            say("  See deploy/hf_space/README.md and run: stylus draft --backend hf_space --base-url https://<your-space>.hf.space")
        else:
            say("  Phase 1 Only selected — zero GPU needed! Run `stylus scan-paper main.tex` or `stylus check-build main.tex` right away.")
        say("")
    else:
        agent_tokens = [tok.strip().lower() for tok in agent.split(",") if tok.strip()]
        if not agent_tokens:
            raise ValueError(
                f"Empty --agent value. Expected one or more of: {', '.join(VALID_SETUP_AGENTS)}."
            )
        if "skip" in agent_tokens:
            if len(agent_tokens) > 1:
                raise ValueError("Cannot combine 'skip' with other agents in --agent.")
            selected_agents = []
        else:
            _, selected_agents = parse_agent_selection(
                agent, home_dir=home, workspace=ws, scope=chosen_scope
            )
            native_candidates = _eligible_native_plugin_agents(
                selected_agents,
                available_clis,
                scope=chosen_scope,
                home_dir=home,
                workspace=ws,
                force=force,
            )

    # Step 3: Execute, Calibrate, Persist UserConfig & Recap
    agent_install_dict: dict[str, Any] | None = None
    native_plugin_installs: list[dict[str, Any]] = []
    loose_agents = list(selected_agents)
    if use_native_plugin and native_candidates:
        native_runner = run_native_cmd or _default_run_native_cmd
        for ag in native_candidates:
            native_plugin_installs.append(
                _install_via_native_plugin_cli(ag, dry_run=dry_run, runner=native_runner)
            )
        native_set = set(native_candidates)
        loose_agents = [ag for ag in selected_agents if ag not in native_set]

    if loose_agents:
        install_rep = install_agent_integrations(
            agent=",".join(loose_agents),
            scope=chosen_scope,
            workspace=ws,
            with_mcp=chosen_mcp,
            dry_run=dry_run,
            force=force,
            home_dir=home,
        )
        agent_install_dict = install_rep.to_dict()

    model_download_dict: dict[str, Any] | None = None
    models_downloaded_now = False
    if chosen_backend == "local" and should_download:
        dl_rep = download_models(
            models_dir=models_dir,
            include_loras=True,
            include_base=True,
            quant=resolved_quant,
            base_repo=base_repo,
            dry_run=dry_run,
            env_report=env,
            progress_cb=progress_cb,
            transport=transport,
        )
        model_download_dict = dl_rep.to_dict()
        models_downloaded_now = not dry_run

    calibration_dict: dict[str, Any] | None = None
    llama_release_hint: dict[str, str] | None = None
    user_config_path_str: str | None = None
    should_fetch_release = (
        (transport is None and env_report is None)
        if fetch_llama_release is None
        else bool(fetch_llama_release)
    )

    if chosen_backend == "local" and not dry_run:
        models_dir_abs = Path(models_dir).expanduser().resolve()
        base_gguf_abs = models_dir_abs / "base.gguf"
        prl_lora_abs = models_dir_abs / "loras" / "comet-4.1-prelude-f16.gguf"
        prb_lora_abs = models_dir_abs / "loras" / "comet-4.1-fugue-f16.gguf"

        existing_loras = [p for p in (prl_lora_abs, prb_lora_abs) if p.is_file()]
        fallback_vram_mib = (
            int(env.gpu_vram_gb * 1024 * 0.90) if env.gpu_vram_gb is not None else None
        )
        cal_res = calibrate_local_serving(
            base_gguf_path=base_gguf_abs if base_gguf_abs.is_file() else None,
            llama_server_bin=env.llama_server_path,
            lora_paths=existing_loras if len(existing_loras) >= 2 else None,
            run_bench=(calibrate and base_gguf_abs.is_file()),
            run_server_probe=(calibrate and base_gguf_abs.is_file() and len(existing_loras) >= 2),
            is_windows=(env.platform_os.lower() == "windows") if env.platform_os else None,
            fallback_preset=recommended_preset,
            fallback_vram_mib=fallback_vram_mib,
        )
        calibration_dict = cal_res.to_dict()
        if cal_res.selected_device is not None:
            recommended_preset = cal_res.recommended_preset

        if not env.llama_server_path and should_fetch_release:
            llama_release_hint = fetch_latest_llama_cpp_release(
                os_name=env.platform_os,
                arch=env.arch,
                gpu_vendor=env.gpu_vendor,
                timeout=3.0,
                transport=transport,
            )

        existing_cfg = load_user_config(home_dir=home) or UserConfig()
        prev_host = (
            existing_cfg.serving_profile.host
            if existing_cfg.serving_profile is not None
            else "127.0.0.1"
        )
        prev_port = (
            existing_cfg.serving_profile.port
            if existing_cfg.serving_profile is not None
            else 8080
        )
        updated_cfg = existing_cfg.model_copy(
            update={
                "models_dir": str(models_dir_abs),
                "base_model_gguf": str(base_gguf_abs),
                "prl_lora_path": str(prl_lora_abs),
                "prb_lora_path": str(prb_lora_abs),
                "llama_server_path": env.llama_server_path or existing_cfg.llama_server_path,
                "preferred_backend": "local",
                "serving_profile": cal_res.to_serving_profile(host=prev_host, port=prev_port),
                "calibration_meta": {
                    "method": cal_res.method,
                    "device_id": cal_res.recommended_device_id,
                    "device_name": cal_res.selected_device.name if cal_res.selected_device else None,
                    "total_vram_mib": cal_res.selected_device.total_vram_mib if cal_res.selected_device else None,
                    "free_vram_mib": cal_res.selected_device.free_vram_mib if cal_res.selected_device else None,
                    "estimated_ngl": cal_res.estimated_ngl,
                    "calibrated_ngl": cal_res.calibrated_ngl,
                    "cliff_detected_at": cal_res.cliff_detected_at,
                    "bench_points": [bp.to_dict() for bp in cal_res.bench_points],
                    "server_probe_points": [sp.to_dict() for sp in cal_res.server_probe_points],
                    "quant": resolved_quant,
                },
            }
        )
        saved_path = save_user_config(updated_cfg, home_dir=home)
        user_config_path_str = str(saved_path)
    elif chosen_backend == "colab":
        if colab_preflight is None and not dry_run:
            colab_preflight = _safe_preflight_colab()
        if not dry_run:
            existing_cfg = load_user_config(home_dir=home) or UserConfig()
            colab_meta = dict(existing_cfg.colab)
            colab_meta.update(
                {
                    "quant": resolved_quant,
                    "gpu": "T4",
                    "authenticated": bool(colab_preflight.get("authenticated")) if colab_preflight else False,
                    "usage": str(colab_preflight.get("usage") or "") if colab_preflight else "",
                }
            )
            updated_cfg = existing_cfg.model_copy(
                update={
                    "preferred_backend": "colab",
                    "colab": colab_meta,
                }
            )
            saved_path = save_user_config(updated_cfg, home_dir=home)
            user_config_path_str = str(saved_path)
    elif not dry_run:
        existing_cfg = load_user_config(home_dir=home) or UserConfig()
        updated_cfg = existing_cfg.model_copy(update={"preferred_backend": chosen_backend})
        saved_path = save_user_config(updated_cfg, home_dir=home)
        user_config_path_str = str(saved_path)

    native_plugin_commands = _collect_native_plugin_commands(selected_agents, available_clis)
    next_steps = _build_next_steps(
        selected_backend=chosen_backend,
        env_report=env,
        resolved_quant=resolved_quant,
        recommended_preset=recommended_preset,
        models_downloaded_now=models_downloaded_now,
        llama_release_hint=llama_release_hint,
        colab_preflight=colab_preflight,
    )

    report = SetupReport(
        interactive=interactive,
        dry_run=dry_run,
        env=env.to_dict(),
        detected_agents=detected_agents,
        available_plugin_clis=available_clis,
        selected_agents=selected_agents,
        scope=chosen_scope,
        workspace=str(ws),
        with_mcp=chosen_mcp,
        selected_backend=chosen_backend,
        resolved_quant=resolved_quant,
        recommended_preset=recommended_preset,
        agent_install=agent_install_dict,
        native_plugin_installs=native_plugin_installs,
        model_download=model_download_dict,
        native_plugin_commands=native_plugin_commands,
        next_steps=next_steps,
        calibration=calibration_dict,
        colab_preflight=colab_preflight,
        user_config_path=user_config_path_str,
        llama_release_hint=llama_release_hint,
    )

    if interactive:
        for line in _format_recap_box(report):
            say(line)

    return report


def _format_recap_box(report: SetupReport) -> list[str]:
    mode_tag = " (DRY RUN)" if report.dry_run else ""
    lines = [f"--- Stylus Setup Complete{mode_tag} ---"]
    if report.native_plugin_installs or report.agent_install is not None:
        lines.append(
            f"Agents configured ({report.scope}, mcp={'on' if report.with_mcp else 'off'}): "
            f"{', '.join(report.selected_agents)}"
        )
        for npi in report.native_plugin_installs:
            cmd_preview = " && ".join(npi.get("commands", []))
            lines.append(
                f"  [{npi['agent']}] native plugin ({npi['status']}): {cmd_preview} — {npi.get('detail', '')}"
            )
        if report.agent_install is not None:
            actions = report.agent_install.get("actions", [])
            for act in actions:
                if act.get("skill_status") == "managed_by_native_plugin":
                    lines.append(
                        f"  [{act['agent']}] already managed by native plugin at "
                        f"{act.get('native_plugin_path')} — skipping duplicate loose skill/MCP"
                    )
                    continue
                lines.append(f"  [{act['agent']}] skill ({act['skill_status']}): {act['skill_path']}")
                for ref in act.get("extra_reference_paths", []):
                    lines.append(f"  [{act['agent']}] ref   ({act['skill_status']}): {ref}")
                for extra in act.get("extra_skill_paths", []):
                    lines.append(f"  [{act['agent']}] setup ({act['skill_status']}): {extra}")
                if act.get("mcp_path"):
                    lines.append(f"  [{act['agent']}] mcp   ({act['mcp_status']}): {act['mcp_path']}")
    else:
        lines.append("Agents configured: skipped")

    lines.append(
        f"Phase 2 backend: {report.selected_backend} "
        f"(quant={report.resolved_quant}, preset={report.recommended_preset})"
    )
    if report.calibration is not None:
        dev_id = report.calibration.get("recommended_device_id") or "auto"
        ngl = report.calibration.get("calibrated_ngl")
        method = report.calibration.get("method")
        lines.append(f"Calibration ({method}): device={dev_id}, n_gpu_layers={ngl}")
    if report.colab_preflight is not None:
        auth = "authenticated" if report.colab_preflight.get("authenticated") else "not authenticated"
        usage = (report.colab_preflight.get("usage") or "").strip()
        lines.append(f"Colab preflight: {auth}{f' ({usage})' if usage else ''}")
    if report.model_download is not None:
        dl_items = report.model_download.get("items", [])
        summary = ", ".join(f"{it['asset']}={it['status']}" for it in dl_items)
        lines.append(f"Models ({report.model_download.get('models_dir')}): {summary}")
    if report.user_config_path:
        lines.append(f"Saved config: {report.user_config_path}")

    lines.append("")
    lines.append("Next Steps:")
    for idx, step in enumerate(report.next_steps, 1):
        lines.append(f"  {idx}. {step}")
    return lines


def format_setup_report_human(report: SetupReport) -> str:
    """Format `SetupReport` cleanly for non-interactive `--no-json` CLI users."""
    env_d = report.env
    gpu_name = env_d.get("gpu_name")
    gpu_vram = env_d.get("gpu_vram_gb")
    gpu_vendor = env_d.get("gpu_vendor")
    sys_ram = env_d.get("system_ram_gb")
    vendor_tag = f" [{gpu_vendor}]" if gpu_vendor else ""
    gpu_str = (
        f"{gpu_name} ({gpu_vram:.1f} GB VRAM){vendor_tag}"
        if gpu_name and gpu_vram is not None
        else (f"{gpu_name}{vendor_tag}" if gpu_name else "none detected")
    )
    ram_str = f"{sys_ram:.1f} GB" if sys_ram is not None else "unknown"
    prefix = "DRY RUN — " if report.dry_run else ""
    lines = [
        f"{prefix}Stylus v{__version__} Setup Summary",
        f"Platform: {env_d.get('platform_os', '')} ({env_d.get('arch', '')}) | GPU: {gpu_str} | RAM: {ram_str}",
        "Phase 1 Whole-Manuscript Review: ready immediately (0 GPU)",
    ]
    if env_d.get("hardware_backend_hint"):
        lines.append(f"Backend hint: {env_d['hardware_backend_hint']}")
    if report.native_plugin_commands:
        lines.append("Native 1-command plugin installs:")
        for key, cmd in report.native_plugin_commands.items():
            lines.append(f"  - {key}: {cmd}")
    lines.extend(_format_recap_box(report))
    return "\n".join(lines)
