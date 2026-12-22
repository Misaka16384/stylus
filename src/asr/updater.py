"""Cross-platform update checker and multi-agent upgrader for Stylus (ASR).

Design contract:
- **Zero-intrusion version check (`check_for_update`)**:
  - 24-hour local cache inside the persistent user/plugin config directory
    (`resolve_user_config_path().parent / "update_check.json"`).
  - Short network timeout (`2.5s`), honors `REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE`
    and optional `GITHUB_TOKEN` / `GH_TOKEN`, silently degrades offline, and can
    be disabled at any time via `STYLUS_NO_UPDATE_CHECK=1`.
  - Never executes updates automatically—only surfaces factual metadata
    (`current_version`, `latest_version`, `update_available`, `release_url`,
    `upgrade_command`) for the user or Brain Agent.
- **Explicit 1-command upgrade (`run_upgrade`)**:
  - Cross-platform (Windows, macOS, Linux) and multi-agent (Google Antigravity,
    Claude Code, Gemini CLI, OpenAI Codex, Cursor, GitHub Copilot, Windsurf,
    OpenCode, Generic, plus `uv tool` / `uvx` / `pip`).
  - Preserves local Comet-12B / Gemma-4 weights and calibrated `config.json`.
  - On Windows / Git-backed native plugins, prefers clean in-place
    `git fetch --tags && git pull --ff-only` (bypassing Windows MCP directory
    locks) and never overwrites a dirty git working tree.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from asr import __version__
from asr.installer import (
    CONCRETE_AGENTS,
    VALID_AGENTS,
    VALID_SCOPES,
    detect_native_plugin_install,
    install_agent_integrations,
    parse_agent_selection,
    skill_target_path,
)
from asr.user_config import resolve_user_config_path

GITHUB_REPO = "Misaka16384/stylus"
GITHUB_REPO_URL = f"https://github.com/{GITHUB_REPO}"
GITHUB_GIT_URL = f"https://github.com/{GITHUB_REPO}.git"
GITHUB_LATEST_RELEASE_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"

UPDATE_CACHE_FILENAME = "update_check.json"
DEFAULT_UPDATE_CHECK_TTL_SECONDS = 24 * 3600
DEFAULT_UPDATE_CHECK_TIMEOUT_SECONDS = 2.5

NO_UPDATE_CHECK_ENV = "STYLUS_NO_UPDATE_CHECK"
UPDATE_CHECK_TTL_ENV = "STYLUS_UPDATE_CHECK_TTL_SECONDS"
VALID_UPGRADE_CHANNELS: tuple[str, ...] = ("stable", "main")

NATIVE_PLUGIN_AGENTS: tuple[str, ...] = ("antigravity", "claude", "gemini", "codex")

_SEMVER_RE = re.compile(
    r"^\s*v?(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?(?P<pre>[-+].+)?\s*$",
    re.IGNORECASE,
)

ReleaseFetcher = Callable[[float], dict[str, Any]]
CommandRunner = Callable[
    [list[str], Path | None, dict[str, str] | None],
    tuple[int, str, str],
]


@dataclass
class UpdateCheckResult:
    """Result of a throttled or forced Stylus update check."""

    current_version: str
    latest_version: str | None = None
    latest_tag: str | None = None
    update_available: bool = False
    release_url: str | None = None
    upgrade_command: str = "stylus upgrade"
    checked_at: str | None = None
    source: str = "disabled"  # "network" | "cache" | "disabled" | "offline_error"
    cache_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UpgradeStepResult:
    """Outcome of a single upgrade action (CLI, uvx cache, native plugin, or loose skill)."""

    target: str  # e.g. "cli:uv_tool", "cache:uvx", "plugin:antigravity", "skill:cursor"
    kind: str  # "cli" | "cache" | "native_plugin" | "loose_skill"
    strategy: str  # e.g. "uv_tool_install", "git_pull", "agy_reinstall", "claude_cli", ...
    status: str  # "upgraded" | "up_to_date" | "dry_run" | "skipped" | "manual_required" | "failed"
    detail: str
    commands: list[str] = field(default_factory=list)
    path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UpgradeReport:
    """Structured report for `stylus upgrade`."""

    current_version: str
    target_version: str | None
    target_ref: str
    channel: str
    platform_os: str
    update_available: bool
    dry_run: bool
    check_only: bool
    release_url: str | None
    preserved_assets_note: str
    steps: list[UpgradeStepResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_version": self.current_version,
            "target_version": self.target_version,
            "target_ref": self.target_ref,
            "channel": self.channel,
            "platform_os": self.platform_os,
            "update_available": self.update_available,
            "dry_run": self.dry_run,
            "check_only": self.check_only,
            "release_url": self.release_url,
            "preserved_assets_note": self.preserved_assets_note,
            "steps": [s.to_dict() for s in self.steps],
            "notes": list(self.notes),
            "ok": self.ok,
        }


# ---------------------------------------------------------------------------
# Version Parsing & Comparison
# ---------------------------------------------------------------------------


def parse_semver(version: str | None) -> tuple[int, int, int, int] | None:
    """Parse `vX.Y.Z` into `(major, minor, patch, is_final)` where `is_final=1` > prerelease `0`."""
    if not version or not isinstance(version, str):
        return None
    m = _SEMVER_RE.match(version)
    if not m:
        return None
    major = int(m.group("major"))
    minor = int(m.group("minor"))
    patch = int(m.group("patch") or 0)
    pre = (m.group("pre") or "").strip()
    # Treat `-alpha`/`-rc` as prerelease (< final), while `+local` metadata stays final.
    is_final = 0 if pre.startswith("-") else 1
    return (major, minor, patch, is_final)


def is_newer_version(latest: str | None, current: str | None) -> bool:
    """Return True strictly when `latest` is a higher semantic version than `current`."""
    p_lat = parse_semver(latest)
    p_cur = parse_semver(current)
    if p_lat is None or p_cur is None:
        return False
    return p_lat > p_cur


def _normalize_version_str(tag_or_version: str | None) -> str | None:
    if not tag_or_version or not isinstance(tag_or_version, str):
        return None
    cleaned = tag_or_version.strip().lstrip("vV")
    return cleaned or None


def _is_env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _resolve_ttl_seconds(ttl_seconds: int | None) -> int:
    if ttl_seconds is not None:
        return max(0, int(ttl_seconds))
    raw = os.environ.get(UPDATE_CHECK_TTL_ENV, "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return DEFAULT_UPDATE_CHECK_TTL_SECONDS


def resolve_update_cache_path(*, home_dir: Path | None = None) -> Path:
    """Resolve persistent `update_check.json` alongside Stylus user/plugin `config.json`."""
    cfg_path = resolve_user_config_path(for_write=True, home_dir=home_dir)
    return cfg_path.parent / UPDATE_CACHE_FILENAME


def _default_upgrade_command(which_fn: Callable[[str], str | None] = shutil.which) -> str:
    if which_fn("stylus"):
        return "stylus upgrade"
    if which_fn("uvx"):
        return f'uvx --refresh --from "git+{GITHUB_GIT_URL}" stylus upgrade'
    return f'pip install --upgrade --force-reinstall "stylus-asr[mcp] @ git+{GITHUB_GIT_URL}"'


def _resolve_httpx_verify() -> str | bool:
    for env_key in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
        val = os.environ.get(env_key, "").strip()
        if val and Path(val).is_file():
            return val
    return True


def _fetch_latest_github_release(timeout: float) -> dict[str, Any]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": f"stylus-asr/{__version__}",
    }
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    verify = _resolve_httpx_verify()
    with httpx.Client(timeout=timeout, follow_redirects=True, verify=verify) as client:
        resp = client.get(GITHUB_LATEST_RELEASE_API, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("Unexpected non-object GitHub release API payload.")
        return data


def _read_update_cache(cache_path: Path) -> dict[str, Any] | None:
    try:
        if not cache_path.is_file():
            return None
        parsed = json.loads(cache_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _write_update_cache(cache_path: Path, payload: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".update_check.", suffix=".tmp", dir=str(cache_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            os.replace(tmp_name, cache_path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
    except OSError:
        # Read-only or restricted environments must never fail detect-env.
        return


def check_for_update(
    *,
    current_version: str = __version__,
    force: bool = False,
    ttl_seconds: int | None = None,
    timeout: float = DEFAULT_UPDATE_CHECK_TIMEOUT_SECONDS,
    home_dir: Path | None = None,
    fetcher: ReleaseFetcher | None = None,
    now_epoch: float | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> UpdateCheckResult:
    """Check GitHub Releases for a newer Stylus version with 24h local caching.

    Never raises on network, TLS, or filesystem errors so `stylus detect-env` stays fast and offline-safe.
    """
    cache_path = resolve_update_cache_path(home_dir=home_dir)
    upgrade_cmd = _default_upgrade_command(which_fn=which_fn)

    if not force and _is_env_truthy(NO_UPDATE_CHECK_ENV):
        return UpdateCheckResult(
            current_version=current_version,
            upgrade_command=upgrade_cmd,
            source="disabled",
            cache_path=str(cache_path),
        )

    eff_ttl = _resolve_ttl_seconds(ttl_seconds)
    now_ts = float(now_epoch) if now_epoch is not None else time.time()

    if not force and eff_ttl > 0:
        cached = _read_update_cache(cache_path)
        if cached is not None:
            checked_epoch = cached.get("checked_at_epoch")
            latest_ver = _normalize_version_str(cached.get("latest_version"))
            if (
                isinstance(checked_epoch, (int, float))
                and latest_ver is not None
                and (now_ts - float(checked_epoch)) >= 0
                and (now_ts - float(checked_epoch)) < eff_ttl
            ):
                latest_tag = str(cached.get("latest_tag") or f"v{latest_ver}")
                release_url = str(
                    cached.get("release_url") or f"{GITHUB_REPO_URL}/releases/tag/{latest_tag}"
                )
                return UpdateCheckResult(
                    current_version=current_version,
                    latest_version=latest_ver,
                    latest_tag=latest_tag,
                    update_available=is_newer_version(latest_ver, current_version),
                    release_url=release_url,
                    upgrade_command=upgrade_cmd,
                    checked_at=str(cached.get("checked_at") or ""),
                    source="cache",
                    cache_path=str(cache_path),
                )

    do_fetch = fetcher or _fetch_latest_github_release
    try:
        data = do_fetch(timeout)
        raw_tag = str(data.get("tag_name") or "").strip()
        latest_ver = _normalize_version_str(raw_tag)
        if not latest_ver:
            raise ValueError("GitHub latest release payload missing tag_name.")
        latest_tag = raw_tag if raw_tag.lower().startswith("v") else f"v{latest_ver}"
        release_url = str(data.get("html_url") or f"{GITHUB_REPO_URL}/releases/tag/{latest_tag}").strip()
        checked_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _write_update_cache(
            cache_path,
            {
                "latest_version": latest_ver,
                "latest_tag": latest_tag,
                "release_url": release_url,
                "checked_at": checked_iso,
                "checked_at_epoch": now_ts,
            },
        )
        return UpdateCheckResult(
            current_version=current_version,
            latest_version=latest_ver,
            latest_tag=latest_tag,
            update_available=is_newer_version(latest_ver, current_version),
            release_url=release_url,
            upgrade_command=upgrade_cmd,
            checked_at=checked_iso,
            source="network",
            cache_path=str(cache_path),
        )
    except Exception as exc:  # noqa: BLE001 — intentionally never break caller when offline
        return UpdateCheckResult(
            current_version=current_version,
            upgrade_command=upgrade_cmd,
            source="offline_error",
            cache_path=str(cache_path),
            error=f"{type(exc).__name__}: {exc}"[:240],
        )


# ---------------------------------------------------------------------------
# Subprocess & Git Helpers (Cross-Platform + Windows TLS / File-Lock Safe)
# ---------------------------------------------------------------------------


def _default_command_runner(
    argv: list[str],
    cwd: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    if extra_env:
        env.update(extra_env)
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except subprocess.TimeoutExpired:
        return 124, "", f"Command timed out after 180s: {' '.join(argv)}"
    except OSError as exc:
        return 1, "", str(exc)


def _windows_openssl_git_env() -> dict[str, str]:
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.sslBackend",
        "GIT_CONFIG_VALUE_0": "openssl",
        "GIT_TERMINAL_PROMPT": "0",
    }


def _looks_like_tls_error(output: str) -> bool:
    low = output.lower()
    return any(
        tok in low
        for tok in (
            "schannel",
            "x509",
            "ssl certificate",
            "certificate verify failed",
            "unknown authority",
            "unable to get local issuer",
        )
    )


def _looks_like_windows_lock_error(output: str) -> bool:
    low = output.lower()
    return any(
        tok in low
        for tok in (
            "access is denied",
            "being used by another process",
            "permission denied",
            "rename",
        )
    )


def _run_with_tls_fallback(
    argv: list[str],
    *,
    cwd: Path | None,
    runner: CommandRunner,
    is_windows: bool,
) -> tuple[int, str, str]:
    rc, out, err = runner(argv, cwd, None)
    if rc != 0 and is_windows and _looks_like_tls_error(f"{out}\n{err}"):
        rc, out, err = runner(argv, cwd, _windows_openssl_git_env())
    return rc, out, err


def _inspect_git_repo(
    repo_dir: Path,
    *,
    runner: CommandRunner,
    which_fn: Callable[[str], str | None],
) -> tuple[bool, bool, bool]:
    """Return `(is_git_repo, origin_matches_stylus, is_clean)` for `repo_dir`."""
    if not (repo_dir / ".git").exists() or not which_fn("git"):
        return False, False, False

    rc_org, out_org, _ = runner(["git", "-C", str(repo_dir), "remote", "get-url", "origin"], None, None)
    if rc_org != 0:
        return True, False, False
    origin_low = out_org.strip().lower()
    matches_stylus = "misaka16384/stylus" in origin_low

    rc_st, out_st, _ = runner(["git", "-C", str(repo_dir), "status", "--porcelain"], None, None)
    is_clean = rc_st == 0 and not out_st.strip()
    return True, matches_stylus, is_clean


def _format_cmd(argv: list[str]) -> str:
    """Render an argv list into a copy-paste-safe shell command (quotes spaces/brackets)."""
    out: list[str] = []
    for arg in argv:
        if any(ch in arg for ch in (" ", "\t", "[", "]", "@")) and not (
            len(arg) >= 2 and arg[0] == arg[-1] == '"'
        ):
            escaped = arg.replace('"', '\\"')
            out.append(f'"{escaped}"')
        else:
            out.append(arg)
    return " ".join(out)


def _upgrade_git_plugin_dir(
    *,
    target_label: str,
    plugin_dir: Path,
    target_ref: str,
    channel: str,
    dry_run: bool,
    is_windows: bool,
    runner: CommandRunner,
) -> UpgradeStepResult:
    fetch_cmd = ["git", "-C", str(plugin_dir), "fetch", "--tags", "origin"]
    if channel == "stable" and target_ref != "main":
        update_cmd = ["git", "-C", str(plugin_dir), "merge", "--ff-only", target_ref]
    else:
        update_cmd = ["git", "-C", str(plugin_dir), "pull", "--ff-only", "origin", "main"]

    rendered = [_format_cmd(fetch_cmd), _format_cmd(update_cmd)]
    if dry_run:
        return UpgradeStepResult(
            target=target_label,
            kind="native_plugin",
            strategy="git_pull",
            status="dry_run",
            detail=f"Would update clean git plugin checkout at {plugin_dir} in-place (preserves folder & avoids MCP lock).",
            commands=rendered,
            path=str(plugin_dir),
        )

    rc, out, err = _run_with_tls_fallback(fetch_cmd, cwd=None, runner=runner, is_windows=is_windows)
    if rc != 0:
        msg = (err or out).strip()[:280] or f"exit code {rc}"
        return UpgradeStepResult(
            target=target_label,
            kind="native_plugin",
            strategy="git_pull",
            status="failed",
            detail=f"git fetch failed at {plugin_dir}: {msg}",
            commands=rendered,
            path=str(plugin_dir),
        )

    # Check current branch: if detached HEAD, checkout target_ref directly; otherwise ff-only pull main.
    rc_br, out_br, _ = runner(["git", "-C", str(plugin_dir), "rev-parse", "--abbrev-ref", "HEAD"], None, None)
    cur_branch = out_br.strip() if rc_br == 0 else "main"
    if cur_branch == "HEAD":
        checkout_cmd = ["git", "-C", str(plugin_dir), "checkout", "--quiet", target_ref]
        rendered = [_format_cmd(fetch_cmd), _format_cmd(checkout_cmd)]
        rc2, out2, err2 = runner(checkout_cmd, None, None)
    else:
        rc2, out2, err2 = _run_with_tls_fallback(update_cmd, cwd=None, runner=runner, is_windows=is_windows)

    if rc2 != 0:
        msg = (err2 or out2).strip()[:280] or f"exit code {rc2}"
        return UpgradeStepResult(
            target=target_label,
            kind="native_plugin",
            strategy="git_pull",
            status="failed",
            detail=f"In-place git update failed at {plugin_dir}: {msg}",
            commands=rendered,
            path=str(plugin_dir),
        )

    already = "already up to date" in f"{out2}\n{err2}".lower()
    return UpgradeStepResult(
        target=target_label,
        kind="native_plugin",
        strategy="git_pull",
        status="up_to_date" if already else "upgraded",
        detail=(
            f"Plugin checkout at {plugin_dir} is already up to date."
            if already
            else f"Updated plugin checkout in-place at {plugin_dir}."
        ),
        commands=rendered,
        path=str(plugin_dir),
    )


def _upgrade_antigravity_via_cli(
    *,
    plugin_dir: Path,
    dry_run: bool,
    is_windows: bool,
    runner: CommandRunner,
    which_fn: Callable[[str], str | None],
    sleep_fn: Callable[[float], None],
) -> UpgradeStepResult:
    agy_bin = which_fn("agy")
    cmds = [
        ["agy", "plugin", "disable", "stylus"],
        ["agy", "plugin", "uninstall", "stylus"],
        ["agy", "plugin", "install", GITHUB_REPO_URL],
    ]
    rendered = [_format_cmd(c) for c in cmds]
    if not agy_bin:
        return UpgradeStepResult(
            target="plugin:antigravity",
            kind="native_plugin",
            strategy="agy_reinstall",
            status="manual_required",
            detail="`agy` CLI not found on PATH; run the commands manually to refresh the Antigravity plugin.",
            commands=rendered,
            path=str(plugin_dir),
        )
    if dry_run:
        return UpgradeStepResult(
            target="plugin:antigravity",
            kind="native_plugin",
            strategy="agy_reinstall",
            status="dry_run",
            detail="Would disable, uninstall, and reinstall the Antigravity native plugin via `agy`.",
            commands=rendered,
            path=str(plugin_dir),
        )

    # Best-effort disable to let `stylus-mcp` release file locks on Windows.
    runner(cmds[0], None, None)
    if is_windows:
        sleep_fn(2.0)

    # Retry uninstall/install once on transient Windows file-lock or rename errors.
    for idx, argv in enumerate(cmds[1:], start=1):
        attempts = 3 if is_windows else 1
        rc, out, err = 1, "", ""
        for attempt in range(attempts):
            rc, out, err = _run_with_tls_fallback(argv, cwd=None, runner=runner, is_windows=is_windows)
            if rc == 0:
                break
            if is_windows and attempt + 1 < attempts and _looks_like_windows_lock_error(f"{out}\n{err}"):
                sleep_fn(2.0)
                continue
            break
        if rc != 0:
            msg = (err or out).strip()[:280] or f"exit code {rc}"
            return UpgradeStepResult(
                target="plugin:antigravity",
                kind="native_plugin",
                strategy="agy_reinstall",
                status="failed",
                detail=f"Step {idx} ({' '.join(argv)}) failed: {msg}",
                commands=rendered,
                path=str(plugin_dir),
            )

    # Best-effort ensure plugin is enabled after reinstall.
    runner(["agy", "plugin", "enable", "stylus"], None, None)

    return UpgradeStepResult(
        target="plugin:antigravity",
        kind="native_plugin",
        strategy="agy_reinstall",
        status="upgraded",
        detail="Reinstalled Antigravity native plugin cleanly (restart/reload Antigravity if UI metadata lags).",
        commands=rendered,
        path=str(plugin_dir),
    )


def _upgrade_native_plugin(
    agent: str,
    *,
    plugin_path: Path,
    target_ref: str,
    channel: str,
    dry_run: bool,
    is_windows: bool,
    runner: CommandRunner,
    which_fn: Callable[[str], str | None],
    sleep_fn: Callable[[float], None],
) -> UpgradeStepResult:
    target_label = f"plugin:{agent}"
    plugin_dir = plugin_path if plugin_path.is_dir() else plugin_path.parent

    if agent == "antigravity":
        is_git, matches_stylus, is_clean = _inspect_git_repo(plugin_dir, runner=runner, which_fn=which_fn)
        if is_git and matches_stylus:
            if not is_clean:
                return UpgradeStepResult(
                    target=target_label,
                    kind="native_plugin",
                    strategy="git_pull",
                    status="skipped",
                    detail=(
                        f"Plugin git checkout at {plugin_dir} has uncommitted local changes — "
                        "skipped to avoid clobbering local work (commit/stash first, then re-run `stylus upgrade`)."
                    ),
                    path=str(plugin_dir),
                )
            return _upgrade_git_plugin_dir(
                target_label=target_label,
                plugin_dir=plugin_dir,
                target_ref=target_ref,
                channel=channel,
                dry_run=dry_run,
                is_windows=is_windows,
                runner=runner,
            )
        return _upgrade_antigravity_via_cli(
            plugin_dir=plugin_dir,
            dry_run=dry_run,
            is_windows=is_windows,
            runner=runner,
            which_fn=which_fn,
            sleep_fn=sleep_fn,
        )

    if agent == "claude":
        argv = ["claude", "plugin", "update", "stylus@stylus-plugins"]
        rendered = [_format_cmd(argv)]
        if not which_fn("claude"):
            return UpgradeStepResult(
                target=target_label,
                kind="native_plugin",
                strategy="claude_cli",
                status="manual_required",
                detail="`claude` CLI not found on PATH; run the command manually in Claude Code.",
                commands=rendered,
                path=str(plugin_path),
            )
        if dry_run:
            return UpgradeStepResult(
                target=target_label,
                kind="native_plugin",
                strategy="claude_cli",
                status="dry_run",
                detail="Would update Claude Code native plugin via `claude plugin update stylus@stylus-plugins`.",
                commands=rendered,
                path=str(plugin_path),
            )
        rc, out, err = _run_with_tls_fallback(argv, cwd=None, runner=runner, is_windows=is_windows)
        if rc != 0:
            msg = (err or out).strip()[:280] or f"exit code {rc}"
            return UpgradeStepResult(
                target=target_label,
                kind="native_plugin",
                strategy="claude_cli",
                status="failed",
                detail=f"Claude plugin update failed: {msg}",
                commands=rendered,
                path=str(plugin_path),
            )
        return UpgradeStepResult(
            target=target_label,
            kind="native_plugin",
            strategy="claude_cli",
            status="upgraded",
            detail="Updated Claude Code plugin (`stylus@stylus-plugins`).",
            commands=rendered,
            path=str(plugin_path),
        )

    if agent == "gemini":
        argv = ["gemini", "extensions", "update", "stylus"]
        rendered = [_format_cmd(argv)]
        if which_fn("gemini"):
            if dry_run:
                return UpgradeStepResult(
                    target=target_label,
                    kind="native_plugin",
                    strategy="gemini_cli",
                    status="dry_run",
                    detail="Would update Gemini CLI extension via `gemini extensions update stylus`.",
                    commands=rendered,
                    path=str(plugin_dir),
                )
            rc, out, err = _run_with_tls_fallback(argv, cwd=None, runner=runner, is_windows=is_windows)
            if rc == 0:
                return UpgradeStepResult(
                    target=target_label,
                    kind="native_plugin",
                    strategy="gemini_cli",
                    status="upgraded",
                    detail="Updated Gemini CLI extension (`stylus`).",
                    commands=rendered,
                    path=str(plugin_dir),
                )
            msg = (err or out).strip()[:280] or f"exit code {rc}"
            return UpgradeStepResult(
                target=target_label,
                kind="native_plugin",
                strategy="gemini_cli",
                status="failed",
                detail=f"Gemini CLI extension update failed: {msg}",
                commands=rendered,
                path=str(plugin_dir),
            )
        is_git, matches_stylus, is_clean = _inspect_git_repo(plugin_dir, runner=runner, which_fn=which_fn)
        if is_git and matches_stylus and is_clean:
            return _upgrade_git_plugin_dir(
                target_label=target_label,
                plugin_dir=plugin_dir,
                target_ref=target_ref,
                channel=channel,
                dry_run=dry_run,
                is_windows=is_windows,
                runner=runner,
            )
        return UpgradeStepResult(
            target=target_label,
            kind="native_plugin",
            strategy="gemini_cli",
            status="manual_required",
            detail="`gemini` CLI not found on PATH; run `gemini extensions update stylus` manually.",
            commands=rendered,
            path=str(plugin_dir),
        )

    if agent == "codex":
        is_git, matches_stylus, is_clean = _inspect_git_repo(plugin_dir, runner=runner, which_fn=which_fn)
        if is_git and matches_stylus:
            if not is_clean:
                return UpgradeStepResult(
                    target=target_label,
                    kind="native_plugin",
                    strategy="git_pull",
                    status="skipped",
                    detail=f"Codex plugin git checkout at {plugin_dir} has uncommitted local changes — skipped.",
                    path=str(plugin_dir),
                )
            return _upgrade_git_plugin_dir(
                target_label=target_label,
                plugin_dir=plugin_dir,
                target_ref=target_ref,
                channel=channel,
                dry_run=dry_run,
                is_windows=is_windows,
                runner=runner,
            )
        manual_cmds = ["codex plugin marketplace add Misaka16384/stylus"]
        return UpgradeStepResult(
            target=target_label,
            kind="native_plugin",
            strategy="codex_hint",
            status="manual_required",
            detail="Refresh the Codex plugin from the `Misaka16384/stylus` marketplace (or reinstall via Codex CLI).",
            commands=manual_cmds,
            path=str(plugin_dir),
        )

    return UpgradeStepResult(
        target=target_label,
        kind="native_plugin",
        strategy="unknown",
        status="skipped",
        detail=f"No native plugin upgrader defined for '{agent}'.",
        path=str(plugin_path),
    )


def _upgrade_python_cli_and_cache(
    *,
    target_ref: str,
    dry_run: bool,
    is_windows: bool,
    runner: CommandRunner,
    which_fn: Callable[[str], str | None],
) -> list[UpgradeStepResult]:
    results: list[UpgradeStepResult] = []
    uv_bin = which_fn("uv")
    uvx_bin = which_fn("uvx")
    pep508_pinned = f"stylus-asr[mcp] @ git+{GITHUB_GIT_URL}@{target_ref}"
    pep508_main = f"stylus-asr[mcp] @ git+{GITHUB_GIT_URL}"

    if uv_bin:
        tool_cmd = ["uv", "tool", "install", "--reinstall", "--force", "--refresh", pep508_pinned]
        rendered = [_format_cmd(tool_cmd)]
        if dry_run:
            results.append(
                UpgradeStepResult(
                    target="cli:uv_tool",
                    kind="cli",
                    strategy="uv_tool_install",
                    status="dry_run",
                    detail=f"Would reinstall global Stylus CLI & MCP tool via `uv tool` at ref `{target_ref}`.",
                    commands=rendered,
                )
            )
        else:
            rc, out, err = _run_with_tls_fallback(tool_cmd, cwd=None, runner=runner, is_windows=is_windows)
            if rc != 0:
                msg = (err or out).strip()[:280] or f"exit code {rc}"
                results.append(
                    UpgradeStepResult(
                        target="cli:uv_tool",
                        kind="cli",
                        strategy="uv_tool_install",
                        status="failed",
                        detail=f"`uv tool install` failed: {msg}",
                        commands=rendered,
                    )
                )
            else:
                results.append(
                    UpgradeStepResult(
                        target="cli:uv_tool",
                        kind="cli",
                        strategy="uv_tool_install",
                        status="upgraded",
                        detail=f"Upgraded global `stylus` / `stylus-mcp` via `uv tool` to `{target_ref}`.",
                        commands=rendered,
                    )
                )
    else:
        pip_cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall", pep508_pinned]
        results.append(
            UpgradeStepResult(
                target="cli:pip",
                kind="cli",
                strategy="pip_hint",
                status="manual_required",
                detail="`uv` not found on PATH; run the pip command to upgrade the active Python environment.",
                commands=[_format_cmd(pip_cmd)],
            )
        )

    if uvx_bin:
        # Refresh the unpinned `git+...stylus.git` uvx spec used by .mcp.json / mcp.json across Claude/Cursor/Codex.
        uvx_cmd = ["uvx", "--refresh", "--from", pep508_main, "stylus", "--version"]
        rendered_uvx = [_format_cmd(uvx_cmd)]
        if dry_run:
            results.append(
                UpgradeStepResult(
                    target="cache:uvx",
                    kind="cache",
                    strategy="uvx_refresh",
                    status="dry_run",
                    detail="Would refresh `uvx` cache so `.mcp.json` / `mcp.json` MCP launchers pick up the latest version.",
                    commands=rendered_uvx,
                )
            )
        else:
            rc, out, err = _run_with_tls_fallback(uvx_cmd, cwd=None, runner=runner, is_windows=is_windows)
            if rc != 0:
                msg = (err or out).strip()[:280] or f"exit code {rc}"
                results.append(
                    UpgradeStepResult(
                        target="cache:uvx",
                        kind="cache",
                        strategy="uvx_refresh",
                        status="failed",
                        detail=f"`uvx --refresh` warm-up failed: {msg}",
                        commands=rendered_uvx,
                    )
                )
            else:
                ver_line = (out or "").strip().splitlines()[0] if (out or "").strip() else target_ref
                results.append(
                    UpgradeStepResult(
                        target="cache:uvx",
                        kind="cache",
                        strategy="uvx_refresh",
                        status="upgraded",
                        detail=f"Refreshed `uvx` cache ({ver_line}).",
                        commands=rendered_uvx,
                    )
                )

    return results


def _discover_loose_skill_agents(
    *,
    requested_agents: list[str] | None,
    managed_native_agents: set[str],
    scope: str,
    home_dir: Path,
    workspace: Path,
) -> list[str]:
    candidates = requested_agents if requested_agents is not None else list(CONCRETE_AGENTS)
    found: list[str] = []
    for agent in candidates:
        if agent in managed_native_agents:
            continue
        target = skill_target_path(agent, scope, home_dir=home_dir, workspace=workspace)
        if target.is_file() and agent not in found:
            found.append(agent)
    return found


def run_upgrade(
    *,
    channel: str = "stable",
    agent: str = "auto",
    scope: str = "user",
    workspace: Path | str = ".",
    check_only: bool = False,
    dry_run: bool = False,
    force: bool = False,
    skip_cli: bool = False,
    skip_plugins: bool = False,
    current_version: str = __version__,
    home_dir: Path | None = None,
    platform_os: str | None = None,
    fetcher: ReleaseFetcher | None = None,
    runner: CommandRunner | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> UpgradeReport:
    """Check for Stylus updates and upgrade detected CLI, native plugins, and loose skills safely."""
    chan = channel.strip().lower()
    if chan not in VALID_UPGRADE_CHANNELS:
        raise ValueError(f"Invalid --channel '{channel}'. Expected one of: {', '.join(VALID_UPGRADE_CHANNELS)}.")
    scope_norm = scope.strip().lower()
    if scope_norm not in VALID_SCOPES:
        raise ValueError(f"Invalid --scope '{scope}'. Expected one of: {', '.join(VALID_SCOPES)}.")

    agent_spec = agent.strip().lower()
    explicit_agents: list[str] | None = None
    if agent_spec == "none":
        skip_plugins = True
    elif agent_spec != "auto":
        tokens = [t.strip().lower() for t in agent_spec.split(",") if t.strip()]
        allowed = set(VALID_AGENTS) | {"gemini"}
        bad = [t for t in tokens if t not in allowed]
        if not tokens or bad:
            raise ValueError(f"Invalid --agent '{agent}'. Unsupported: {', '.join(bad) or repr(agent)}.")
        explicit_agents = []
        for tok in tokens:
            if tok == "gemini":
                if "gemini" not in explicit_agents:
                    explicit_agents.append("gemini")
            else:
                _, expanded = parse_agent_selection(
                    tok,
                    home_dir=home_dir,
                    workspace=Path(workspace),
                    scope=scope_norm,
                )
                for a in expanded:
                    if a not in explicit_agents:
                        explicit_agents.append(a)

    home = (home_dir or Path.home()).expanduser()
    ws = Path(workspace).expanduser().resolve()
    eff_os = (platform_os or platform.system()).strip() or "unknown"
    is_windows = eff_os.lower() == "windows"
    eff_runner = runner or _default_command_runner

    preserved_note = (
        "Local Comet-4.1 / Gemma-4 GGUF weights and calibrated config.json are untouched "
        "(Comet 4.1 weights are hosted on the v5.5.0 archive; run `stylus download-models` if upgrading from Comet 4.0)."
    )

    # Always force-check GitHub Releases when running `stylus upgrade`
    upd = check_for_update(
        current_version=current_version,
        force=True,
        home_dir=home,
        fetcher=fetcher,
        which_fn=which_fn,
    )

    if chan == "main":
        target_ref = "main"
        target_ver = upd.latest_version or current_version
    else:
        target_ver = upd.latest_version
        target_ref = upd.latest_tag or "main"

    notes: list[str] = []
    if upd.source == "offline_error":
        notes.append(f"Could not reach GitHub Releases API ({upd.error}).")

    if check_only:
        ok = upd.source != "offline_error"
        return UpgradeReport(
            current_version=current_version,
            target_version=upd.latest_version,
            target_ref=target_ref,
            channel=chan,
            platform_os=eff_os,
            update_available=upd.update_available,
            dry_run=dry_run,
            check_only=True,
            release_url=upd.release_url,
            preserved_assets_note=preserved_note,
            steps=[],
            notes=notes,
            ok=ok,
        )

    if chan == "stable" and upd.source == "offline_error":
        return UpgradeReport(
            current_version=current_version,
            target_version=None,
            target_ref="main",
            channel=chan,
            platform_os=eff_os,
            update_available=False,
            dry_run=dry_run,
            check_only=False,
            release_url=None,
            preserved_assets_note=preserved_note,
            steps=[],
            notes=notes + ["Pass `--channel main` or check network/proxy settings to upgrade."],
            ok=False,
        )

    if chan == "stable" and not upd.update_available and not force:
        notes.append(
            f"Stylus {current_version} is already up to date with latest release {upd.latest_tag or current_version}. "
            "Pass `--force` to reinstall/re-sync anyway."
        )
        return UpgradeReport(
            current_version=current_version,
            target_version=upd.latest_version,
            target_ref=target_ref,
            channel=chan,
            platform_os=eff_os,
            update_available=False,
            dry_run=dry_run,
            check_only=False,
            release_url=upd.release_url,
            preserved_assets_note=preserved_note,
            steps=[],
            notes=notes,
            ok=True,
        )

    steps: list[UpgradeStepResult] = []

    # 1. Upgrade global CLI & refresh uvx cache
    if not skip_cli:
        steps.extend(
            _upgrade_python_cli_and_cache(
                target_ref=target_ref,
                dry_run=dry_run,
                is_windows=is_windows,
                runner=eff_runner,
                which_fn=which_fn,
            )
        )

    # 2. Upgrade detected native plugins & loose skill installations
    if not skip_plugins:
        native_candidates = (
            [a for a in explicit_agents if a in NATIVE_PLUGIN_AGENTS]
            if explicit_agents is not None
            else list(NATIVE_PLUGIN_AGENTS)
        )
        managed_native: set[str] = set()
        for nat_agent in native_candidates:
            nat_path = detect_native_plugin_install(
                nat_agent,
                home_dir=home,
                workspace=ws,
                scope=scope_norm,
            )
            if nat_path is None:
                continue
            managed_native.add(nat_agent)
            steps.append(
                _upgrade_native_plugin(
                    nat_agent,
                    plugin_path=nat_path,
                    target_ref=target_ref,
                    channel=chan,
                    dry_run=dry_run,
                    is_windows=is_windows,
                    runner=eff_runner,
                    which_fn=which_fn,
                    sleep_fn=sleep_fn,
                )
            )

        loose_candidates = (
            [a for a in explicit_agents if a in CONCRETE_AGENTS]
            if explicit_agents is not None
            else None
        )
        loose_agents = _discover_loose_skill_agents(
            requested_agents=loose_candidates,
            managed_native_agents=managed_native,
            scope=scope_norm,
            home_dir=home,
            workspace=ws,
        )
        if loose_agents:
            agent_csv = ",".join(loose_agents)
            # Prefer running the newly installed `stylus` CLI if CLI was upgraded so freshly packaged
            # SKILL.md & references/*.md are copied; fall back to in-process installer on dry-run or skip_cli.
            ran_via_cli = False
            if not dry_run and not skip_cli and which_fn("stylus"):
                refresh_cmd = [
                    "stylus",
                    "install-agent",
                    "--agent",
                    agent_csv,
                    "--scope",
                    scope_norm,
                    "--workspace",
                    str(ws),
                    "--no-mcp",
                ]
                rc_ref, out_ref, err_ref = eff_runner(refresh_cmd, None, None)
                ran_via_cli = True
                if rc_ref == 0:
                    steps.append(
                        UpgradeStepResult(
                            target=f"skill:{agent_csv}",
                            kind="loose_skill",
                            strategy="install_agent_refresh",
                            status="upgraded",
                            detail=f"Refreshed SKILL.md and references/*.md for loose agent(s): {agent_csv}.",
                            commands=[_format_cmd(refresh_cmd)],
                        )
                    )
                else:
                    msg = (err_ref or out_ref).strip()[:280] or f"exit code {rc_ref}"
                    steps.append(
                        UpgradeStepResult(
                            target=f"skill:{agent_csv}",
                            kind="loose_skill",
                            strategy="install_agent_refresh",
                            status="failed",
                            detail=f"Refreshing loose skills ({agent_csv}) failed: {msg}",
                            commands=[_format_cmd(refresh_cmd)],
                        )
                    )
            if not ran_via_cli:
                inst_report = install_agent_integrations(
                    agent=agent_csv,
                    scope=scope_norm,
                    workspace=ws,
                    with_mcp=False,
                    dry_run=dry_run,
                    home_dir=home,
                )
                steps.append(
                    UpgradeStepResult(
                        target=f"skill:{agent_csv}",
                        kind="loose_skill",
                        strategy="install_agent_refresh",
                        status="dry_run" if dry_run else "upgraded",
                        detail=(
                            f"Would refresh SKILL.md and references/*.md for loose agent(s): {agent_csv} "
                            "(existing MCP configs preserved)."
                            if dry_run
                            else f"Refreshed {len(inst_report.targets)} loose skill target(s): {agent_csv}."
                        ),
                    )
                )

    if any(s.status == "upgraded" for s in steps):
        notes.append(
            "If an agent session is currently running `stylus-mcp`, open a new turn or restart the MCP server "
            "to load the updated version."
        )

    all_ok = all(s.status != "failed" for s in steps)
    return UpgradeReport(
        current_version=current_version,
        target_version=target_ver,
        target_ref=target_ref,
        channel=chan,
        platform_os=eff_os,
        update_available=upd.update_available,
        dry_run=dry_run,
        check_only=False,
        release_url=upd.release_url,
        preserved_assets_note=preserved_note,
        steps=steps,
        notes=notes,
        ok=all_ok,
    )


def format_upgrade_report_human(report: UpgradeReport) -> str:
    """Format `UpgradeReport` concisely for terminal users."""
    lines: list[str] = []
    header_mode = (
        "check only"
        if report.check_only
        else ("dry run" if report.dry_run else ("ok" if report.ok else "completed with errors"))
    )
    lines.append(f"Stylus upgrade ({header_mode}, platform={report.platform_os}, channel={report.channel})")
    lines.append(
        f"  current: {report.current_version} | target: {report.target_version or report.target_ref} "
        f"| update_available: {report.update_available}"
    )
    if report.release_url:
        lines.append(f"  release: {report.release_url}")
    lines.append(f"  assets:  {report.preserved_assets_note}")

    if report.steps:
        lines.append("Steps:")
        for step in report.steps:
            lines.append(f"  - [{step.status}] {step.target} ({step.strategy}): {step.detail}")
            if step.status in ("dry_run", "manual_required", "failed") and step.commands:
                for cmd in step.commands:
                    lines.append(f"      $ {cmd}")

    if report.notes:
        lines.append("Notes:")
        for note in report.notes:
            lines.append(f"  - {note}")

    return "\n".join(lines)
