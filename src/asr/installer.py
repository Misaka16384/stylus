"""Cross-platform universal agent skill & MCP installer for Stylus (`stylus install-agent`).

Installs the canonical Stylus `SKILL.md` (resolved from git checkout or wheel-packaged
`asr/_data/SKILL.md`) and optionally merges `mcpServers.stylus` non-destructively into
the target agent's MCP JSON configuration across Windows, macOS, and Linux.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_PACKAGE_DIR = Path(__file__).resolve().parent
_PACKAGED_SKILL_PATH = _PACKAGE_DIR / "_data" / "SKILL.md"
_REPO_SKILL_PATH = (
    Path(__file__).resolve().parents[2] / "skills" / "stylus" / "SKILL.md"
    if len(Path(__file__).resolve().parents) >= 3
    else _PACKAGED_SKILL_PATH
)
_PACKAGED_SETUP_SKILL_PATH = _PACKAGE_DIR / "_data" / "SKILL_SETUP.md"
_REPO_SETUP_SKILL_PATH = (
    Path(__file__).resolve().parents[2] / "skills" / "stylus-setup" / "SKILL.md"
    if len(Path(__file__).resolve().parents) >= 3
    else _PACKAGED_SETUP_SKILL_PATH
)

CONCRETE_AGENTS: tuple[str, ...] = (
    "claude",
    "antigravity",
    "codex",
    "cursor",
    "copilot",
    "windsurf",
    "opencode",
    "generic",
)
VALID_AGENTS: tuple[str, ...] = ("auto", "all", *CONCRETE_AGENTS)
VALID_SCOPES: tuple[str, ...] = ("user", "project")

DEFAULT_MCP_SERVER_NAME = "stylus"
DEFAULT_MCP_SERVER_ENTRY: dict[str, Any] = {
    "command": "uvx",
    "args": [
        "--from",
        "stylus-asr[mcp] @ git+https://github.com/Misaka16384/stylus.git",
        "stylus-mcp",
    ],
}

NATIVE_PLUGIN_HINTS: dict[str, str] = {
    "antigravity": "agy plugin install https://github.com/Misaka16384/stylus",
    "claude": "claude plugin marketplace add Misaka16384/stylus && claude plugin install stylus@stylus-plugins",
    "codex": "codex plugin marketplace add Misaka16384/stylus",
    "gemini": "gemini extensions install https://github.com/Misaka16384/stylus",
}


@dataclass
class AgentInstallAction:
    agent: str
    scope: str
    skill_path: str
    skill_status: str  # "installed" | "updated" | "unchanged" | "dry_run"
    mcp_path: str | None = None
    mcp_status: str | None = None  # "created" | "merged" | "unchanged" | "dry_run" | None
    extra_skill_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentInstallReport:
    requested_agents: list[str]
    resolved_agents: list[str]
    scope: str
    workspace: str
    source_skill: str
    with_mcp: bool
    dry_run: bool
    actions: list[AgentInstallAction] = field(default_factory=list)
    native_plugin_hints: dict[str, str] = field(default_factory=lambda: dict(NATIVE_PLUGIN_HINTS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_agents": self.requested_agents,
            "resolved_agents": self.resolved_agents,
            "scope": self.scope,
            "workspace": self.workspace,
            "source_skill": self.source_skill,
            "with_mcp": self.with_mcp,
            "dry_run": self.dry_run,
            "actions": [a.to_dict() for a in self.actions],
            "native_plugin_hints": self.native_plugin_hints,
        }


def resolve_packaged_skill_path() -> Path:
    """Resolve canonical Stylus `SKILL.md` (git checkout first, then wheel-packaged `_data/SKILL.md`)."""
    if _REPO_SKILL_PATH.is_file():
        return _REPO_SKILL_PATH
    if _PACKAGED_SKILL_PATH.is_file():
        return _PACKAGED_SKILL_PATH
    raise FileNotFoundError(
        "Stylus SKILL.md not found in repository or wheel data "
        f"({_REPO_SKILL_PATH}, {_PACKAGED_SKILL_PATH})."
    )


def resolve_packaged_setup_skill_path() -> Path | None:
    """Resolve companion `stylus-setup/SKILL.md` (git checkout first, then wheel `_data/SKILL_SETUP.md`), or `None` if absent."""
    if _REPO_SETUP_SKILL_PATH.is_file():
        return _REPO_SETUP_SKILL_PATH
    if _PACKAGED_SETUP_SKILL_PATH.is_file():
        return _PACKAGED_SETUP_SKILL_PATH
    return None


def skill_target_path(agent: str, scope: str, *, home_dir: Path, workspace: Path) -> Path:
    """Return the standard `SKILL.md` install path for `(agent, scope)`."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"Invalid scope '{scope}'. Expected one of: {', '.join(VALID_SCOPES)}.")

    if scope == "user":
        mapping = {
            "claude": home_dir / ".claude" / "skills" / "stylus" / "SKILL.md",
            "antigravity": home_dir / ".gemini" / "config" / "skills" / "stylus" / "SKILL.md",
            "codex": home_dir / ".agents" / "skills" / "stylus" / "SKILL.md",
            "cursor": home_dir / ".cursor" / "skills" / "stylus" / "SKILL.md",
            "copilot": home_dir / ".copilot" / "skills" / "stylus" / "SKILL.md",
            "windsurf": home_dir / ".codeium" / "windsurf" / "skills" / "stylus" / "SKILL.md",
            "opencode": home_dir / ".config" / "opencode" / "skills" / "stylus" / "SKILL.md",
            "generic": home_dir / ".agents" / "skills" / "stylus" / "SKILL.md",
        }
    else:
        mapping = {
            "claude": workspace / ".claude" / "skills" / "stylus" / "SKILL.md",
            "antigravity": workspace / ".agents" / "skills" / "stylus" / "SKILL.md",
            "codex": workspace / ".agents" / "skills" / "stylus" / "SKILL.md",
            "cursor": workspace / ".cursor" / "skills" / "stylus" / "SKILL.md",
            "copilot": workspace / ".github" / "skills" / "stylus" / "SKILL.md",
            "windsurf": workspace / ".windsurf" / "skills" / "stylus" / "SKILL.md",
            "opencode": workspace / ".opencode" / "skills" / "stylus" / "SKILL.md",
            "generic": workspace / ".agents" / "skills" / "stylus" / "SKILL.md",
        }

    if agent not in mapping:
        raise ValueError(
            f"Unsupported agent '{agent}'. Expected one of: {', '.join(VALID_AGENTS)}."
        )
    return mapping[agent]


def mcp_target_path(agent: str, scope: str, *, home_dir: Path, workspace: Path) -> Path:
    """Return the standard MCP JSON config path for `(agent, scope)`."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"Invalid scope '{scope}'. Expected one of: {', '.join(VALID_SCOPES)}.")

    if scope == "user":
        mapping = {
            "claude": home_dir / ".claude.json",
            "antigravity": home_dir / ".gemini" / "antigravity" / "mcp_config.json",
            "codex": home_dir / ".codex" / "mcp.json",
            "cursor": home_dir / ".cursor" / "mcp.json",
            "copilot": home_dir / ".copilot" / "mcp-config.json",
            "windsurf": home_dir / ".codeium" / "windsurf" / "mcp_config.json",
            "opencode": home_dir / ".config" / "opencode" / "mcp.json",
            "generic": home_dir / ".agents" / "mcp.json",
        }
    else:
        mapping = {
            "claude": workspace / ".mcp.json",
            "antigravity": workspace / "mcp_config.json",
            "codex": workspace / ".mcp.json",
            "cursor": workspace / ".cursor" / "mcp.json",
            "copilot": workspace / ".mcp.json",
            "windsurf": workspace / ".mcp.json",
            "opencode": workspace / ".mcp.json",
            "generic": workspace / ".mcp.json",
        }

    if agent not in mapping:
        raise ValueError(
            f"Unsupported agent '{agent}'. Expected one of: {', '.join(VALID_AGENTS)}."
        )
    return mapping[agent]


def detect_installed_agents(
    *,
    home_dir: Path | None = None,
    workspace: Path | None = None,
    scope: str = "user",
) -> list[str]:
    """Detect installed agent config directories under `home_dir` (and `workspace` when project-scoped).

    Falls back cleanly to `["generic"]` (Open Agent Skills standard) if no agent directory is found.
    """
    home = (home_dir or Path.home()).expanduser()
    ws = (workspace or Path(".")).resolve()

    checks: list[tuple[str, list[Path]]] = [
        ("claude", [home / ".claude"]),
        ("antigravity", [home / ".gemini"]),
        ("codex", [home / ".codex", home / ".agents"]),
        ("cursor", [home / ".cursor"]),
        ("copilot", [home / ".copilot"]),
        ("windsurf", [home / ".codeium" / "windsurf"]),
        ("opencode", [home / ".config" / "opencode"]),
    ]
    if scope == "project":
        project_extras: dict[str, list[Path]] = {
            "claude": [ws / ".claude"],
            "antigravity": [ws / ".antigravity-plugin", ws / "mcp_config.json"],
            "codex": [ws / ".agents"],
            "cursor": [ws / ".cursor"],
            "copilot": [ws / ".github" / "skills", ws / ".github" / "copilot-instructions.md"],
            "windsurf": [ws / ".windsurf"],
            "opencode": [ws / ".opencode"],
        }
        checks = [(name, paths + project_extras.get(name, [])) for name, paths in checks]

    detected = [name for name, paths in checks if any(p.exists() for p in paths)]
    return detected or ["generic"]


def parse_agent_selection(
    agent_spec: str,
    *,
    home_dir: Path | None = None,
    workspace: Path | None = None,
    scope: str = "user",
) -> tuple[list[str], list[str]]:
    """Parse a single or comma-separated `--agent` spec into `(requested, resolved_concrete)`."""
    tokens = [tok.strip().lower() for tok in agent_spec.split(",") if tok.strip()]
    if not tokens:
        raise ValueError(
            f"Empty --agent value. Expected one or more of: {', '.join(VALID_AGENTS)}."
        )

    invalid = [tok for tok in tokens if tok not in VALID_AGENTS]
    if invalid:
        raise ValueError(
            f"Unsupported agent(s): {', '.join(invalid)}. "
            f"Expected one or more of: {', '.join(VALID_AGENTS)}."
        )

    resolved: list[str] = []
    for tok in tokens:
        if tok == "all":
            expanded = list(CONCRETE_AGENTS)
        elif tok == "auto":
            expanded = detect_installed_agents(home_dir=home_dir, workspace=workspace, scope=scope)
        else:
            expanded = [tok]
        for name in expanded:
            if name not in resolved:
                resolved.append(name)

    return tokens, resolved


def _install_skill_file(target: Path, content: str, *, dry_run: bool) -> str:
    if target.is_file():
        existing = target.read_text(encoding="utf-8")
        if existing == content:
            return "dry_run" if dry_run else "unchanged"
        if dry_run:
            return "dry_run"
        target.write_text(content, encoding="utf-8", newline="\n")
        return "updated"

    if dry_run:
        return "dry_run"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    return "installed"


def _merge_mcp_config(
    target: Path,
    *,
    server_name: str = DEFAULT_MCP_SERVER_NAME,
    server_entry: dict[str, Any] = DEFAULT_MCP_SERVER_ENTRY,
    dry_run: bool,
) -> str:
    """Non-destructively merge `mcpServers.<server_name>` into `target` JSON, preserving all other keys."""
    existed = target.is_file()
    if existed:
        raw = target.read_text(encoding="utf-8")
        try:
            data = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"Existing MCP config is not valid JSON ({target}): {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Existing MCP config root must be a JSON object ({target}).")
    else:
        data = {}

    servers = data.get("mcpServers")
    if servers is None:
        servers = {}
        data["mcpServers"] = servers
    elif not isinstance(servers, dict):
        raise ValueError(
            f"Existing MCP config field 'mcpServers' must be a JSON object ({target})."
        )

    desired = copy.deepcopy(server_entry)
    if existed and servers.get(server_name) == desired:
        return "dry_run" if dry_run else "unchanged"

    if dry_run:
        return "dry_run"

    servers[server_name] = desired
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return "merged" if existed else "created"


def install_agent_integrations(
    *,
    agent: str = "auto",
    scope: str = "user",
    workspace: Path | str = ".",
    with_mcp: bool = False,
    dry_run: bool = False,
    home_dir: Path | None = None,
    skill_source: Path | None = None,
    setup_skill_source: Path | None = None,
) -> AgentInstallReport:
    """Install Stylus `SKILL.md` (plus companion `stylus-setup/SKILL.md` when available) and optional MCP config."""
    scope_norm = scope.strip().lower()
    if scope_norm not in VALID_SCOPES:
        raise ValueError(f"Invalid --scope '{scope}'. Expected one of: {', '.join(VALID_SCOPES)}.")

    home = (home_dir or Path.home()).expanduser()
    ws = Path(workspace).resolve()
    requested, resolved = parse_agent_selection(agent, home_dir=home, workspace=ws, scope=scope_norm)

    src_skill = skill_source or resolve_packaged_skill_path()
    if not src_skill.is_file():
        raise FileNotFoundError(f"Source SKILL.md not found: {src_skill}")
    skill_content = src_skill.read_text(encoding="utf-8")

    src_setup_skill = (
        setup_skill_source
        if setup_skill_source is not None
        else resolve_packaged_setup_skill_path()
    )
    setup_skill_content = (
        src_setup_skill.read_text(encoding="utf-8")
        if src_setup_skill is not None and src_setup_skill.is_file()
        else None
    )

    actions: list[AgentInstallAction] = []
    for agent_name in resolved:
        s_target = skill_target_path(agent_name, scope_norm, home_dir=home, workspace=ws)
        s_status = _install_skill_file(s_target, skill_content, dry_run=dry_run)

        extra_skills: list[str] = []
        if setup_skill_content is not None:
            setup_target = s_target.parent.parent / "stylus-setup" / "SKILL.md"
            _install_skill_file(setup_target, setup_skill_content, dry_run=dry_run)
            extra_skills.append(str(setup_target))

        m_target: Path | None = None
        m_status: str | None = None
        if with_mcp:
            m_target = mcp_target_path(agent_name, scope_norm, home_dir=home, workspace=ws)
            m_status = _merge_mcp_config(m_target, dry_run=dry_run)

        actions.append(
            AgentInstallAction(
                agent=agent_name,
                scope=scope_norm,
                skill_path=str(s_target),
                skill_status=s_status,
                mcp_path=str(m_target) if m_target is not None else None,
                mcp_status=m_status,
                extra_skill_paths=extra_skills,
            )
        )

    return AgentInstallReport(
        requested_agents=requested,
        resolved_agents=resolved,
        scope=scope_norm,
        workspace=str(ws),
        source_skill=str(src_skill),
        with_mcp=with_mcp,
        dry_run=dry_run,
        actions=actions,
    )


def format_install_report_human(report: AgentInstallReport) -> str:
    """Format `AgentInstallReport` cleanly for interactive CLI users (`--no-json`)."""
    lines: list[str] = []
    mode_tag = "DRY RUN — " if report.dry_run else ""
    lines.append(
        f"{mode_tag}Stylus agent installer "
        f"(scope={report.scope}, agents={', '.join(report.resolved_agents)})"
    )
    lines.append(f"source skill: {report.source_skill}")
    for act in report.actions:
        lines.append(f"  [{act.agent}] skill ({act.skill_status}): {act.skill_path}")
        for extra in act.extra_skill_paths:
            lines.append(f"  [{act.agent}] setup ({act.skill_status}): {extra}")
        if act.mcp_path is not None:
            lines.append(f"  [{act.agent}] mcp   ({act.mcp_status}): {act.mcp_path}")
    lines.append("\nNative 1-command plugin installs:")
    lines.append(f"  - Google Antigravity: {report.native_plugin_hints['antigravity']}")
    lines.append(f"  - Claude Code:        {report.native_plugin_hints['claude']}")
    lines.append(f"  - OpenAI Codex:       {report.native_plugin_hints['codex']}")
    lines.append(f"  - Gemini CLI:         {report.native_plugin_hints['gemini']}")
    return "\n".join(lines)
