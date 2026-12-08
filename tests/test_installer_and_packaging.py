"""Unit tests for wheel-safe config/skill resolution, `asr.installer`, and `stylus install-agent`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from asr import config as asr_config
from asr import installer as asr_installer
from asr.cli import app
from asr.config import load_config, resolve_default_config_path
from asr.env import _detect_hardware_backend_hint
from asr.installer import (
    CONCRETE_AGENTS,
    DEFAULT_MCP_SERVER_ENTRY,
    detect_installed_agents,
    install_agent_integrations,
    mcp_target_path,
    resolve_packaged_skill_path,
    skill_target_path,
)

runner = CliRunner()


# ---------------------------------------------------------------------------
# Wheel-Safe Config & Skill Resolution
# ---------------------------------------------------------------------------


def test_resolve_default_config_path_env_overrides_and_wheel_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STYLUS_CONFIG", raising=False)
    monkeypatch.delenv("ASR_CONFIG", raising=False)

    # 1. Inside git checkout -> resolves configs/styles.yaml
    repo_cfg = resolve_default_config_path()
    assert repo_cfg.is_file()
    assert repo_cfg.name == "styles.yaml"

    # 2. ASR_CONFIG overrides repo path
    asr_cfg = tmp_path / "asr_custom.yaml"
    asr_cfg.write_text(repo_cfg.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("ASR_CONFIG", str(asr_cfg))
    assert resolve_default_config_path() == asr_cfg

    # 3. STYLUS_CONFIG takes precedence over ASR_CONFIG
    stylus_cfg = tmp_path / "stylus_custom.yaml"
    stylus_cfg.write_text(repo_cfg.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("STYLUS_CONFIG", str(stylus_cfg))
    assert resolve_default_config_path() == stylus_cfg

    # 4. Simulated wheel install outside git checkout -> falls back to packaged _data/styles.yaml
    monkeypatch.setenv("STYLUS_CONFIG", "   ")
    monkeypatch.delenv("ASR_CONFIG", raising=False)
    fake_packaged = tmp_path / "site-packages" / "asr" / "_data" / "styles.yaml"
    fake_packaged.parent.mkdir(parents=True)
    fake_packaged.write_text(repo_cfg.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(asr_config, "_REPO_CONFIG_PATH", tmp_path / "missing" / "styles.yaml")
    monkeypatch.setattr(asr_config, "_PACKAGED_CONFIG_PATH", fake_packaged)

    resolved = resolve_default_config_path()
    assert resolved == fake_packaged
    loaded = load_config()
    assert "prl" in loaded.styles and "prb_prx" in loaded.styles
    assert loaded.styles["prl"].lora_path == "models/loras/comet-3.7-L-12B-f16.gguf"
    assert loaded.styles["prb_prx"].lora_path == "models/loras/comet-3.6-B-12B-f16.gguf"


def test_resolve_packaged_skill_path_repo_and_wheel_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_skill = resolve_packaged_skill_path()
    assert repo_skill.is_file()
    assert repo_skill.name == "SKILL.md"

    fake_packaged_skill = tmp_path / "site-packages" / "asr" / "_data" / "SKILL.md"
    fake_packaged_skill.parent.mkdir(parents=True)
    fake_packaged_skill.write_text("---\nname: stylus\n---\n# Stylus\n", encoding="utf-8")

    monkeypatch.setattr(asr_installer, "_REPO_SKILL_PATH", tmp_path / "no_repo" / "SKILL.md")
    monkeypatch.setattr(asr_installer, "_PACKAGED_SKILL_PATH", fake_packaged_skill)

    assert resolve_packaged_skill_path() == fake_packaged_skill

    # Missing in both locations raises FileNotFoundError
    monkeypatch.setattr(asr_installer, "_PACKAGED_SKILL_PATH", tmp_path / "also_missing" / "SKILL.md")
    with pytest.raises(FileNotFoundError):
        resolve_packaged_skill_path()


# ---------------------------------------------------------------------------
# Universal Agent Installer (`asr.installer`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("agent", "expected_user_rel", "expected_project_rel", "expected_project_mcp_rel"),
    [
        ("claude", ".claude/skills/stylus/SKILL.md", ".claude/skills/stylus/SKILL.md", ".mcp.json"),
        ("antigravity", ".gemini/config/skills/stylus/SKILL.md", ".agents/skills/stylus/SKILL.md", "mcp_config.json"),
        ("codex", ".agents/skills/stylus/SKILL.md", ".agents/skills/stylus/SKILL.md", ".mcp.json"),
        ("cursor", ".cursor/skills/stylus/SKILL.md", ".cursor/skills/stylus/SKILL.md", ".cursor/mcp.json"),
        ("copilot", ".copilot/skills/stylus/SKILL.md", ".github/skills/stylus/SKILL.md", ".mcp.json"),
        ("windsurf", ".codeium/windsurf/skills/stylus/SKILL.md", ".windsurf/skills/stylus/SKILL.md", ".mcp.json"),
        ("opencode", ".config/opencode/skills/stylus/SKILL.md", ".opencode/skills/stylus/SKILL.md", ".mcp.json"),
        ("generic", ".agents/skills/stylus/SKILL.md", ".agents/skills/stylus/SKILL.md", ".mcp.json"),
    ],
)
def test_installer_exact_destination_paths_all_agents(
    tmp_path: Path,
    agent: str,
    expected_user_rel: str,
    expected_project_rel: str,
    expected_project_mcp_rel: str,
) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "paper_repo"
    home.mkdir()
    ws.mkdir()

    assert skill_target_path(agent, "user", home_dir=home, workspace=ws) == home / expected_user_rel
    assert skill_target_path(agent, "project", home_dir=home, workspace=ws) == ws / expected_project_rel
    assert mcp_target_path(agent, "project", home_dir=home, workspace=ws) == ws / expected_project_mcp_rel

    rep_user = install_agent_integrations(agent=agent, scope="user", workspace=ws, home_dir=home)
    assert rep_user.resolved_agents == [agent]
    assert (home / expected_user_rel).is_file()
    assert rep_user.actions[0].skill_status == "installed"

    rep_proj = install_agent_integrations(
        agent=agent, scope="project", workspace=ws, with_mcp=True, home_dir=home
    )
    assert (ws / expected_project_rel).is_file()
    assert (ws / expected_project_mcp_rel).is_file()
    mcp_json = json.loads((ws / expected_project_mcp_rel).read_text(encoding="utf-8"))
    assert mcp_json["mcpServers"]["stylus"] == DEFAULT_MCP_SERVER_ENTRY
    assert rep_proj.actions[0].mcp_status == "created"


def test_installer_auto_detection_fallback_comma_list_and_all(tmp_path: Path) -> None:
    home = tmp_path / "empty_home"
    ws = tmp_path / "proj"
    home.mkdir()
    ws.mkdir()

    # 1. No agent directories -> auto falls back cleanly to generic
    assert detect_installed_agents(home_dir=home, workspace=ws, scope="user") == ["generic"]
    rep_fallback = install_agent_integrations(agent="auto", scope="user", workspace=ws, home_dir=home)
    assert rep_fallback.resolved_agents == ["generic"]
    assert (home / ".agents" / "skills" / "stylus" / "SKILL.md").is_file()

    # 2. Specific agent config dirs present -> auto detects exact set
    home2 = tmp_path / "populated_home"
    (home2 / ".claude").mkdir(parents=True)
    (home2 / ".gemini").mkdir(parents=True)
    (home2 / ".cursor").mkdir(parents=True)
    assert detect_installed_agents(home_dir=home2, workspace=ws, scope="user") == [
        "claude",
        "antigravity",
        "cursor",
    ]

    # 3. Comma-separated deduplicated list
    rep_combo = install_agent_integrations(
        agent="claude, codex, antigravity, claude",
        scope="user",
        workspace=ws,
        home_dir=home2,
    )
    assert rep_combo.resolved_agents == ["claude", "codex", "antigravity"]
    assert (home2 / ".claude" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (home2 / ".agents" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (home2 / ".gemini" / "config" / "skills" / "stylus" / "SKILL.md").is_file()

    # 4. --agent all installs every concrete agent cleanly
    home_all = tmp_path / "home_all"
    ws_all = tmp_path / "ws_all"
    home_all.mkdir()
    ws_all.mkdir()
    rep_all = install_agent_integrations(
        agent="all", scope="project", workspace=ws_all, with_mcp=True, home_dir=home_all
    )
    assert tuple(rep_all.resolved_agents) == CONCRETE_AGENTS
    assert len(rep_all.actions) == len(CONCRETE_AGENTS)
    assert (ws_all / ".claude" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (ws_all / ".github" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (ws_all / ".cursor" / "mcp.json").is_file()
    assert (ws_all / "mcp_config.json").is_file()
    assert (ws_all / ".mcp.json").is_file()


def test_installer_dry_run_writes_zero_files_and_mcp_merge_is_non_destructive(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "workspace"
    home.mkdir()
    ws.mkdir()

    # 1. Dry-run writes 0 files and creates 0 subdirectories
    rep_dry = install_agent_integrations(
        agent="claude,antigravity,cursor",
        scope="project",
        workspace=ws,
        with_mcp=True,
        dry_run=True,
        home_dir=home,
    )
    assert rep_dry.dry_run is True
    assert list(ws.iterdir()) == []
    assert all(a.skill_status == "dry_run" and a.mcp_status == "dry_run" for a in rep_dry.actions)

    # 2. Non-destructive merge preserves sibling MCP servers & top-level keys
    existing_mcp = ws / ".mcp.json"
    existing_payload = {
        "customTopLevelKey": True,
        "mcpServers": {
            "physanchor": {"command": "physanchor-mcp", "args": []},
            "filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem"]},
        },
    }
    existing_mcp.write_text(json.dumps(existing_payload, indent=2) + "\n", encoding="utf-8")

    rep_merge = install_agent_integrations(
        agent="claude",
        scope="project",
        workspace=ws,
        with_mcp=True,
        home_dir=home,
    )
    assert rep_merge.actions[0].mcp_status == "merged"
    merged = json.loads(existing_mcp.read_text(encoding="utf-8"))
    assert merged["customTopLevelKey"] is True
    assert merged["mcpServers"]["physanchor"] == existing_payload["mcpServers"]["physanchor"]
    assert merged["mcpServers"]["filesystem"] == existing_payload["mcpServers"]["filesystem"]
    assert merged["mcpServers"]["stylus"] == DEFAULT_MCP_SERVER_ENTRY

    # 3. Re-running is idempotent (unchanged)
    rep_again = install_agent_integrations(
        agent="claude",
        scope="project",
        workspace=ws,
        with_mcp=True,
        home_dir=home,
    )
    assert rep_again.actions[0].skill_status == "unchanged"
    assert rep_again.actions[0].mcp_status == "unchanged"


# ---------------------------------------------------------------------------
# CLI Integration (`stylus install-agent`) & `env.py` Hint Polish
# ---------------------------------------------------------------------------


def test_cli_install_agent_json_human_hints_and_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "cli_home"
    ws = tmp_path / "cli_ws"
    fake_home.mkdir()
    ws.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))

    # 1. Human-readable output (default / --no-json) includes all 4 native 1-command plugin hints
    res_human = runner.invoke(
        app,
        ["install-agent", "--agent", "claude,antigravity", "--scope", "project", "--workspace", str(ws), "--with-mcp", "--no-json"],
    )
    assert res_human.exit_code == 0, res_human.output
    assert "agy plugin install https://github.com/Misaka16384/stylus" in res_human.output
    assert "claude plugin marketplace add Misaka16384/stylus" in res_human.output
    assert "codex plugin marketplace add Misaka16384/stylus" in res_human.output
    assert "gemini extensions install https://github.com/Misaka16384/stylus" in res_human.output
    assert (ws / ".claude" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (ws / ".mcp.json").is_file()
    assert (ws / "mcp_config.json").is_file()

    # 2. --json returns structured machine-readable payload
    res_json = runner.invoke(
        app,
        ["install-agent", "--agent", "cursor", "--scope", "user", "--dry-run", "--with-mcp", "--json"],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["dry_run"] is True
    assert payload["resolved_agents"] == ["cursor"]
    assert payload["actions"][0]["skill_path"] == str(fake_home / ".cursor" / "skills" / "stylus" / "SKILL.md")
    assert not (fake_home / ".cursor").exists()

    # 3. Invalid --agent / --scope exit 2 cleanly
    res_bad_agent = runner.invoke(app, ["install-agent", "--agent", "unknown_ide"])
    assert res_bad_agent.exit_code == 2
    assert "Error:" in res_bad_agent.output

    res_bad_scope = runner.invoke(app, ["install-agent", "--scope", "global"])
    assert res_bad_scope.exit_code == 2
    assert "Error:" in res_bad_scope.output

    # 4. Corrupt existing MCP JSON fails cleanly with exit 1 without clobbering
    bad_ws = tmp_path / "bad_ws"
    bad_ws.mkdir()
    bad_mcp = bad_ws / ".mcp.json"
    bad_mcp.write_text("{not valid json", encoding="utf-8")
    res_corrupt = runner.invoke(
        app,
        ["install-agent", "--agent", "claude", "--scope", "project", "--workspace", str(bad_ws), "--with-mcp"],
    )
    assert res_corrupt.exit_code == 1
    assert "Error:" in res_corrupt.output
    assert "Traceback" not in res_corrupt.output
    assert bad_mcp.read_text(encoding="utf-8") == "{not valid json"

    # 5. env.py hints reference `stylus serve-cmd`
    assert "stylus serve-cmd" in _detect_hardware_backend_hint("Darwin", "arm64")
    assert "stylus serve-cmd" in _detect_hardware_backend_hint("Windows", "AMD64")


def test_mcp_server_respects_stylus_config_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asr.mcp_server import build_mcp_server

    missing = tmp_path / "does_not_exist_stylus.yaml"
    monkeypatch.setenv("STYLUS_CONFIG", str(missing))
    monkeypatch.delenv("ASR_CONFIG", raising=False)
    with pytest.raises(FileNotFoundError):
        build_mcp_server()

