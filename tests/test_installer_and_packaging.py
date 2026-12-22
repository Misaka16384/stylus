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
    detect_native_plugin_install,
    install_agent_integrations,
    mcp_target_path,
    resolve_packaged_reference_path,
    resolve_packaged_reference_paths,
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
    assert loaded.styles["prl"].lora_path == "models/loras/comet-4.1-prelude-f16.gguf"
    assert loaded.styles["prb_prx"].lora_path == "models/loras/comet-4.1-fugue-f16.gguf"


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
    (
        "agent",
        "expected_user_rel",
        "expected_user_mcp_rel",
        "expected_project_rel",
        "expected_project_mcp_rel",
    ),
    [
        (
            "claude",
            ".claude/skills/stylus/SKILL.md",
            ".claude.json",
            ".claude/skills/stylus/SKILL.md",
            ".mcp.json",
        ),
        (
            "antigravity",
            ".gemini/config/skills/stylus/SKILL.md",
            ".gemini/config/mcp_config.json",
            ".agents/skills/stylus/SKILL.md",
            ".agents/mcp_config.json",
        ),
        (
            "codex",
            ".agents/skills/stylus/SKILL.md",
            ".codex/mcp.json",
            ".agents/skills/stylus/SKILL.md",
            ".mcp.json",
        ),
        (
            "cursor",
            ".cursor/skills/stylus/SKILL.md",
            ".cursor/mcp.json",
            ".cursor/skills/stylus/SKILL.md",
            ".cursor/mcp.json",
        ),
        (
            "copilot",
            ".copilot/skills/stylus/SKILL.md",
            ".copilot/mcp-config.json",
            ".github/skills/stylus/SKILL.md",
            ".mcp.json",
        ),
        (
            "windsurf",
            ".codeium/windsurf/skills/stylus/SKILL.md",
            ".codeium/windsurf/mcp_config.json",
            ".windsurf/skills/stylus/SKILL.md",
            ".mcp.json",
        ),
        (
            "opencode",
            ".config/opencode/skills/stylus/SKILL.md",
            ".config/opencode/mcp.json",
            ".opencode/skills/stylus/SKILL.md",
            ".mcp.json",
        ),
        (
            "generic",
            ".agents/skills/stylus/SKILL.md",
            ".agents/mcp.json",
            ".agents/skills/stylus/SKILL.md",
            ".mcp.json",
        ),
    ],
)
def test_installer_exact_destination_paths_all_agents(
    tmp_path: Path,
    agent: str,
    expected_user_rel: str,
    expected_user_mcp_rel: str,
    expected_project_rel: str,
    expected_project_mcp_rel: str,
) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "paper_repo"
    home.mkdir()
    ws.mkdir()

    assert skill_target_path(agent, "user", home_dir=home, workspace=ws) == home / expected_user_rel
    assert mcp_target_path(agent, "user", home_dir=home, workspace=ws) == home / expected_user_mcp_rel
    assert skill_target_path(agent, "project", home_dir=home, workspace=ws) == ws / expected_project_rel
    assert mcp_target_path(agent, "project", home_dir=home, workspace=ws) == ws / expected_project_mcp_rel

    rep_user = install_agent_integrations(
        agent=agent, scope="user", workspace=ws, with_mcp=True, home_dir=home
    )
    assert rep_user.resolved_agents == [agent]
    assert (home / expected_user_rel).is_file()
    assert (home / expected_user_mcp_rel).is_file()
    user_mcp_json = json.loads((home / expected_user_mcp_rel).read_text(encoding="utf-8"))
    assert user_mcp_json["mcpServers"]["stylus"] == DEFAULT_MCP_SERVER_ENTRY
    assert rep_user.actions[0].skill_status == "installed"
    assert rep_user.actions[0].mcp_status == "created"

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
    assert (ws_all / ".agents" / "mcp_config.json").is_file()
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


def test_installer_detects_native_plugins_skips_duplicates_and_respects_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "workspace"
    home.mkdir()
    ws.mkdir()

    # 1. Antigravity user-scope native plugin (plugin.json)
    agy_user_plugin = home / ".gemini" / "config" / "plugins" / "stylus"
    agy_user_plugin.mkdir(parents=True)
    (agy_user_plugin / "plugin.json").write_text('{"name":"stylus","version":"4.1.3"}\n', encoding="utf-8")
    assert (
        detect_native_plugin_install("antigravity", home_dir=home, workspace=ws, scope="user")
        == agy_user_plugin
    )
    # Project scope is not falsely triggered by user-scope plugin
    assert (
        detect_native_plugin_install("antigravity", home_dir=home, workspace=ws, scope="project")
        is None
    )

    rep_agy_user = install_agent_integrations(
        agent="antigravity", scope="user", workspace=ws, with_mcp=True, home_dir=home
    )
    act_agy = rep_agy_user.actions[0]
    assert act_agy.skill_status == "managed_by_native_plugin"
    assert act_agy.mcp_status == "managed_by_native_plugin"
    assert act_agy.native_plugin_path == str(agy_user_plugin)
    assert act_agy.extra_skill_paths == []
    assert act_agy.extra_reference_paths == []
    assert not (home / ".gemini" / "config" / "skills" / "stylus" / "SKILL.md").exists()
    assert not (home / ".gemini" / "config" / "skills" / "stylus-setup" / "SKILL.md").exists()
    assert not (home / ".gemini" / "config" / "skills" / "stylus" / "references").exists()
    assert not (home / ".gemini" / "config" / "mcp_config.json").exists()

    # 2. Antigravity project-scope native plugin (.antigravity-plugin/plugin.json)
    agy_proj_plugin = ws / ".agents" / "plugins" / "stylus"
    (agy_proj_plugin / ".antigravity-plugin").mkdir(parents=True)
    (agy_proj_plugin / ".antigravity-plugin" / "plugin.json").write_text(
        '{"name":"stylus"}\n', encoding="utf-8"
    )
    assert (
        detect_native_plugin_install("antigravity", home_dir=home, workspace=ws, scope="project")
        == agy_proj_plugin
    )
    rep_agy_proj = install_agent_integrations(
        agent="antigravity", scope="project", workspace=ws, with_mcp=True, home_dir=home
    )
    assert rep_agy_proj.actions[0].skill_status == "managed_by_native_plugin"
    assert rep_agy_proj.actions[0].mcp_status == "managed_by_native_plugin"
    assert rep_agy_proj.actions[0].native_plugin_path == str(agy_proj_plugin)
    assert not (ws / ".agents" / "skills" / "stylus" / "SKILL.md").exists()
    assert not (ws / ".agents" / "mcp_config.json").exists()

    # --force overrides native plugin detection and writes loose files cleanly
    rep_force = install_agent_integrations(
        agent="antigravity",
        scope="project",
        workspace=ws,
        with_mcp=True,
        force=True,
        home_dir=home,
    )
    assert rep_force.force is True
    assert rep_force.actions[0].skill_status == "installed"
    assert rep_force.actions[0].mcp_status == "created"
    assert (ws / ".agents" / "skills" / "stylus" / "SKILL.md").is_file()
    assert (ws / ".agents" / "mcp_config.json").is_file()

    # 3. Claude Code user-scope: installed_plugins.json ("stylus@..." and "name": "stylus") + cache dir
    claude_plugins = home / ".claude" / "plugins"
    claude_plugins.mkdir(parents=True)
    installed_json = claude_plugins / "installed_plugins.json"
    installed_json.write_text(
        json.dumps({"version": 2, "plugins": {"stylus@stylus-plugins": [{"scope": "user"}]}}),
        encoding="utf-8",
    )
    assert (
        detect_native_plugin_install("claude", home_dir=home, workspace=ws, scope="user")
        == installed_json
    )
    rep_claude = install_agent_integrations(
        agent="claude", scope="user", workspace=ws, with_mcp=True, home_dir=home
    )
    assert rep_claude.actions[0].skill_status == "managed_by_native_plugin"
    assert rep_claude.actions[0].mcp_status == "managed_by_native_plugin"
    assert not (home / ".claude" / "skills" / "stylus" / "SKILL.md").exists()
    assert not (home / ".claude.json").exists()

    # Also detects {"plugins": [{"name": "stylus"}]} entry and handles corrupt JSON safely
    installed_json.write_text(json.dumps({"plugins": [{"name": "stylus"}]}), encoding="utf-8")
    assert (
        detect_native_plugin_install("claude", home_dir=home, workspace=ws, scope="user")
        == installed_json
    )
    installed_json.write_text("{corrupt json", encoding="utf-8")
    assert detect_native_plugin_install("claude", home_dir=home, workspace=ws, scope="user") is None

    claude_cache = claude_plugins / "cache" / "stylus-plugins" / "stylus"
    claude_cache.mkdir(parents=True)
    assert (
        detect_native_plugin_install("claude", home_dir=home, workspace=ws, scope="user")
        == claude_cache
    )

    # 4. Codex user-scope: plugins/stylus and cache/stylus-plugins/stylus
    codex_plugin = home / ".codex" / "plugins" / "stylus"
    codex_plugin.mkdir(parents=True)
    assert (
        detect_native_plugin_install("codex", home_dir=home, workspace=ws, scope="user")
        == codex_plugin
    )
    rep_codex = install_agent_integrations(
        agent="codex", scope="user", workspace=ws, with_mcp=False, home_dir=home
    )
    assert rep_codex.actions[0].skill_status == "managed_by_native_plugin"
    assert rep_codex.actions[0].mcp_status is None
    assert not (home / ".agents" / "skills" / "stylus" / "SKILL.md").exists()

    codex_cache = home / ".codex" / "plugins" / "cache" / "stylus-plugins" / "stylus"
    codex_cache.mkdir(parents=True)
    assert (
        detect_native_plugin_install("codex", home_dir=home, workspace=ws, scope="user")
        == codex_cache
    )

    # 5. Gemini CLI extension helper
    gemini_ext = home / ".gemini" / "extensions" / "stylus"
    gemini_ext.mkdir(parents=True)
    (gemini_ext / "gemini-extension.json").write_text('{"name":"stylus"}\n', encoding="utf-8")
    assert (
        detect_native_plugin_install("gemini", home_dir=home, workspace=ws, scope="user")
        == gemini_ext
    )

    # 6. CLI `stylus install-agent` respects native plugin and `--force`
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    res_skip = runner.invoke(
        app,
        ["install-agent", "--agent", "antigravity", "--scope", "user", "--with-mcp", "--no-json"],
    )
    assert res_skip.exit_code == 0, res_skip.output
    assert "managed_by_native_plugin" in res_skip.output
    assert "skipping duplicate loose skill/MCP" in res_skip.output
    assert not (home / ".gemini" / "config" / "mcp_config.json").exists()

    res_cli_force = runner.invoke(
        app,
        ["install-agent", "--agent", "antigravity", "--scope", "user", "--with-mcp", "--force", "--json"],
    )
    assert res_cli_force.exit_code == 0, res_cli_force.output
    forced_data = json.loads(res_cli_force.output)
    assert forced_data["force"] is True
    assert forced_data["actions"][0]["skill_status"] == "installed"
    assert (home / ".gemini" / "config" / "mcp_config.json").is_file()


def test_installer_copies_cli_mcp_reference_and_respects_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    # Verify wheel fallback resolution when repo path is absent
    fake_ref = tmp_path / "site-packages" / "asr" / "_data" / "references" / "cli_mcp_reference.md"
    fake_ref.parent.mkdir(parents=True)
    fake_ref.write_text("# CLI & MCP Reference\n- stylus draft\n", encoding="utf-8")

    monkeypatch.setattr(
        asr_installer,
        "_REPO_REFERENCE_PATH",
        tmp_path / "missing_repo" / "references" / "cli_mcp_reference.md",
    )
    monkeypatch.setattr(asr_installer, "_PACKAGED_REFERENCE_PATH", fake_ref)
    assert resolve_packaged_reference_path() == fake_ref

    # Dry-run records target path in extra_reference_paths without creating files
    rep_dry = install_agent_integrations(
        agent="claude", scope="project", workspace=ws, home_dir=home, dry_run=True
    )
    expected_ref = ws / ".claude" / "skills" / "stylus" / "references" / "cli_mcp_reference.md"
    assert rep_dry.actions[0].extra_reference_paths == [str(expected_ref)]
    assert list(ws.iterdir()) == []

    # Real install copies references/cli_mcp_reference.md alongside stylus/SKILL.md
    rep_real = install_agent_integrations(
        agent="antigravity", scope="user", workspace=ws, home_dir=home
    )
    expected_user_ref = (
        home / ".gemini" / "config" / "skills" / "stylus" / "references" / "cli_mcp_reference.md"
    )
    assert rep_real.actions[0].extra_reference_paths == [str(expected_user_ref)]
    assert expected_user_ref.is_file()
    assert "CLI & MCP Reference" in expected_user_ref.read_text(encoding="utf-8")

    # Absent in both repo and wheel -> gracefully returns None
    monkeypatch.setattr(asr_installer, "_PACKAGED_REFERENCE_PATH", tmp_path / "also_missing.md")
    assert resolve_packaged_reference_path() is None
    assert resolve_packaged_reference_paths() == []


def test_installer_resolves_and_installs_all_three_references_and_pyproject_force_include(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tomllib

    # 1. Verify pyproject.toml force-include bundles all 3 references into asr/_data/references/
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    force_include = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    expected_refs = {
        "skills/stylus/references/cli_mcp_reference.md": "asr/_data/references/cli_mcp_reference.md",
        "skills/stylus/references/principles.md": "asr/_data/references/principles.md",
        "skills/stylus/references/fluency_constitution.md": "asr/_data/references/fluency_constitution.md",
    }
    for src_rel, dst_rel in expected_refs.items():
        assert force_include.get(src_rel) == dst_rel
        assert (repo_root / src_rel).is_file()

    # 2. Repo resolution finds all 3 references in sorted order
    repo_refs = resolve_packaged_reference_paths()
    assert [p.name for p in repo_refs] == [
        "cli_mcp_reference.md",
        "fluency_constitution.md",
        "principles.md",
    ]

    # 3. Missing _REPO_REFERENCE_PATH falls back cleanly to _PACKAGED_REFERENCE_PATH.parent/*.md
    fake_pkg_dir = tmp_path / "site-packages" / "asr" / "_data" / "references"
    fake_pkg_dir.mkdir(parents=True)
    for fname in ("cli_mcp_reference.md", "principles.md", "fluency_constitution.md"):
        (fake_pkg_dir / fname).write_text(f"# Packaged {fname}\n", encoding="utf-8")

    monkeypatch.setattr(
        asr_installer,
        "_REPO_REFERENCE_PATH",
        tmp_path / "missing_repo" / "references" / "cli_mcp_reference.md",
    )
    monkeypatch.setattr(
        asr_installer,
        "_PACKAGED_REFERENCE_PATH",
        fake_pkg_dir / "cli_mcp_reference.md",
    )
    pkg_refs = resolve_packaged_reference_paths()
    assert [p.name for p in pkg_refs] == [
        "cli_mcp_reference.md",
        "fluency_constitution.md",
        "principles.md",
    ]

    # 4. Dry-run records all 3 targets without writing any file
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    rep_dry = install_agent_integrations(
        agent="claude", scope="project", workspace=ws, home_dir=home, dry_run=True
    )
    dry_names = sorted(Path(p).name for p in rep_dry.actions[0].extra_reference_paths)
    assert dry_names == ["cli_mcp_reference.md", "fluency_constitution.md", "principles.md"]
    assert list(ws.iterdir()) == []

    # 5. Real install copies all 3 references/*.md cleanly
    rep_real = install_agent_integrations(
        agent="claude", scope="project", workspace=ws, home_dir=home
    )
    installed_names = sorted(Path(p).name for p in rep_real.actions[0].extra_reference_paths)
    assert installed_names == ["cli_mcp_reference.md", "fluency_constitution.md", "principles.md"]
    for p_str in rep_real.actions[0].extra_reference_paths:
        assert Path(p_str).is_file()


def test_bundled_skill_markdown_bodies_under_antigravity_truncation_limit() -> None:
    """Guard against Antigravity's 24 KB SKILL.md body truncation limit (<= 22,000 UTF-8 bytes)."""
    repo_root = Path(__file__).resolve().parents[1]
    skill_files = sorted((repo_root / "skills").glob("*/SKILL.md"))
    assert len(skill_files) >= 2

    for skill_file in skill_files:
        raw = skill_file.read_text(encoding="utf-8")
        assert raw.startswith("---\n"), f"{skill_file} must start with YAML frontmatter"
        end_idx = raw.find("\n---", 4)
        assert end_idx != -1, f"{skill_file} is missing closing YAML frontmatter '---'"
        body = raw[end_idx + 4 :].lstrip("\r\n")
        body_bytes = len(body.encode("utf-8"))
        assert body_bytes <= 22_000, (
            f"{skill_file} body is {body_bytes} UTF-8 bytes (> 22,000 B guard; "
            "Antigravity truncates SKILL.md bodies above 24,000 B)"
        )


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
    assert (ws / ".agents" / "mcp_config.json").is_file()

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

