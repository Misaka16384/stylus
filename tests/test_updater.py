"""Cross-platform and multi-agent unit tests for Stylus update check and `stylus upgrade`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from asr import __version__
from asr.cli import app
from asr.env import detect_environment, format_environment_human
from asr.updater import (
    GITHUB_REPO_URL,
    NO_UPDATE_CHECK_ENV,
    check_for_update,
    format_upgrade_report_human,
    is_newer_version,
    parse_semver,
    run_upgrade,
)

runner = CliRunner()


# ---------------------------------------------------------------------------
# 1. Semver parsing & comparison
# ---------------------------------------------------------------------------


def test_semver_comparison_handles_tags_and_prereleases() -> None:
    assert parse_semver("v5.3.1") == (5, 3, 1, 1)
    assert parse_semver("5.3") == (5, 3, 0, 1)
    assert parse_semver("5.3.1-rc1") == (5, 3, 1, 0)
    assert parse_semver("not-a-version") is None

    assert is_newer_version("v5.4.0", "5.3.1") is True
    assert is_newer_version("5.3.2", "5.3.1") is True
    assert is_newer_version("5.3.1", "5.3.1") is False
    assert is_newer_version("5.3.0", "5.3.1") is False
    assert is_newer_version("5.3.1-rc1", "5.3.1") is False
    assert is_newer_version("5.3.1", "5.3.1-rc1") is True
    assert is_newer_version(None, "5.3.1") is False


# ---------------------------------------------------------------------------
# 2. 24h-cached, offline-safe `check_for_update`
# ---------------------------------------------------------------------------


def test_check_for_update_caches_24h_and_recomputes_after_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv(NO_UPDATE_CHECK_ENV, raising=False)

    calls = {"n": 0}

    def fake_fetch(_timeout: float) -> dict[str, Any]:
        calls["n"] += 1
        return {
            "tag_name": "v5.4.0",
            "html_url": f"{GITHUB_REPO_URL}/releases/tag/v5.4.0",
        }

    # First call hits network and writes cache
    r1 = check_for_update(
        current_version="5.3.1",
        fetcher=fake_fetch,
        now_epoch=1_700_000_000.0,
        which_fn=lambda name: "/usr/bin/stylus" if name == "stylus" else None,
    )
    assert calls["n"] == 1
    assert r1.source == "network"
    assert r1.latest_version == "5.4.0"
    assert r1.latest_tag == "v5.4.0"
    assert r1.update_available is True
    assert r1.upgrade_command == "stylus upgrade"
    assert (tmp_path / "cfg" / "update_check.json").is_file()

    # Second call within 24h uses cache with zero network traffic
    r2 = check_for_update(
        current_version="5.3.1",
        fetcher=fake_fetch,
        now_epoch=1_700_003_600.0,
    )
    assert calls["n"] == 1
    assert r2.source == "cache"
    assert r2.update_available is True

    # After user upgrades to 5.4.0, warm cache dynamically flips update_available -> False
    r3 = check_for_update(
        current_version="5.4.0",
        fetcher=fake_fetch,
        now_epoch=1_700_003_700.0,
    )
    assert calls["n"] == 1
    assert r3.source == "cache"
    assert r3.update_available is False

    # After 24h TTL expires, refreshes from network
    r4 = check_for_update(
        current_version="5.4.0",
        fetcher=fake_fetch,
        now_epoch=1_700_090_000.0,
    )
    assert calls["n"] == 2
    assert r4.source == "network"


def test_check_for_update_respects_disable_env_and_offline_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv(NO_UPDATE_CHECK_ENV, "1")

    called = {"n": 0}

    def boom(_timeout: float) -> dict[str, Any]:
        called["n"] += 1
        raise RuntimeError("network unreachable")

    disabled = check_for_update(current_version="5.3.1", fetcher=boom)
    assert disabled.source == "disabled"
    assert disabled.update_available is False
    assert called["n"] == 0

    # force=True bypasses env opt-out and degrades gracefully on network error
    offline = check_for_update(current_version="5.3.1", force=True, fetcher=boom)
    assert called["n"] == 1
    assert offline.source == "offline_error"
    assert offline.update_available is False
    assert offline.error and "network unreachable" in offline.error


# ---------------------------------------------------------------------------
# 3. `detect_environment` integration
# ---------------------------------------------------------------------------


def test_detect_environment_surfaces_update_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv(NO_UPDATE_CHECK_ENV, raising=False)

    # Pre-seed fresh cache so detect_environment(check_updates=True) stays 100% offline
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    import time

    (cfg_dir / "update_check.json").write_text(
        json.dumps(
            {
                "latest_version": "9.9.9",
                "latest_tag": "v9.9.9",
                "release_url": f"{GITHUB_REPO_URL}/releases/tag/v9.9.9",
                "checked_at": "2026-12-20T00:00:00Z",
                "checked_at_epoch": time.time(),
            }
        ),
        encoding="utf-8",
    )

    rep = detect_environment(tmp_path, check_server=False, check_updates=True)
    assert rep.stylus_version == __version__
    assert rep.latest_version == "9.9.9"
    assert rep.update_available is True
    assert rep.update_check_source == "cache"
    assert any("Stylus update available" in n for n in rep.notes)

    human = format_environment_human(rep, check_server=False)
    assert f"stylus: {__version__}" in human
    assert "update available:" in human

    rep_off = detect_environment(tmp_path, check_server=False, check_updates=False)
    assert rep_off.update_check_source == "disabled"
    assert rep_off.update_available is False


# ---------------------------------------------------------------------------
# 4. Cross-platform & multi-agent `run_upgrade`
# ---------------------------------------------------------------------------


def _fake_release(tag: str = "v5.4.0"):
    def _fetch(_timeout: float) -> dict[str, Any]:
        return {
            "tag_name": tag,
            "html_url": f"{GITHUB_REPO_URL}/releases/tag/{tag}",
        }

    return _fetch


def test_upgrade_check_only_and_up_to_date_short_circuit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "cfg"))
    executed: list[list[str]] = []

    def fake_runner(argv: list[str], cwd: Path | None, env: dict[str, str] | None) -> tuple[int, str, str]:
        executed.append(argv)
        return 0, "", ""

    chk = run_upgrade(
        check_only=True,
        current_version="5.3.1",
        home_dir=tmp_path,
        workspace=tmp_path,
        fetcher=_fake_release("v5.4.0"),
        runner=fake_runner,
    )
    assert chk.ok is True
    assert chk.check_only is True
    assert chk.update_available is True
    assert chk.steps == []
    assert executed == []

    same = run_upgrade(
        current_version="5.4.0",
        home_dir=tmp_path,
        workspace=tmp_path,
        fetcher=_fake_release("v5.4.0"),
        runner=fake_runner,
    )
    assert same.ok is True
    assert same.update_available is False
    assert same.steps == []
    assert executed == []


def test_upgrade_antigravity_clean_git_vs_dirty_git_and_windows_non_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "cfg"))
    home = tmp_path / "home"
    plugin_dir = home / ".gemini" / "config" / "plugins" / "stylus"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.json").write_text('{"name":"stylus","version":"5.3.1"}', encoding="utf-8")
    (plugin_dir / ".git").mkdir()

    # Case A: clean git repo -> in-place fetch + ff-only merge (zero directory deletion)
    cmds_clean: list[list[str]] = []

    def runner_clean(argv: list[str], cwd: Path | None, env: dict[str, str] | None) -> tuple[int, str, str]:
        cmds_clean.append(argv)
        if "get-url" in argv:
            return 0, "https://github.com/Misaka16384/stylus.git\n", ""
        if "--porcelain" in argv:
            return 0, "", ""
        if "--abbrev-ref" in argv:
            return 0, "main\n", ""
        return 0, "Updating 4a99536..abcdef0\n", ""

    rep_clean = run_upgrade(
        current_version="5.3.1",
        home_dir=home,
        workspace=tmp_path,
        platform_os="Windows",
        skip_cli=True,
        fetcher=_fake_release("v5.4.0"),
        runner=runner_clean,
        which_fn=lambda name: f"/bin/{name}" if name in ("git", "agy") else None,
        sleep_fn=lambda _s: None,
    )
    assert rep_clean.ok is True
    assert len(rep_clean.steps) == 1
    assert rep_clean.steps[0].target == "plugin:antigravity"
    assert rep_clean.steps[0].strategy == "git_pull"
    assert rep_clean.steps[0].status == "upgraded"
    assert any("merge" in c and "v5.4.0" in c for c in cmds_clean)

    # Case B: dirty git repo -> safely skipped, never clobbered
    def runner_dirty(argv: list[str], cwd: Path | None, env: dict[str, str] | None) -> tuple[int, str, str]:
        if "get-url" in argv:
            return 0, "https://github.com/Misaka16384/stylus.git\n", ""
        if "--porcelain" in argv:
            return 0, " M src/asr/cli.py\n", ""
        return 0, "", ""

    rep_dirty = run_upgrade(
        current_version="5.3.1",
        home_dir=home,
        workspace=tmp_path,
        platform_os="Linux",
        skip_cli=True,
        fetcher=_fake_release("v5.4.0"),
        runner=runner_dirty,
        which_fn=lambda name: f"/bin/{name}" if name == "git" else None,
    )
    assert rep_dirty.ok is True
    assert rep_dirty.steps[0].status == "skipped"
    assert "uncommitted" in rep_dirty.steps[0].detail.lower()

    # Case C: non-git Windows Antigravity plugin -> disable, retry lock on uninstall, retry TLS OpenSSL on install, enable
    (plugin_dir / ".git").rmdir()
    attempts = {"uninstall": 0, "install": 0}
    seen_envs: list[dict[str, str] | None] = []
    seen_cmds: list[list[str]] = []

    def runner_win_cli(argv: list[str], cwd: Path | None, env: dict[str, str] | None) -> tuple[int, str, str]:
        seen_cmds.append(argv)
        seen_envs.append(env)
        if argv[:3] == ["agy", "plugin", "uninstall"]:
            attempts["uninstall"] += 1
            if attempts["uninstall"] == 1:
                return 1, "", "rename stylus: Access is denied"
            return 0, "uninstalled", ""
        if argv[:3] == ["agy", "plugin", "install"]:
            attempts["install"] += 1
            if attempts["install"] == 1:
                return 1, "", "schannel: SEC_E_UNTRUSTED_ROOT"
            assert env is not None and env.get("GIT_CONFIG_VALUE_0") == "openssl"
            return 0, "installed", ""
        return 0, "", ""

    rep_win = run_upgrade(
        current_version="5.3.1",
        home_dir=home,
        workspace=tmp_path,
        platform_os="Windows",
        skip_cli=True,
        fetcher=_fake_release("v5.4.0"),
        runner=runner_win_cli,
        which_fn=lambda name: "C:/bin/agy.exe" if name == "agy" else None,
        sleep_fn=lambda _s: None,
    )
    assert rep_win.ok is True
    assert rep_win.steps[0].strategy == "agy_reinstall"
    assert rep_win.steps[0].status == "upgraded"
    assert attempts["uninstall"] == 2
    assert attempts["install"] == 2
    assert ["agy", "plugin", "disable", "stylus"] in seen_cmds
    assert ["agy", "plugin", "enable", "stylus"] in seen_cmds


def test_upgrade_multi_agent_claude_gemini_codex_loose_skills_and_uv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "cfg"))
    home = tmp_path / "home"

    # Claude native plugin
    (home / ".claude" / "plugins" / "cache" / "stylus-plugins" / "stylus").mkdir(parents=True)
    # Gemini native extension
    gem_dir = home / ".gemini" / "extensions" / "stylus"
    gem_dir.mkdir(parents=True)
    (gem_dir / "gemini-extension.json").write_text('{"name":"stylus"}', encoding="utf-8")
    # Codex native plugin (non-git -> manual_required hint)
    (home / ".codex" / "plugins" / "stylus").mkdir(parents=True)
    # Loose skills for Cursor & Windsurf (plus a duplicate loose Claude skill that MUST be skipped because native manages Claude)
    for rel in (
        ".cursor/skills/stylus/SKILL.md",
        ".codeium/windsurf/skills/stylus/SKILL.md",
        ".claude/skills/stylus/SKILL.md",
    ):
        p = home / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# old skill", encoding="utf-8")

    ran: list[list[str]] = []

    def fake_runner(argv: list[str], cwd: Path | None, env: dict[str, str] | None) -> tuple[int, str, str]:
        ran.append(argv)
        return 0, "Stylus 5.4.0", ""

    rep = run_upgrade(
        current_version="5.3.1",
        home_dir=home,
        workspace=tmp_path,
        platform_os="Darwin",
        fetcher=_fake_release("v5.4.0"),
        runner=fake_runner,
        which_fn=lambda name: f"/opt/bin/{name}" if name in ("uv", "uvx", "stylus", "claude", "gemini") else None,
    )
    assert rep.ok is True
    by_target = {s.target: s for s in rep.steps}
    assert by_target["cli:uv_tool"].status == "upgraded"
    assert "@v5.4.0" in by_target["cli:uv_tool"].commands[0]
    assert by_target["cache:uvx"].status == "upgraded"
    assert by_target["plugin:claude"].status == "upgraded"
    assert by_target["plugin:gemini"].status == "upgraded"
    assert by_target["plugin:codex"].status == "manual_required"

    loose_steps = [s for s in rep.steps if s.kind == "loose_skill"]
    assert len(loose_steps) == 1
    assert "cursor" in loose_steps[0].target
    assert "windsurf" in loose_steps[0].target
    assert "claude" not in loose_steps[0].target
    assert loose_steps[0].status == "upgraded"

    # Human formatter renders concisely
    human = format_upgrade_report_human(rep)
    assert "Stylus upgrade" in human
    assert "v5.4.0" in human
    assert "Comet-4.0" in human


def test_upgrade_dry_run_and_cli_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STYLUS_CONFIG_DIR", str(tmp_path / "cfg"))
    home = tmp_path / "home"
    (home / ".cursor" / "skills" / "stylus").mkdir(parents=True)
    (home / ".cursor" / "skills" / "stylus" / "SKILL.md").write_text("# old", encoding="utf-8")

    executed: list[list[str]] = []

    def fail_if_called(argv: list[str], cwd: Path | None, env: dict[str, str] | None) -> tuple[int, str, str]:
        executed.append(argv)
        return 0, "", ""

    rep = run_upgrade(
        current_version="5.3.1",
        dry_run=True,
        home_dir=home,
        workspace=tmp_path,
        platform_os="Linux",
        fetcher=_fake_release("v5.4.0"),
        runner=fail_if_called,
        which_fn=lambda name: None,  # no uv -> pip manual hint
    )
    assert executed == []
    assert rep.dry_run is True
    assert rep.ok is True
    assert any(s.strategy == "pip_hint" and s.status == "manual_required" for s in rep.steps)
    assert any(s.kind == "loose_skill" and s.status == "dry_run" for s in rep.steps)
    # Dry run must not overwrite existing loose SKILL.md
    assert (home / ".cursor" / "skills" / "stylus" / "SKILL.md").read_text(encoding="utf-8") == "# old"

    # CLI invalid channel / scope -> exit 2
    res_bad = runner.invoke(app, ["upgrade", "--channel", "nightly"])
    assert res_bad.exit_code == 2
    res_bad_scope = runner.invoke(app, ["upgrade", "--scope", "global"])
    assert res_bad_scope.exit_code == 2
