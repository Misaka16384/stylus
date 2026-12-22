"""Strict schema and cross-manifest validation tests for Stylus multi-agent plugins."""

from __future__ import annotations

import json
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

import asr

REPO_ROOT = Path(__file__).resolve().parent.parent

KEBAB_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
PEP508_DIRECT_URL_RE = re.compile(
    r"^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?(\[[a-z0-9,_-]+\])?\s*@\s*git\+https://[^\s]+$"
)

EXPECTED_REPO_URL = "https://github.com/Misaka16384/stylus"
EXPECTED_AUTHOR = {
    "name": "Misaka16384",
    "url": "https://github.com/Misaka16384",
}
EXPECTED_LICENSE = "Apache-2.0"
EXPECTED_PEP508_SPEC = "stylus-asr[mcp] @ git+https://github.com/Misaka16384/stylus.git"

ALL_MANIFEST_PATHS = [
    ".antigravity-plugin/plugin.json",
    "mcp_config.json",
    ".claude-plugin/plugin.json",
    ".claude-plugin/marketplace.json",
    ".mcp.json",
    "plugin.json",
    "mcp.json",
    ".agents/plugins/marketplace.json",
    ".cursor-plugin/plugin.json",
    "gemini-extension.json",
]

ANTIGRAVITY_ALLOWED_KEYS = {
    "$schema",
    "name",
    "displayName",
    "description",
    "version",
    "logo",
    "suggestedPrompts",
    "author",
    "homepage",
    "repository",
    "license",
    "keywords",
}

ANTIGRAVITY_AUTHOR_ALLOWED_KEYS = {"name", "url"}

CLAUDE_RESERVED_MARKETPLACE_NAMES = {
    "anthropic",
    "claude",
    "claude-code",
    "claude-plugins-official",
    "default",
    "local",
    "official",
}


def _load_json(rel_path: str) -> dict:
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"Missing manifest file: {rel_path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Manifest root must be a JSON object: {rel_path}"
    return data


def _assert_safe_repo_asset(rel_path: str) -> Path:
    assert isinstance(rel_path, str) and rel_path.strip(), "Asset path must be a non-empty string"
    raw = Path(rel_path)
    assert not raw.is_absolute(), f"Asset path must be relative, got: {rel_path}"
    assert ".." not in raw.parts, f"Asset path must not traverse upward: {rel_path}"
    resolved = (REPO_ROOT / raw).resolve()
    resolved.relative_to(REPO_ROOT.resolve())
    assert resolved.is_file(), f"Referenced asset does not exist: {rel_path}"
    return resolved


def _assert_valid_pep508_uvx_args(args: list[str]) -> None:
    assert args == ["--from", EXPECTED_PEP508_SPEC, "stylus-mcp"]
    spec = args[1]
    assert PEP508_DIRECT_URL_RE.fullmatch(spec), f"Invalid PEP-508 direct URL spec: {spec}"
    assert not re.search(r"git\+https://[^\s]+\[mcp\]", spec), (
        f"Broken uvx extras syntax (extras must precede '@ git+...'): {spec}"
    )
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return
    req = Requirement(spec)
    assert req.name == "stylus-asr"
    assert req.extras == {"mcp"}
    assert req.url == "git+https://github.com/Misaka16384/stylus.git"


def _parse_skill_frontmatter(skill_md: Path) -> dict:
    content = skill_md.read_text(encoding="utf-8")
    assert content.startswith("---\n"), f"{skill_md} must start with YAML frontmatter delimiter '---'"
    end_idx = content.find("\n---\n", 4)
    assert end_idx != -1, f"{skill_md} missing closing YAML frontmatter delimiter '---'"
    frontmatter = yaml.safe_load(content[4:end_idx])
    assert isinstance(frontmatter, dict), "SKILL.md frontmatter must parse as a YAML mapping"
    return frontmatter


def _extract_skill_body(skill_md: Path) -> str:
    content = skill_md.read_text(encoding="utf-8")
    assert content.startswith("---\n"), f"{skill_md} must start with YAML frontmatter delimiter '---'"
    end_idx = content.find("\n---\n", 4)
    assert end_idx != -1, f"{skill_md} missing closing YAML frontmatter delimiter '---'"
    return content[end_idx + len("\n---\n") :]


@pytest.mark.parametrize("rel_path", ALL_MANIFEST_PATHS)
def test_all_manifest_json_files_exist_and_parse(rel_path: str) -> None:
    data = _load_json(rel_path)
    assert len(data) > 0


def test_all_manifest_versions_match_package_and_pyproject() -> None:
    expected_version = asr.__version__
    assert expected_version == "5.6.0"

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == expected_version

    versioned_manifests = [
        ".antigravity-plugin/plugin.json",
        ".claude-plugin/plugin.json",
        ".claude-plugin/marketplace.json",
        "plugin.json",
        ".cursor-plugin/plugin.json",
        "gemini-extension.json",
    ]
    for rel_path in versioned_manifests:
        data = _load_json(rel_path)
        assert data.get("version") == expected_version, (
            f"Version mismatch in {rel_path}: {data.get('version')!r} != {expected_version!r}"
        )


def test_antigravity_plugin_manifest_strict_schema() -> None:
    data = _load_json(".antigravity-plugin/plugin.json")

    # additionalProperties: false enforcement
    unknown_keys = set(data.keys()) - ANTIGRAVITY_ALLOWED_KEYS
    assert not unknown_keys, f"Disallowed keys in .antigravity-plugin/plugin.json: {sorted(unknown_keys)}"
    assert "skills" not in data, "Omit 'skills' so default skills/ directory is auto-discovered"

    assert data["$schema"] == "https://antigravity.google/schemas/v1/plugin.json"
    assert data["name"] == "stylus"
    assert KEBAB_NAME_RE.fullmatch(data["name"])

    display_name = data["displayName"]
    assert display_name == "Stylus"
    for banned in ("plugin", "mcp", "antigravity"):
        assert not display_name.lower().startswith(banned)
        assert not display_name.lower().endswith(banned)

    description = data["description"]
    assert isinstance(description, str)
    assert 120 <= len(description) <= 160, (
        f"Antigravity description should be 120-160 chars, got {len(description)}"
    )
    assert "Comet-4.1-Prelude" in description
    assert "Comet-4.1-Fugue" in description

    assert data["logo"] == "assets/logo.svg"
    _assert_safe_repo_asset(data["logo"])

    prompts = data["suggestedPrompts"]
    assert isinstance(prompts, list) and 1 <= len(prompts) <= 3
    assert all(isinstance(p, str) and p.strip() for p in prompts)
    assert "Set up Stylus" in prompts[0]

    author = data["author"]
    assert isinstance(author, dict)
    assert set(author.keys()) <= ANTIGRAVITY_AUTHOR_ALLOWED_KEYS
    assert author == EXPECTED_AUTHOR

    assert data["homepage"] == EXPECTED_REPO_URL
    assert data["repository"] == EXPECTED_REPO_URL
    assert data["license"] == EXPECTED_LICENSE

    keywords = data["keywords"]
    assert isinstance(keywords, list) and len(keywords) >= 3
    assert all(isinstance(k, str) and KEBAB_NAME_RE.fullmatch(k) for k in keywords)


def test_antigravity_mcp_config() -> None:
    data = _load_json("mcp_config.json")
    stylus = data["mcpServers"]["stylus"]
    assert stylus["command"] == "uvx"
    assert stylus["args"] == ["--from", "${PLUGIN_ROOT}[mcp]", "stylus-mcp"]


def test_claude_code_plugin_manifest() -> None:
    data = _load_json(".claude-plugin/plugin.json")
    assert data["name"] == "stylus"
    assert KEBAB_NAME_RE.fullmatch(data["name"])
    assert data["displayName"] == "Stylus"
    assert data["version"] == asr.__version__
    assert data["author"] == EXPECTED_AUTHOR
    assert data["homepage"] == EXPECTED_REPO_URL
    assert data["repository"] == EXPECTED_REPO_URL
    assert data["license"] == EXPECTED_LICENSE
    assert data["icon"] == "./assets/logo.svg"
    _assert_safe_repo_asset(data["icon"])

    # Avoid duplicate-component warnings and version-gated schema breakage
    assert "skills" not in data
    assert "mcpServers" not in data
    assert "engines" not in data


def test_claude_code_marketplace_manifest() -> None:
    data = _load_json(".claude-plugin/marketplace.json")
    marketplace_name = data["name"]
    assert marketplace_name == "stylus-plugins"
    assert KEBAB_NAME_RE.fullmatch(marketplace_name)
    assert marketplace_name not in CLAUDE_RESERVED_MARKETPLACE_NAMES
    assert marketplace_name != "Misaka16384-stylus"

    assert data["owner"] == EXPECTED_AUTHOR
    assert isinstance(data["description"], str) and data["description"].strip()
    assert data["version"] == asr.__version__

    plugins = data["plugins"]
    assert isinstance(plugins, list) and len(plugins) == 1
    entry = plugins[0]
    assert entry["name"] == "stylus"
    assert entry["source"] == "./"
    assert entry["displayName"] == "Stylus"
    assert entry["category"] == "writing"
    assert isinstance(entry["tags"], list) and len(entry["tags"]) >= 3
    # Must omit version on entry because .claude-plugin/plugin.json owns version
    assert "version" not in entry, (
        "Omit 'version' on Claude marketplace plugin entry to avoid duplicate-version warning"
    )


def test_shared_dot_mcp_json_pep508() -> None:
    data = _load_json(".mcp.json")
    stylus = data["mcpServers"]["stylus"]
    assert stylus["command"] == "uvx"
    _assert_valid_pep508_uvx_args(stylus["args"])


def test_codex_portable_plugin_manifest() -> None:
    data = _load_json("plugin.json")
    assert data["$schema"] == "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
    assert data["name"] == "stylus"
    assert KEBAB_NAME_RE.fullmatch(data["name"])
    assert data["version"] == asr.__version__
    assert data["author"] == EXPECTED_AUTHOR
    assert data["homepage"] == EXPECTED_REPO_URL
    assert data["repository"] == EXPECTED_REPO_URL
    assert data["license"] == EXPECTED_LICENSE

    openai_ext = data["extensions"]["com.openai"]
    onboarding_skill = openai_ext.get("onboardingSkill")
    assert onboarding_skill == "./skills/stylus-setup/SKILL.md"
    assert _assert_safe_repo_asset(onboarding_skill) == (
        REPO_ROOT / "skills" / "stylus-setup" / "SKILL.md"
    ).resolve()

    iface = openai_ext["interface"]
    assert iface["displayName"] == "Stylus"
    assert isinstance(iface["shortDescription"], str) and iface["shortDescription"].strip()
    assert isinstance(iface["longDescription"], str) and len(iface["longDescription"]) > len(
        iface["shortDescription"]
    )
    assert iface["developerName"] == "Misaka16384"
    assert iface["category"] == "Productivity"
    assert iface["capabilities"] == ["Read", "Write"]
    assert iface["websiteURL"] == EXPECTED_REPO_URL
    assert isinstance(iface["defaultPrompt"], list) and len(iface["defaultPrompt"]) == 3
    assert all(isinstance(p, str) and p.strip() for p in iface["defaultPrompt"])
    assert HEX_COLOR_RE.fullmatch(iface["brandColor"])
    assert iface["composerIcon"] == "./assets/logo.svg"
    assert iface["logo"] == "./assets/logo.svg"
    _assert_safe_repo_asset(iface["composerIcon"])
    _assert_safe_repo_asset(iface["logo"])


def test_codex_portable_mcp_json() -> None:
    data = _load_json("mcp.json")
    assert data["$schema"] == "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json"
    stylus = data["mcpServers"]["stylus"]
    assert stylus["type"] == "stdio"
    assert stylus["command"] == "uvx"
    _assert_valid_pep508_uvx_args(stylus["args"])


def test_codex_agents_marketplace_manifest() -> None:
    data = _load_json(".agents/plugins/marketplace.json")
    assert data["name"] == "stylus-plugins"
    assert KEBAB_NAME_RE.fullmatch(data["name"])
    assert data["interface"]["displayName"] == "Stylus Plugins"

    plugins = data["plugins"]
    assert isinstance(plugins, list) and len(plugins) == 1
    entry = plugins[0]
    assert entry["name"] == "stylus"
    assert entry["source"] == {"source": "local", "path": "./"}
    assert entry["policy"] == {
        "installation": "AVAILABLE",
        "authentication": "ON_INSTALL",
    }
    assert entry["category"] == "Productivity"


def test_cursor_plugin_manifest() -> None:
    data = _load_json(".cursor-plugin/plugin.json")
    assert data["name"] == "stylus"
    assert KEBAB_NAME_RE.fullmatch(data["name"])
    assert data["displayName"] == "Stylus"
    assert data["version"] == asr.__version__
    assert data["author"] == EXPECTED_AUTHOR
    assert data["homepage"] == EXPECTED_REPO_URL
    assert data["repository"] == EXPECTED_REPO_URL
    assert data["license"] == EXPECTED_LICENSE
    assert data["logo"] == "./assets/logo.svg"
    _assert_safe_repo_asset(data["logo"])


def test_gemini_cli_extension_manifest() -> None:
    data = _load_json("gemini-extension.json")
    assert data["name"] == "stylus"
    assert KEBAB_NAME_RE.fullmatch(data["name"])
    assert data["version"] == asr.__version__
    assert isinstance(data["description"], str) and data["description"].strip()
    stylus = data["mcpServers"]["stylus"]
    assert stylus["command"] == "uvx"
    assert stylus["args"] == ["--from", "${extensionPath}[mcp]", "stylus-mcp"]


def test_all_referenced_relative_assets_exist_and_stay_inside_repo() -> None:
    antigravity = _load_json(".antigravity-plugin/plugin.json")
    claude = _load_json(".claude-plugin/plugin.json")
    portable = _load_json("plugin.json")
    cursor = _load_json(".cursor-plugin/plugin.json")

    asset_refs = [
        antigravity["logo"],
        claude["icon"],
        portable["extensions"]["com.openai"]["interface"]["composerIcon"],
        portable["extensions"]["com.openai"]["interface"]["logo"],
        cursor["logo"],
    ]
    resolved_paths = {_assert_safe_repo_asset(ref) for ref in asset_refs}
    assert resolved_paths == {(REPO_ROOT / "assets" / "logo.svg").resolve()}

    onboarding_ref = portable["extensions"]["com.openai"]["onboardingSkill"]
    assert _assert_safe_repo_asset(onboarding_ref) == (
        REPO_ROOT / "skills" / "stylus-setup" / "SKILL.md"
    ).resolve()


def test_logo_svg_is_valid_1_to_1_square_vector() -> None:
    logo_path = REPO_ROOT / "assets" / "logo.svg"
    assert logo_path.is_file()
    svg_text = logo_path.read_text(encoding="utf-8")

    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox") == "0 0 256 256"
    assert root.attrib.get("width") == "256"
    assert root.attrib.get("height") == "256"

    # Must be pure self-contained vector graphics (no scripts or remote assets)
    local_tags = {elem.tag.rsplit("}", 1)[-1] for elem in root.iter()}
    assert "script" not in local_tags
    assert {"rect", "path", "circle"} <= local_tags
    for elem in root.iter():
        for attr_name, attr_val in elem.attrib.items():
            if attr_name.endswith("href"):
                assert not attr_val.startswith(("http://", "https://")), (
                    f"SVG must not reference external URL: {attr_val}"
                )


@pytest.mark.parametrize("skill_name", ["stylus", "stylus-setup"])
def test_skill_frontmatter_matches_directory_and_strict_spec(skill_name: str) -> None:
    skill_dir = REPO_ROOT / "skills" / skill_name
    skill_md = skill_dir / "SKILL.md"
    assert skill_md.is_file(), f"Canonical skill file skills/{skill_name}/SKILL.md must exist"
    assert not (REPO_ROOT / "skills" / "academic-style-rewriter").exists(), (
        "Legacy skills/academic-style-rewriter directory should not exist"
    )

    frontmatter = _parse_skill_frontmatter(skill_md)
    assert frontmatter.get("name") == skill_dir.name == skill_name
    assert KEBAB_NAME_RE.fullmatch(frontmatter["name"])

    description = frontmatter.get("description")
    assert isinstance(description, str) and description.strip()
    assert len(description) <= 1024
    assert frontmatter.get("license") == EXPECTED_LICENSE
    compatibility = frontmatter.get("compatibility")
    assert isinstance(compatibility, str) and compatibility.strip()


def test_all_skill_bodies_stay_strictly_under_antigravity_limit() -> None:
    """Guard against Antigravity's 24,000-byte SKILL.md body truncation limit."""
    skill_files = sorted((REPO_ROOT / "skills").glob("*/SKILL.md"))
    found_names = {p.parent.name for p in skill_files}
    assert {"stylus", "stylus-setup"} <= found_names

    max_body_bytes = 22_000
    for skill_md in skill_files:
        body = _extract_skill_body(skill_md)
        body_bytes = len(body.encode("utf-8"))
        assert body_bytes > 0, f"{skill_md} body must not be empty"
        assert body_bytes <= max_body_bytes, (
            f"{skill_md} body is {body_bytes} UTF-8 bytes, exceeding strict "
            f"{max_body_bytes}-byte guard (Antigravity truncates above 24,000 B)"
        )


def test_stylus_skill_links_cli_mcp_reference_and_keeps_all_mcp_tools() -> None:
    ref_path = REPO_ROOT / "skills" / "stylus" / "references" / "cli_mcp_reference.md"
    assert ref_path.is_file(), "Extended reference skills/stylus/references/cli_mcp_reference.md must exist"
    assert len(ref_path.read_text(encoding="utf-8").strip()) > 200

    skill_md = REPO_ROOT / "skills" / "stylus" / "SKILL.md"
    body = _extract_skill_body(skill_md)
    assert "(references/cli_mcp_reference.md)" in body, (
        "skills/stylus/SKILL.md must link to references/cli_mcp_reference.md"
    )
    resolved_ref = (skill_md.parent / "references" / "cli_mcp_reference.md").resolve()
    assert resolved_ref == ref_path.resolve()

    expected_mcp_tools = [
        "detect_environment",
        "list_styles",
        "scan_latex_paper",
        "render_pdf_for_visual_review",
        "check_latex_build",
        "physanchor_to_skeleton",
        "check_skeleton_draft",
        "draft_latex_paragraph",
        "validate_latex_draft",
        "audit_latex_rewrite",
        "mentor_lint_draft",
    ]
    for tool_name in expected_mcp_tools:
        assert tool_name in body, f"MCP tool {tool_name!r} missing from skills/stylus/SKILL.md body"


def test_readme_and_skill_relative_links_resolve() -> None:
    """Every relative markdown file link in README.md and skill docs must resolve inside the repo."""
    doc_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "skills" / "stylus" / "SKILL.md",
        REPO_ROOT / "skills" / "stylus" / "references" / "cli_mcp_reference.md",
        REPO_ROOT / "skills" / "stylus" / "references" / "principles.md",
        REPO_ROOT / "skills" / "stylus" / "references" / "fluency_constitution.md",
        REPO_ROOT / "skills" / "stylus-setup" / "SKILL.md",
    ]
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    heading_re = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)

    def _gh_slug(heading: str) -> str:
        text = re.sub(r"[`*_~]", "", heading.strip().lower())
        text = re.sub(r"[^\w\s-]", "", text)
        text = re.sub(r"\s+", "-", text)
        return text

    for doc in doc_paths:
        assert doc.is_file(), f"Missing doc: {doc}"
        raw = doc.read_text(encoding="utf-8")
        # Strip fenced code blocks before scanning links/headings
        stripped = re.sub(r"```.*?```", "", raw, flags=re.DOTALL)
        slugs = {_gh_slug(m.group(1)) for m in heading_re.finditer(stripped)}
        for m in link_re.finditer(stripped):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if target.startswith("#"):
                anchor = target[1:]
                assert anchor in slugs, f"Broken anchor {target!r} in {doc.relative_to(REPO_ROOT)}"
                continue
            path_part = target.split("#", 1)[0]
            resolved = (doc.parent / path_part).resolve()
            resolved.relative_to(REPO_ROOT.resolve())
            assert resolved.exists(), f"Broken relative link {target!r} in {doc.relative_to(REPO_ROOT)}"


def test_stylus_skill_contains_phase15_focus_weight_and_boundary_protocol() -> None:
    skill_md = REPO_ROOT / "skills" / "stylus" / "SKILL.md"
    ref_md = REPO_ROOT / "skills" / "stylus" / "references" / "cli_mcp_reference.md"
    raw_bytes = skill_md.read_bytes()
    assert b"\r" not in raw_bytes, "skills/stylus/SKILL.md must use LF line endings only"
    raw_text = raw_bytes.decode("utf-8")
    bad_ctrl = [ch for ch in raw_text if (ord(ch) < 32 and ch not in ("\n", "\t")) or ord(ch) == 127]
    assert not bad_ctrl, f"skills/stylus/SKILL.md contains control characters: {bad_ctrl!r}"

    body = _extract_skill_body(skill_md)
    assert len(body.encode("utf-8")) <= 22_000
    assert "(references/principles.md)" in body
    assert "(references/fluency_constitution.md)" in body
    assert "Reader-Path & Simulated Human-Reader Confirmation Table" in body
    for col_marker in ("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧"):
        assert col_marker in body, f"Reader-Path column marker {col_marker!r} missing from SKILL.md"
    assert "Standalone Terminology Screening" in body
    assert "non_standard_glossary" in body
    assert "non_physics_domain_clues" in body
    ref_text = ref_md.read_text(encoding="utf-8")

    for tool_name in (
        "redraft_latex_paragraph",
        "draft_latex_batch",
    ):
        assert tool_name in body, f"MCP tool {tool_name!r} missing from skills/stylus/SKILL.md body"

    required_protocol_markers = (
        "(d) Narrative Focus & Defensive-Hedge Pruning",
        "MICRO_BRANCHING_IN_MOTIVATION",
        "UNANCHORED_DEFENSIVE_HEDGE",
        "SCOPE_MISREADING_STRESS_TEST",
        "ANALOGY_OBJECT_CHECK",
        "COINED_PHYSICS_TERM",
        "[weight: core | context | cut_candidate]",
        "prune_skeleton_cut_candidates",
        "PDF_TEXT_VS_CAPTION_SYNC",
        "Layer V2",
        "PhysAnchor",
        "PROGRESSIVE_DISCLOSURE_AUDIT",
        "NOTATION_ERGONOMICS_CHECK",
        "FIGURE_FORWARD_SPOILER",
        "THEOREM_SELF_CONTAINMENT",
        "MOTIVATION_BRIDGE_AND_RECIPE",
        "CROSSREF_STYLE_UNIFORMITY",
        "SM_HEADING_FRAGMENTATION",
        "COMPARISON_TABLE_REVIEW",
        "PLACEHOLDER_AND_DANGLING_PROSE_REF",
        "--combined-pdf",
    )
    for marker in required_protocol_markers:
        assert marker in body, f"Protocol marker {marker!r} missing from skills/stylus/SKILL.md"

    for v52_marker in (
        "PROGRESSIVE_DISCLOSURE_AUDIT",
        "NOTATION_ERGONOMICS_CHECK",
        "FIGURE_FORWARD_SPOILER",
        "THEOREM_SELF_CONTAINMENT",
        "MOTIVATION_BRIDGE_AND_RECIPE",
        "CROSSREF_STYLE_UNIFORMITY",
        "SM_HEADING_FRAGMENTATION",
        "COMPARISON_TABLE_REVIEW",
        "PLACEHOLDER_AND_DANGLING_PROSE_REF",
        "--combined-pdf",
    ):
        assert v52_marker in ref_text, (
            f"v5.2.0 marker {v52_marker!r} missing from skills/stylus/references/cli_mcp_reference.md"
        )


