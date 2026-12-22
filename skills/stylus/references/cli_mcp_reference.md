# Stylus v5.6.0 — Extended CLI, MCP & Protocol Reference

Companion reference for [`../SKILL.md`](../SKILL.md) (kept external so `SKILL.md` stays well under agent 24 KB context limits). See also [`principles.md`](principles.md) for the six positive writing principles (`P1`–`P6`) and [`fluency_constitution.md`](fluency_constitution.md) for Phase 2 Step 2 candidate selection. Every `stylus` / `stylus-mcp` invocation also works identically under the legacy `asr` / `asr-mcp` aliases.

---

## 1. Environment Detection, Persistent Config & Serving (`detect_environment` / `stylus serve`)

```text
CLI: stylus detect-env [WORKSPACE] [--no-check-server] [--no-check-updates] [--json | --no-json]
MCP: detect_environment(workspace_dir=".", check_server=True, check_updates=None)
```

Key returned JSON fields:

| Field | Values / Meaning |
|---|---|
| `mode` | `draft_only` (default, no `physanchor.toml`), `physanchor_static` (`physanchor.toml` found, `physanchor` CLI absent), `physanchor_full` (both present) |
| `project_rules_path` | Path to nearest upward `.asr-rules.yaml` if present, else `null` |
| `pdf_renderer` | Detected renderer (`pdftoppm`, `mutool`, `pypdfium2`, or `fitz`) for `render-pages` |
| `os_name`, `arch` | Host OS (`Linux`, `Darwin`, `Windows`) and CPU architecture |
| `gpu_name`, `gpu_vendor`, `gpu_vram_gb` | Discrete/Apple GPU name, vendor (`nvidia` \| `amd` \| `intel` \| `apple` \| `null`), and dedicated VRAM in GiB (probed via `nvidia-smi`, Windows DXGI, `vulkaninfo`, Linux DRM sysfs, or Apple Silicon Metal) |
| `system_ram_gb` | Total host RAM in GiB (used for Apple Silicon unified memory and CPU fallback) |
| `llama_server_path`, `llama_install_hint` | Resolved `llama-server` executable and platform/vendor-tailored install hint (CUDA for NVIDIA, Vulkan for AMD/Intel, Homebrew Metal for Apple Silicon) |
| `llama_devices` | Active `llama-server --list-devices` probe entries (device ID, adapter name, total/free MiB) used to distinguish discrete GPUs from integrated iGPUs |
| `user_config_path` | Active persistent user/plugin `config.json` path (if found), else `null` |
| `calibrated_device`, `calibrated_ngl`, `preferred_backend` | Persisted discrete GPU device (`Vulkan0` / `CUDA0`), calibrated `--n-gpu-layers` (e.g. `36` on 8 GB Windows GPUs), and preferred backend (`local` \| `colab` \| `hf_space` \| `phase1_only`) |
| `local_models` | Presence map `{base_gguf, prl_lora, prb_lora}` resolved across **both** workspace-relative `models/` and persisted absolute paths in `user_config_path` |
| `colab_cli_path` | Resolved `colab` CLI path if `google-colab-cli` is installed |
| `phase1_ready` | Always `true` (Phase 1 macro scan, visual review, build check, and deterministic audit need 0 GPU) |
| `server_reachable`, `serving_backend` | Live reachability of configured `llama_server`, `openai_compat`, or `hf_space` endpoint |
| `recommended_backend` | `local_gpu_12gb`, `local_gpu_8gb`, `apple_silicon_24gb`, `apple_silicon_16gb`, `colab`, or `colab_or_hf_space` |
| `recommended_quant`, `recommended_preset` | Base GGUF quant (`Q4_K_M` or `IQ4_XS`) and `serve-cmd` preset (`12gb`, `8gb`, `default`, `apple-16gb`, `cpu`) |
| `stylus_version`, `latest_version`, `update_available`, `update_release_url`, `upgrade_command`, `update_check_source` | 24h-cached GitHub Releases version check (stored in `update_check.json` beside `config.json`; offline-safe; disable via `STYLUS_NO_UPDATE_CHECK=1` or `--no-check-updates`) |

### Persistent User/Plugin Config, Active Calibration & 1-Command `stylus serve`

- **Config Resolution Order:**
  1. `$STYLUS_CONFIG_DIR/config.json` (when `STYLUS_CONFIG_DIR` is set)
  2. `$PLUGIN_DATA/config.json` (Antigravity / Codex plugin data directory)
  3. `~/.gemini/antigravity/plugin_data/stylus/config.json` (if present / Antigravity plugin data dir exists)
  4. Platform user config: `%APPDATA%\stylus\config.json` (Windows) or `~/.config/stylus/config.json` (macOS/Linux)
- **Active Dual-GPU & WDDM Cliff Calibration (`stylus setup`):** Probes `llama-server --list-devices` to pin the discrete GPU (`--device Vulkan0`/`CUDA0`) on dual-GPU laptops, then runs a fast 10–15s `llama-bench` micro-calibration around the VRAM heuristic estimate to detect Windows WDDM shared-memory swap cliffs (e.g., picking `--n-gpu-layers 36` on 8 GB Windows GPUs with 2 × 125 MiB LoRAs + 2-slot `q8_0` KV to avoid the 7.6× cliff at `ngl=42+`), persisting absolute model paths + calibrated profile to `config.json`.
- **1-Command Serving From Any Paper Workspace:** Run **`stylus serve`** from any `.tex` directory to launch `llama-server` with persisted absolute paths and calibrated `--device` / `--n-gpu-layers` (override via `--preset`, `--device`, `--n-gpu-layers`, `--model`, `--port`, or inspect via `--dry-run` / `stylus serve-cmd`).

### Colab Serving (`stylus colab-serve`) — `0.7.5` & `0.8.1+` + Loopback `exec_bridge`

- Uses `colab new` + `colab exec` (compatible with both `google-colab-cli 0.7.5` and `0.8.1+`) with `stdin=DEVNULL` to prevent interactive OAuth hangs; preflight checks via `colab usage` bill `0.00 CU`.
- Defaults to fast datacenter download of SHA-256-verified official `v5.5.0` Comet 4.1 LoRAs on Colab (local upload only when `--prl-lora` / `--prb-lora` are explicitly passed).
- `stylus colab-serve tunnel --transport auto|ssh|exec_bridge`: in `auto` mode probes OpenSSH `ProxyCommand` (`colab ssh --proxy-mode`) and automatically falls back to a private loopback `exec_bridge` HTTP forwarder (`127.0.0.1:8080` → Colab `127.0.0.1:18080`) when SSH returns HTTP 403.

### Native Plugin Awareness & 1-Command Cross-Platform Upgrade (`stylus upgrade`)

When running `stylus setup` or `stylus install-agent`, Stylus checks for existing native plugin installs (Google Antigravity `~/.gemini/config/plugins/stylus` or `<ws>/.agents/plugins/stylus`, Claude Code `~/.claude/plugins/`, OpenAI Codex `~/.codex/plugins/`, Gemini CLI `~/.gemini/extensions/stylus/`). When present, Stylus skips writing duplicate loose `SKILL.md` / `references/` / MCP config files and reports `skill_status: "managed_by_native_plugin"` and `mcp_status: "managed_by_native_plugin"` alongside `native_plugin_path` (pass `--force` only to intentionally override).

```text
CLI: stylus upgrade [--check] [--dry-run] [--channel stable|main] [--agent auto|none|...]
                    [--scope user|project] [--workspace DIR] [--skip-cli] [--skip-plugins]
                    [--force] [--json | --no-json]
```

- **Cross-Platform & Multi-Agent:** Upgrades global `uv tool` CLI (pinned to latest release tag on `--channel stable`), refreshes `uvx` cache for `.mcp.json`/`mcp.json`, updates detected native plugins (Antigravity clean Git checkouts via in-place `git fetch --tags && git merge --ff-only` to bypass Windows `stylus-mcp.exe` folder locks, non-Git installs via `agy plugin disable -> uninstall -> install -> enable` with Windows TLS/lock retries; Claude Code via `claude plugin update stylus@stylus-plugins`; Gemini CLI via `gemini extensions update stylus`; Codex via Git pull or marketplace hint), and refreshes loose skills (`Cursor`/`Copilot`/`Windsurf`/`OpenCode`/`Generic`) without touching existing MCP configs, local Comet weights, or calibrated `config.json`.
- **Safe opt-out / offline:** Set `STYLUS_NO_UPDATE_CHECK=1` to disable automatic 24h update checks in `detect-env`. Never overwrites a dirty git plugin checkout.

---

## 2. Extended Phase 1 Checklists (Layers A + B + C, Visual Review) & Phase 1.5 Gate

> [!IMPORTANT]
> **Visibility Lens Only — Scripts Surface Clues, Brain Judges Physics, Principles Win:** Every readability metric and whole-manuscript inspection block (`PROGRESSIVE_DISCLOSURE_AUDIT`, `notation_ergonomics_clues`, `figure_forward_spoilers`, `crossref_style_inventory`, `sm_structure_clues`, `hygiene_observations`, `combined_pdf_navigation`, `terminology_inventory`, `symbol_role_variants`, `terminology_duplicate_clues`, `non_standard_glossary`, `non_physics_domain_clues`, `unexplained_specialist_terms`, `redundant_acronym_redefinition`, `stacked_acronyms`, `skim_view`, `reader_path_clues`, `CONCEPT_DENSITY_ALERT`, `SENTENCE_LOAD_METRICS`, `SM_PARAGRAPH_WALL`, `ONCE_USED_SYMBOL_OR_TERM`, `COINED_PHYSICS_TERM`, `density_assessment`, `remediation`, and `DENSITY_REGRESSION`) operates strictly as a **diagnostic visibility lens** reporting factual `observations`, `inventory`, `clues`, counts, `file:line` locations, and short excerpts—with **zero soft `passed`/`failed` verdicts, zero soft `error` blockers, and zero `check-build` `status` downgrades**. Whenever a soft readability alert conflicts with [`principles.md`](principles.md) (`P1`–`P6`), **the principle wins**. Never break a clear derivation, delete necessary notation, or game counts just to clear an advisory clue. Hard gates apply strictly to mathematical/LaTeX entity conservation (`<MATH_k>`/`<REF_k>` including `\extref`, `<CITE_k>`), `hard_passed` / `fidelity_passed`, 100% `ENTAILED` claims, `page_limit_exceeded`, and compile-clean TeX.

### Layer A — Main + Appendix + SM Notation, Definitions, Acronyms, Jargon & Ergonomics (`scan-paper`)

In Stylus v5.3.0, Layer A scans **Abstract, Main Text, Appendix, AND Supplemental Material (`--sm`)** uniformly (closing the SM/Appendix blind spot), supports `--profile auto|prl_main|sm_appendix` plus configurable symbol decay windows (`--main-decay-words`, `--main-decay-sections`, `--sm-decay-words`), and exports dedicated glossary & reader-path locators (`--no-json` prints compact `[VIS:GLOSSARY]` / `[VIS:READER_PATH]` summaries):

- **`suspect_undefined_symbols`**: symbols used without nearby definition cues, or first introduced inside a parenthetical or figure caption before being defined in the main text.
- **`once_used_symbols_or_terms` (`ONCE_USED_SYMBOL_OR_TERM`)**: main-prose symbols (e.g., `\rho_*`, `\tilde{\alpha}_R`, `q_T`) and rare coined modifiers (`zero-spread`, `\tau-equivariant`, `*-isomorphism`) appearing **exactly once** in main prose — replace with plain physical wording or move to SM.
- **`abstract_symbol_budget` (`ABSTRACT_SYMBOL_BUDGET`)**: active in `prl_main` / `auto` PRL abstracts; flags variable symbols (`$s$`, `$\ell$`) or compound formulas (`$\eta(x)$`, `$\Lambda(w)$`) outside the minimal allowlist (`Pauli-$[XYZ]$`, `$\mathbb{Z}_2$`, `$\mathbb{Z}_N$`, `$\mathrm{U}(1)$`, `$1\mathrm{D}$`/`$2\mathrm{D}$`/`$3\mathrm{D}$`), honoring `.asr-rules.yaml` `abstract_core_symbols` alongside `known_symbols` so 1–2 intentional compact core symbols do not trigger unnecessary noise (Anti-Pop-Sci Floor).
- **`acronym_issues` + acronym visibility clues (`redundant_acronym_redefinition`, `stacked_acronyms`)**:
  - `acronym_issues` (backward-compatible): acronyms defined only in the Abstract and never re-expanded on first Main-Text use (from Introduction onward), one-off acronyms, plus unexpanded Appendix/SM acronyms.
  - `redundant_acronym_redefinition` *(Visibility Lens Only, top-level field capped at `25`; pre-cap count in `structure_summary["total_redundant_acronym_redefinition"]`)*: surfaces explicit re-expansions (`Full Name (ACR)`) of an acronym already explicitly expanded earlier in the manuscript, emitting `{"acronym", "first_location", "first_region", "first_expansion", "location", "region", "expansion", "from_abstract", "excerpt", "detail"}` where purely factual `from_abstract: bool` lets the Brain distinguish intentional Abstract→Main-Text first expansion (`from_abstract: true`) from duplicate body-to-body redefinition (`from_abstract: false`).
  - `stacked_acronyms` *(Visibility Lens Only, top-level field capped at `20`; pre-cap count in `structure_summary["total_stacked_acronyms"]`)*: surfaces adjacent runs of `>= 2` consecutive all-caps domain acronyms in titles, abstracts, or prose (skipping Roman numerals `I..XX`, standard markers `Eq./Fig./Sec./Ref./SM/SI/URL/PDF`, units like `GHz`/`MeV`, and math/citations/commands), emitting `{"location", "region", "tokens", "span", "context", "detail"}`.
- **`jargon_findings` (Five-Category Protocol across Main + Appendix + SM)**:
  - **`unpackable_compound`** *(e.g., `reflection-twisted`, `central-Z`, `tau-commuting`)*: syntactically self-evident coined hyphen compounds — unpack directly into plain English.
  - **`vague_metaphor`** *(e.g., `interaction's geometry`, `encode`, bare `shift`, `algebraic structure`, `tapestry`/`machinery`)*: semantically ambiguous phrasing. Check `defined_in_paper`:
    - If `false`, inspect surrounding manuscript equations/definitions and propose a concrete, paper-grounded replacement (e.g., `"spatial support of a single interaction"`).
    - Record author-approved replacements in `paper_context.json` under `"approved_rephrases"` so `stylus draft` automatically passes their keys into `forbidden_terms` and `stylus audit --context` confirms removal without false `MISSING_TERMS` warnings.
    - On single-paragraph excerpts lacking manuscript context, **flag for the author — never invent physical meaning**.
  - **`non_academic_jargon` (`R12_engineering_jargon`)**: CS/ML/audit-harness engineering terminology leaking into physics manuscripts (`benchmark`, `pipeline`, `protocol`, `certify`/`certified`/`certificate`/`certification`, `sanity-check`, `harness`, `runbook`, `guardrail`, `telemetry`, `workflow`, `ground-truth`, `end-to-end`, `ablation`, `ledger`). Replace with physics-journal equivalents (`test`, `procedure`, `scheme`, `numerical check`, `verify`, `bound`, `proof`), or explicitly whitelist domain-valid terms (e.g. a quantum communication `protocol`) via `allowed_jargon` in `.asr-rules.yaml`.
  - **`internal_shorthand` (`R13_internal_shorthand_id`)**: unexpanded code/experiment/table identifiers leaking into prose (`top4`, `v4`, `q2b`, `run1`, `exp2`, `Ew`, `E3`, `E5`, `E7`, `B1`, etc.) outside math/commands and standard section/symmetry references (`Sec. S5`, `Lemma S11`, `Z2`, `U1`, `T1`, `H0`). Unpack or explicitly define locally.
  - **`coined_physics_term` (`COINED_PHYSICS_TERM`)**: flags `\emph{...}` / `` ``...'' `` 2–4 word phrases and repeated (`>=2`) non-standard physics modifiers (`edge twist`, `site-centered`, `raw duality`, `boundary choice`) outside `STANDARD_PHYSICS_PHRASES` / `allowed_compounds` / `allowed_jargon`. Verify whether a standard literature name exists instead of coining a new term.
- **`sm_notation_divergences`**: Main ↔ SM notation synchronization check flagging subscripted math symbols (e.g. `$B_m$`, `$E_3$`, `$E_5$`) appearing ≥3 times in Appendix/SM with 0 occurrences in Main Text, noting `count_sm`, `count_main`, `defined_in_sm`, and `locations`.
- **`notation_ergonomics_clues` (`NOTATION_ERGONOMICS_AUDIT`, capped at `60` with `total_notation_ergonomics_clues` & `notation_ergonomics_counts` in `structure_summary`)**: extracts multi-letter upright operator macros (`\DeclareMathOperator` / `\mathrm` / `\operatorname` / `\text`, excluding standard functions like `Tr`, `Re`, `Im`, `id`, `max`, `exp`, `eff`) and surfaces:
  - `TAUTOLOGICAL_ACRONYM_SYMBOL`: prose `<ACRONYM> <noun(s)> $<macro>$` matching the upright expansion of an adjacent math symbol (e.g., `KW duality $\kwDual$`, `KT map $\ktMap$`).
  - `ADJACENT_UPRIGHT_OPERATORS`: adjacent multi-letter upright operator expressions in math spans separated only by whitespace with no explicit separator (`\circ`, `\cdot`, `\,`, `\;`, `\times`, etc., e.g., `\ktMap_u \kwDual \ktMap_u^{-1}`), excluding prose-in-math `\text{if/for/where/...}` phrases and function-argument delimiters like `\operatorname{Tr}(A)`.
  - `AMBIGUOUS_SUBSCRIPT_HINT`: generic/placeholder subscripts (`_{\mathrm{sym}}`, `_{\text{new}}`, `_{test}`, `_{tmp}`, `_{aux}`, etc.) and bare integer subscripts (`>= 3`, exempting `{0, 1, 2}`) on a base symbol that also carries high-frequency (`>= 2`) symbolic index subscripts (e.g., `H_j` alongside `H_7`).
- **`project_banned` / `project_preferred`**: hits from optional `.asr-rules.yaml` with exact `file:line`.

### Layer B — Narrative Architecture, Progressive Disclosure, Crossref & SM Clues (`scan-paper` & `lint`)

- **`progressive_disclosure_clues` (`PROGRESSIVE_DISCLOSURE_AUDIT`, with `structure_summary["progressive_disclosure_machinery_hits"]`)**:
  - `abstract_machinery_sentences` (capped at `15` + `total_abstract_machinery_sentences`): Abstract sentences matching proof-machinery or construction-detail cues (`auxiliary chain`, `half-chain`, `shallow circuit`, `truncat*`, `explicit construction`, `by induction`, `proof sketch`, `ancilla`, `unitary circuit`, `gauge fixing`, `subalgebra`, `step 1/2`, etc.) with `location`, `cues`, and `excerpt`.
  - `sections_located`, `excerpts` (`abstract`, `intro_closing`, `method`, `<= 280` chars each), `term_overlap` (`abstract_intro_terms`, `intro_method_terms`, `abstract_method_terms` + overlap counts), and factual `observations` so the Brain sees the *result → roadmap → explicit mechanism* zoom gradient.

- Inspect `sections`, `structure_summary`, and `structure_alerts`:
  - `BURIED_MAIN_RESULT`: key claim or main theorem arrives too late without early physical motivation.
  - `FORMALISM_WALL`: long stretches of abstract definitions before any concrete physical example or statement of main results.
  - `SM_TOC_BLOAT`: overly dense Supplemental Material scaffolding or repetitive cross-references.
  - `HEAVY_SM_DEPENDENCE`: main text cannot be read self-contained without constantly flipping to the SM.
- **`core_symbol_audit` (`CORE_SYMBOL_ANCHOR_AUDIT` / `BURIED_CORE_SYMBOL`)**: ranks Top-5 main-text domain symbols (`occurrences_main >= 3`) and checks whether their first prose definition has a high-visibility anchor (display equation within same paragraph/±2 lines, `\emph`/`\textbf`/definition/theorem, or same-section figure PDF/caption featuring the symbol or its Greek Unicode glyph via `expand_symbol_aliases`). Flags `BURIED_CORE_SYMBOL` when unanchored inside a `> 120w` paragraph at word offset `>= 25`.
- **`cohesion_alerts` (`INTER_PARAGRAPH_COHESION_CHECK`)**: catches (1) `defined_then_dropped` (named/local symbols introduced in a paragraph and absent from the rest of the section & main text), (2) `unintroduced_outlook_detail` (concrete numeric sizes e.g. `20- and 27-qubit` or unexpanded acronyms appearing cold in Discussion/Outlook), and (3) `fragmented_concept` (re-defined across multiple non-adjacent main sections without cross-reference).
- **`paragraph_load_alerts` (`CONCEPT_DENSITY_ALERT` — Three-Track + Actionable H3 `remediation`)**: scans paragraphs in real document order (updating seen symbols across display equations, without pre-warming Main from Abstract, and resetting word offsets at Main→SM; Main Text populates `reintroduced_symbols` at `>= main_symbol_decay_words` [default `250`] or `>= main_symbol_decay_sections` [default `2`], while SM triggers at `>= sm_symbol_decay_words` [default `500`], weighted `0.5×`):
  - **Track 1 (`novel_concept_load`)**: `(novel_symbols + 0.5*reintroduced_symbols + new_terms + prose_parens) / 100w` (`> 4.0/100w` & `>= 4` in `prl_main`; `> 6.0/100w` & `>= 5` in `sm_appendix`).
  - **Track 2 (`active_symbol_crowding`)**: simultaneous non-exempt symbols (`novel + reintroduced + reused`): `>= 8` & `> 10.0/100w` (`prl_main`) or `>= 10` & `> 14.0/100w` (`sm_appendix`). On single-paragraph `lint --context` / `mentor_lint_draft`, `paper_context.json` `defined_symbols` feed `prior_symbols` (0 in Track 1, visible in Track 2) while `.asr-rules.yaml` `known_symbols` feed `exempt_symbols`.
  - **Track 3 (`prose_cognitive_load`)**: math-deconfounded pure-English load (`clause_turns + bureaucratic_nominalizations + 1.5 * stack5_unexpanded_content_runs`, exempting routine `where $x$` and sentence-initial `If/When/For $x$,` math definitions); alerts at `>= 7.5/100w` & `>= 4.5` (`prl_main`) or `>= 9.5/100w` & `>= 6.0` (`sm_appendix`).
  - **Actionable `remediation` (`asr.density_remediation`, attached to triggered `paragraph_load_alerts` & `MentorLintReport.remediation`)**: pinpoints `culprit_sentence_index` & `culprit_load`, selects `suggested_split_after_sentence` via the H3 causality-guarded composite heuristic (abstaining cleanly on tight causal chains or `<20w` orphan fragments), and lists concrete `offload_symbols`, `unpack_parentheticals` (excluding SM cross-refs), `cut_candidates`, and prioritized `recommended_actions`.
  - **Priority-Preserving MCP Payload Caps**: `scan-paper` records exact pre-cap totals in `structure_summary` (`total_jargon_findings`, `total_paragraph_load_alerts`, `total_sentence_load_alerts`, `total_sm_readability_alerts`) before capping JSON lists (`jargon_findings[:80]`, `paragraph_load_alerts[:60]`, `sentence_load_alerts[:60]`, `sm_readability_alerts[:80]`). `--no-json` prints compact Top-5 `[DENSITY]` / `[SENT_LOAD]` / `[COHESION]` / `[SM_READ]` summaries with `shown/total` counts.
- **`sentence_load_alerts` (`SENTENCE_LOAD_METRICS`)**: tracks `max_sentence_words` (`> 40w` in `prl_main`, `> 55w` in `sm_appendix` -> `SENTENCE_LOAD_LONG_SENTENCE`) and non-ref/non-subpanel/non-acronym prose parentheticals (`>= 2` in one sentence or `>= 4` in one paragraph -> `SENTENCE_LOAD_PARENS`) across body paragraphs and figure captions.
- **Dual-Mode Rules (`--profile auto|prl_main|sm_appendix`, stored in `sm_readability_alerts`)**:
  - `UNSPECIFIC_SM_CITE` (`prl_main`): flags `\cite{SM}` in Main Text without a section/equation/figure locator in `[...]` or within ±60 chars.
  - `SM_PARAGRAPH_WALL` (`sm_appendix`): flags SM/Appendix paragraphs `> 150` prose words.
  - `SM_SYMBOL_REANCHOR_REMINDER` (`sm_appendix`): reminds to restate the English physical name and definition back-reference when a domain symbol reappears in SM after `>= {eff_sm_decay}` SM words of absence (default `500`, configurable via `--sm-decay-words` or `.asr-rules.yaml` `symbol_decay.sm_words`).
  - `SM_ORPHAN_SECTION` (`sm_appendix`): checks top-level SM `\section`s for `\label` (on same or next line) and Main-Text references.
- **`crossref_style_inventory` (`CROSSREF_STYLE_UNIFORMITY`)**: factual counts and `minority_locations` (capped at `30` + `total_minority_locations`) across non-preamble prose outside multi-line display math for:
  - `figure_style`: `Figure` vs `Fig.` split by `sentence_initial` vs `mid_sentence`.
  - `eqref_style`: `\eqref{...}` wrapper counts across `bracketed_eq` (`[Eq.~\eqref{...}]`), `paren_eq` (`(Eq.~\eqref{...})`), `plain_eq` (`Eq.~\eqref{...}`), and `bare_eqref` (`\eqref{...}`), plus `dominant_variant` and `minority_locations`.
- **`sm_structure_clues` (`SM_STRUCTURE_AND_COMPARISON_TABLES`, active when SM/Appendix present or `profile="sm_appendix"`)**:
  - `SM_HEADING_FRAGMENTATION`: `heading_counts_by_level` (`level_1`..`level_4`), `subsubsection_count`, and `micro_sections` (`word_count < 150`, excluding empty parent container headings, capped at `40` + `total_micro_sections`).
  - `COMPARISON_TABLE_REVIEW`: candidate comparison/prior-work tables matching comparison/summary cues (`compar*`, `prior`, `previous`, `benchmark`, `survey`, `tab:comp`, etc.), reporting `label`, `caption`, `cols`, `rows`, `location`, `region` (capped at `20` + `total_comparison_tables`).
- **`hygiene_observations` (`PLACEHOLDER_AND_DANGLING_PROSE_REF`, emitted in both `scan-paper` and `check-build`, never alters build `status`)**:
  - `draft_placeholders` (`[Authors]`, `[Grants]`, `[Affiliation]`, `[Ref]`, `[Insert ...]`, `TODO`, `TBD`, `FIXME`, `XXX`, `\todo{...}`, `\fixme{...}`, `will be released upon publication`, `to be added`, `to be determined`, outside `%` comments; capped at `30` + `total_draft_placeholders`).
  - `cross_doc_prose_refs`: plain-text mentions in SM (`appendix`/`supplement`) to standard main-text sections (`Data Availability`, `Code Availability`, `Acknowledgments`, `End Matter`, `Author Contributions`, `Competing Interests`) paired with `target_heading_found: bool` checked against main-text headings (capped at `30` + `total_cross_doc_prose_refs` + `dangling_cross_doc_refs`).

### Layer C — Figure Captions, `PDF_TEXT_VS_CAPTION_SYNC`, Forward Spoilers & Visual Readiness

- Inspect `figures` for missing `\includegraphics` assets, empty or non-self-contained captions, undefined symbols/acronyms inside captions, and inconsistent subfigure labels (`(a)` vs `a)`).
- **`PDF_TEXT_VS_CAPTION_SYNC` (`pdf_text_preview`, `pdf_sync_issues`, `figure_abbr_clues`, `visual_review_readiness.pdf_sync_issue_count`)**: uses PyMuPDF to extract embedded `.pdf` figure text and compare against caption + body prose, flagging stale/unsynced figure tokens (`OLD`, `eOLD`), caption `Step N` claims missing in the PDF (`Step 0`), multiple `L=`/`N=` sizes in PDF omitted from caption, visual legend-tax phrases (`ringed bead`, `dashed even-d`, `open symbols`, `hollow`, `solid arcs`, `dashed arcs`), and **`FIGURE_AMBIGUOUS_OR_INFORMAL_ABBR`** (`ambiguous_sm_tag` like `SM S1` risking semimetal reading, `informal_truncation` like `coex.`/`err`/`dash`/`rep.` while exempting standard `approx.`/`eq.`/`fig.`/`ref.`/`sec.`/`vs.`/`etc.`/`e.g.`/`i.e.`/`et al.`, and `embedded_bracket_citation` like `[Author et al.]`).
- **`figure_forward_spoilers` (`FIGURE_FORWARD_SPOILER`, capped at `40` + `structure_summary["total_figure_forward_spoilers"]`)**: reuses cached PyMuPDF figure text (`pdf_cache`) and compares each main figure's first main-text citation section against (a) `later_figure_mention` (`Fig. M` with `M > N` cited strictly later or uncited) and (b) `forward_symbol` (domain symbol in the figure PDF text whose first main-text definition appears in a strictly later section).
- Inspect `visual_review_readiness.compiled_pdfs` and `figures[*].image_paths`.

### Layer D (v5.3.0) — Standalone Glossary, Domain-Register & Reader-Path Visibility Locators

All 8 top-level fields on `PaperScanReport` below are strictly **Visibility Lens Only** (factual inventories, counts, and `file:line` excerpts—zero soft verdicts or blockers):

1. **`terminology_inventory`** *(cap `80`; exact pre-cap count in `structure_summary["total_terminology_inventory"]`)*: scans 6 regions (`abstract`, `main`, `caption`, `figure_pdf`, `appendix`, `supplement`) for explicitly introduced terms (`\emph{...}`, `` ``...'' ``, `called/termed/referred to as/known as/denoted as/named ...`) and recurring multi-word physics noun phrases (`>= 2` occurrences).
   - Item schema: `{"term", "normalized", "kind" ("explicit_emph"|"explicit_quote"|"explicit_def"|"recurring_phrase"), "total_count", "region_counts": {"abstract", "main", "caption", "figure_pdf", "appendix", "supplement"}, "first_location", "locations" (<=6), "paired_symbols" (<=6)}`.
2. **`symbol_role_variants`** *(cap `40`; `structure_summary["total_symbol_role_variants"]`)*: bidirectional symbol ↔ English noun-phrase detector catching both **`synonym_drift_on_symbol`** (one math symbol paired with `>= 2` overlapping English names, e.g., `$\Delta$` as `"spectral gap"` vs `"excitation gap"`, Issue `#3`) and **`dual_object_candidate`** (one symbol paired with `>= 2` distinct roles across regions, e.g., `$N$` as `"number of sites"` vs `"number of particles"`, Issue `#6`; `"mixed"` if `>= 3` span both).
   - Item schema: `{"symbol", "variant_count", "clue_kind", "variants": [{"term", "count", "regions", "locations" (<=4)}], "detail"}`.
3. **`terminology_duplicate_clues`** *(cap `40`; `structure_summary["total_terminology_duplicate_clues"]`)*: clusters near-duplicate terms across the 6 regions by `orthographic_variant` (`unit cell` vs `unit-cell`), `shared_head_overlap` (`effective coupling` vs `renormalized coupling`), or `region_split_synonym` (`main` vs `caption`/`figure_pdf`/`supplement`).
   - Item schema: `{"cluster_kind", "terms", "head_noun", "region_summary", "locations" (<=6), "detail"}`.
4. **`non_standard_glossary`** *(cap `60`; `structure_summary["total_non_standard_glossary"]`)*: standalone inventory of paper-specific / coined / non-standard terms (outside `STANDARD_PHYSICS_PHRASES`, `STANDARD_HYPHEN_TERMS`, `.asr-rules.yaml` `allowed_compounds` / `allowed_jargon`, and canonical entries in `canonical_glossary`) for pre-lock screening (Issue `#4`).
   - Item schema: `{"term", "normalized", "kind" ("explicit_emph"|"explicit_quote"|"explicit_def"|"coined_compound"|"recurring_phrase"), "count", "regions", "first_definition", "paired_symbol", "has_domain_clue", "domain_tier" (null|"cs_engineering_import"|"context_sensitive_cs_adjacent")}`.
5. **`non_physics_domain_clues`** *(cap `40`; `structure_summary["total_non_physics_domain_clues"]`, `structure_summary["non_physics_domain_counts"]`)*: two-tier CS/software/ML domain-register check on glossary/object names, strictly respecting `.asr-rules.yaml` `allowed_jargon` & `allowed_compounds`:
   - `cs_engineering_import`: software/systems/ML stems rarely idiomatic as physical object names (`wrapper`, `payload`, `schema`, `checksum`, `token`, `flag`, `dispatcher`, `router`, `cache`, `scaffold`, `blueprint`, `surrogate`, `classifier`, `latent`, `embedding`, `overhead`, `bottleneck`, `footprint`, `benchmark`, `pipeline`, `harness`, `runbook`, `guardrail`, `telemetry`, `workflow`, `ground-truth`, `end-to-end`, `ablation`, `ledger`, `certif*`, `sanity-check`, `feature vector`, `metadata`, `parser`, `serializer`, `handler`, `adapter`).
   - `context_sensitive_cs_adjacent`: subfield-valid terms (`register`, `decoder`, `encoder`, `oracle`, `kernel`, `protocol`) surfaced strictly as review clues for Brain verification.
   - Item schema: `{"term", "matched_stem", "tier", "count", "regions", "first_location", "locations" (<=6), "paired_symbol", "detail"}`.
6. **`skim_view`** *(`rule_id: "SKIM_VIEW"`, cap `120` entries + `total_entries` + `truncated`; `structure_summary["total_skim_view_entries"]`)*: first sentence (`<= 260` chars) of every `main` paragraph plus all figure captions in document order (`kind`: `"paragraph_lead"` | `"figure_caption"`, `section`, `location`, `first_sentence`). Read end-to-end to verify the macro story holds without flipping inside paragraphs.
7. **`reader_path_clues`** *(`rule_id: "READER_PATH_CLUES"`, `counts` mirrored in `structure_summary["reader_path_counts"]`)*:
   - `decay_config`: `{"main_decay_words": int (default 250), "main_decay_sections": int (default 2), "sm_decay_words": int (default 500)}`.
   - `main_symbol_decay_clues` *(cap `40`)*: Main-Text symbol re-appearances after `gap_words >= main_decay_words` or `gap_sections >= main_decay_sections` without a nearby back-reference or definition cue (without pre-warming from Abstract; refreshes on display math).
   - `symbol_heavy_stretches` *(cap `30`)*: `>= 2` consecutive high-math-density `main` paragraphs (`>= 4` active symbols or `>= 5` math spans/display eq) lacking both a figure reference and a plain-language physical-argument cue.
   - `tone_and_question_clues` *(cap `40`)*: direct questions (`?` outside URLs/TeX commands) in disallowed regions per `.asr-rules.yaml` `tone_rules` (default: allowed in `abstract` & `intro`, flagged in `body`, `caption`, `appendix`/`supplement` if disallowed).
   - `narrative_and_lexical_clues` *(cap `60`)*: factual locators for `flat_pivot` (`"To answer this question, we show/prove/demonstrate..."`), `dangling_this` (sentence-initial bare `"This <finite verb>..."`), `vague_abstract_noun` (undefined bare `structure`, `pattern`, `architecture`, exempting standard physical collocations such as `band structure`, `crystal structure`, `lattice structure`, `electronic structure`, `fine structure`, `hyperfine structure`, `multiplet structure`, `causal structure`, `interference pattern`, `diffraction pattern`), `physics_overloaded_verb` (`propagate*` outside explicit dynamics/propagator/wave/light-cone/excitation-spread context, plus `set aside`), `bare_overloaded_qualifier` (bare `symmetric` when `>= 2` distinct symmetry types coexist), **`ambiguous_spatial_backref`** *(cap `20`, pre-cap count in `counts["ambiguous_spatial_backref"]`)* flagging bare floating spatial back-references (`the results above`, `as shown below`, `discussed above`, `derived above`, `defined above`, `described below`, `summarized below`, `from above`, `see below`) lacking an explicit reference anchor (`Eq.`, `Fig.`, `Sec.`, `Table`, `Theorem`, `Lemma`, `Proposition`, `Appendix`, `\ref`, `\eqref`, `\extref`, `\cref`) in the immediate clause while exempting genuine physical/mathematical bounds and comparisons (`above the gap`, `below $T_c$`, `bounded from above by`, etc.), emitting `{"kind", "span", "location", "region", "excerpt", "detail"}`, and **`concessive_hedge_cluster`** *(cap `15`, pre-cap count in `counts["concessive_hedge_cluster"]`)* surfacing paragraphs with dense concessive pivots (`>= 3` of `however`, `although`, `though`, `yet`, `nevertheless`, `nonetheless`, `albeit`, `whereas`) or dense defensive causal chains (`>= 3` causal `because`/`since`), emitting `{"kind", "location", "region", "concessive_count", "causal_count", "matched_markers", "excerpt", "detail"}` (purely factual, zero verdicts).
   - `subscript_proliferation_clues` *(cap `40`)*: base symbols accumulating `>= 4` distinct non-trivial subscripts (excluding routine loop/site indices `i, j, k, l, m, n, 0, 1, 2`).
   - `main_theorem_arrival`: `{"location", "section", "words_before_first_theorem", "estimated_page", "early_concrete_example_before_theorem", "first_example_location", "detail"}`.
8. **`unexplained_specialist_terms`** *(cap `50`; exact pre-cap count in `structure_summary["total_unexplained_specialist_terms"]`)*: surfaces first occurrences of cross-disciplinary or eponymous mathematical-physics specialist terms outside standard graduate physics curricula (across `operator_algebras`, `algebra_number_theory`, `topology_category`, `analysis_probability`, and `math_physics_niche` — e.g., `Radon--Nikodym`, `Kaplansky`, `Casoratian`, `Gram matrix`, `Cuntz`, `Choi`, `Smith normal form`, `Noetherian`, `Hausdorff`, `ultraweakly continuous`, `PID`, `GNS`) when they appear without a nearby inline parenthetical/appositive explanation (`(...)`, `i.e.`, `namely`, `defined as`, `by ... we mean`), `\begin{definition}` environment, or adjacent defining equation within ~1 sentence. Filters out bare author surname citations (e.g., `Choi et al.~\cite{...}`), respects `.asr-rules.yaml` whitelists (`known_acronyms`, `allowed_jargon`, `allowed_compounds`), and obeys **Visibility Lens Only** (zero soft blockers or `check-build` downgrades).
   - Item schema: `{"term", "canonical", "domain", "first_location", "region", "total_count", "regions", "locations" (<=6), "explained_later_at" (null|str), "excerpt" (<=180 chars), "detail"}`.

### Layer 2 — Cold-Start Independent Reader Subagent Protocol (Simulated Human-Reader Audit)

- **Why the Drafting Session Must Not Self-Grade (Long-Context Familiarity Bias):** After multi-hour derivations or iterative drafting, the active Brain session shares deep working familiarity with advanced mathematical-physics terminology (e.g., `Gram matrix`, `PID`, `Casoratian`, `GNS`, `Radon--Nikodym`) and tacit lemmas from prior turns. That long-context familiarity bias creates a severe blind spot: the session systematically overestimates how self-contained the `.tex` manuscript actually is for an outside reader.
- **Mandatory Cold-Start Subagent Isolation Rules:**
  1. Launch a **fresh, zero-history, read-only Reader Subagent** (no file-edit tools, no prior derivation chat history, no scratchpads, no author commentary).
  2. Supply **only the manuscript `.tex` file(s)** (Main Text + optional Supplemental Material) and optionally the factual `unexplained_specialist_terms` locator list.
  3. Anchor the persona strictly to a **standard physics graduate-student baseline** (fluent in quantum mechanics, statistical mechanics, basic solid-state/QFT, linear algebra, and complex/Fourier analysis — *not* assumed to remember specialized theorems from operator algebras, commutative algebra, or algebraic topology unless defined in-text).
  4. Instruct the subagent to read **sequentially from page 1 onward without backward flipping**, outputting a factual table of: (a) undefined specialist terms / opaque eponymous theorems (`file:line`, term, what 1-clause gloss is needed), (b) implicit prerequisite leaps (Column `⑧` of the Reader-Path table) and **hollow mechanism paragraphs** (algebra translated literally into prose or `"see Appendix"` punts lacking a clear physical picture), (c) **"technically true yet reader-misleading" ambiguity traps**—including abstraction-level zig-zagging or interleaved examples, hypernym-vs-subclass contrasts (non-orthogonal qualifiers), omitted physical mediators (pseudo-causality), sloppy/over-emphasized toy equations, and physical-level/subject mismatches (microscopic conditions vs. macroscopic phases/states, operators vs. ground states/observables), and (d) **text–theorem–figure premise & boundary-condition mismatches** (including truncated partial premise subsets or specific-model symbols presented as generic inside figure labels, or shifting boundary conditions across Abstract, Main Text, and Theorem).
  5. *(Fallback when the host agent cannot spawn subagents)*: Have the author run the same read-only audit prompt in a brand-new, empty chat session containing only the `.tex` files rather than self-grading inside the derivation thread.
- **Concise Read-Only Subagent Prompt Template:**
  ```text
  You are a cold-start, read-only physics reader with zero prior context about this project.
  Read ONLY the provided .tex manuscript sequentially from Abstract through Main Text and SM,
  adopting a standard physics graduate-student baseline (standard QM, stat mech, solid-state,
  linear algebra, complex analysis; NOT niche operator-algebra / commutative-algebra / category-theory
  machinery unless defined locally). Do NOT edit any files. Return a concise table listing every:
  1. Undefined specialist/eponymous term or notation first used without an inline gloss or defining equation (file:line | term | 1-clause gloss needed).
  2. Implicit prerequisite leap or hollow mechanism paragraph lacking a clear physical picture / cognitive bridge (file:line | leap or hollow step | minimal bridge).
  3. "Technically true yet reader-misleading" ambiguity trap, abstraction-level zig-zag / interleaved example, non-orthogonal hypernym-vs-subclass contrast, omitted physical mediator, sloppy/over-numbered toy equation, or physical-level/subject mismatch (file:line | misleading passage | why a first-pass reader misreads it).
  4. Text-theorem-figure premise or boundary-condition mismatch (e.g., truncated partial premise subsets or specific-model symbols shown as generic in figure labels, or boundary conditions shifting across Abstract, Main Text, and Theorem) (file:line | mismatch | consistent statement).
  ```
- **Downstream Conservation Guarantee:** Once the author adds concise inline explanations/glosses (e.g., `normal (ultraweakly continuous)`, `a factor (a von Neumann algebra with trivial center)`, `X, namely ...`, `by X we mean ...`), Phase 2 automatically protects them via `DROPPED_TERM_GLOSS` across `check-skeleton`, `draft`, `redraft`, and `audit` (allowing smooth appositive unpacking while blocking silent drops).

### Visual & Typesetting Legibility Checklist (`render-pages`, Layer V1 + Layer V2)

```text
CLI: stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8] [--dpi 150] [--max-pages 20] [--extract-text | --no-extract-text] [--json | --no-json]
MCP: render_pdf_for_visual_review(pdf_path, out_dir, pages=None, dpi=150, max_pages=20, extract_text=True)
```

`RenderResult` includes `visual_review_protocol`, `layer_v2_checklist`, and `extracted_page_texts` (when `extract_text=True`). Check strictly for **scientific legibility and visual information architecture** (NEVER police color palettes or decorative aesthetics):
- **Layer V1 (Typesetting):**
  1. Equations, wide formulas, or tables overflowing margins / two-column boundaries;
  2. Clipped floats, distorted aspect ratios, or awkward half-empty page breaks;
  3. Illegible tiny axis ticks, subfigure labels, or math annotations;
  4. Overlapping text, curve labels, or legends obscuring plotted data;
  5. Mismatch between rendered figure labels (`(a)`, `(b)`, symbol names) and caption/main text.
- **Layer V2 (Visual Information Architecture — 8-item `layer_v2_checklist`):**
  1. `VISUAL_HIERARCHY`: top-3 core concepts/mechanisms/quantities occupy primary visual boxes/panels (not footnotes or small arrow tags).
  2. `SELF_EVIDENCE_AND_LEGEND_TAX`: schematics remain readable standalone without long captions (no unanchored orphan labels whose meaning cannot be inferred from the figure, and captions/prose avoid legend-decoding jargon such as `ringed bead`, `dashed arcs`); preserve premise alignment (never print a truncated partial subset of theorem premises in a figure label—if full conditions do not fit, use an honest general label); never display specific-model symbols inside a general schematic as if generic (label concrete worked examples explicitly as examples); and provide a clear visual reading entry point on complex schematics.
  3. `MINIMAL_DATA_FOCUS`: numeric plots do not crowd primary curves with flat near-zero baselines or redundant scatter better stated in 1 sentence.
  4. `CROSS_PANEL_ENCODING_CONSISTENCY`: visual encoding and layout accurately match physical/logical roles across all subpanels and branches (consistent open/filled markers, dashed/solid styles, row-order, clear visual separation between adjacent subpanels, and legible visual hierarchy); preserve **intermediate-vs-final encoding separation** in stepwise derivation or proof-by-contradiction diagrams (unresolved intermediate branches do not borrow visual encoding reserved for final outcome states—settle outcome categories at terminal endpoints to prevent premature conclusion leakage); and maintain **cross-step example continuity** without silently swapping the worked example object mid-way.
  5. `FLOWCHART_GRAMMAR_AND_CLUTTER`: decision nodes use standard diamond shapes rather than plain rectangles or heavy double black borders; `Yes`/`No` decision branches must lead to logical consequences or operational next steps—never hang illustrative examples directly at decision endpoints (place examples in separate labeled sideboxes/callouts); stepwise nodes/panels use **action-oriented step labels** naming concrete actions rather than vague abstract terms (with any `Step 1/2/3` framing matching explicit input–operation–output in text) under a **single numbering hierarchy** (avoid stacking `(a)(b)(c)` + multiple `Step` counters + `First/Second`); all diagram branches achieve 100% theorem-label coverage (no branch silently omitting its theorem reference); and figure panels avoid clutter such as embedded author-year citations or `SM Sx` tags.
  6. `SLOT_VALUE_AND_INLINE_FIT`: each figure serves a single clear purpose (avoiding large overlapping redundancy across figures), two-column figure slots depict core mechanisms or primary data rather than formula-level table/ladder repetition, and compact examples fit unnumbered single-column inline diagrams.
  7. `AXIS_AND_CALLOUT_ALIGNMENT`: top phase-bar x-axes align pixel-for-pixel with the main panel, single-point callouts anchor to true plotted coordinates, and floating scatter banners are properly calibrated.
  8. `FIRST_PAGE_ANCHOR_CHECK`: check whether a key definition or overview inline figure slipped off page 1 onto page 2 by a few lines, and check **Abstract ↔ Fig. 1 visual-abstraction alignment** so a reader skimming Abstract + Fig. 1 gets a coherent first-pass loop.

### Phase 1.5 — Pre-Draft Physics Causality, Scope, Ergonomics & Focus Gate (Brain-Owned)

Run **BEFORE** extracting any Skeleton IR or locking a paragraph into Phase 2 zero-drift drafting:
1. **(a) Physical Causality, Mediator Continuity, Orthogonal Qualifiers, Subject Precision & Attribution:**
   - Check symmetry definitions: Hamiltonian commutation defines a symmetry (`[H, U] = 0`), **not** "swapping/exchanging sites yields a symmetry".
   - Check symmetry breaking/reduction direction: a uniform symmetry **breaks down to** / is reduced to a modulated symmetry, **not** "expands into" a modulated symmetry.
   - Check **physical-level, mediator & orthogonal-qualifier precision**: distinguish microscopic conditions from the macroscopic phases or ground states they constrain or obstruct; attribute phase properties to states or observables rather than directly to Hamiltonian operators; never omit the physical mediator between cause and effect (no pseudo-causality); and contrast mutually exclusive subclasses using same-level orthogonal terms (never contrast a hypernym against one of its subclasses).
   - Check **objective attribution, achieved-result framing & claim precision**: describe independent prior work faithfully on its own terms (zero retroactive attribution); distinguish identifying an open gap from claiming prior work is wrong; avoid underselling verbs when relaxing core assumptions; state established results in decisive achieved-result framing (not future-direction phrasing); and enforce accurate claim plurality/exclusivity (`one of our main results`, plural families from general frameworks, avoid bare `the + superlative` subjects).
   - Check causal arrows and logical modality (`implies` vs `is equivalent to`, necessary vs sufficient, and conditional existence `if it exists`).
2. **(b) Mathematical Object Precision, Cognitive Bridge, Abstraction-Level & Formula Discipline:**
   - Never conflate a single-quasiparticle variational excitation upper bound `$E_{\mathrm{QP}}(0)$` with the exact bulk/spectral gap, a degenerate multiplet with isolated minima, or an obstruction/no-go theorem (`forbids`) with an existence guarantee.
   - **Cognitive bridge & anti-hollowing**: anchor technical main text in the community's shared classical framework first, state the new constraint/ingredient and each logical step's payoff, and delegate multi-page algebraic details to the Appendix/SM with exact equation references rather than transcribing algebra verbatim or punting hollowly to `"see Appendix"`; never leave a mechanism paragraph without a clear physical picture (either convey the picture or just state the theorem).
   - **Abstraction-level consistency, complete examples & short-paper pacing**: lock one abstraction level per paragraph/diagram (no zig-zagging between general statements and one-off special cases), finish each worked example end-to-end before starting the next (no interleaving), and avoid repetitive forward-teasing of upcoming theorems/corollaries in short Letters (place corollaries right after their parent theorems).
   - **Formula precision & numbering discipline**: write standard/model equations accurately in one step instead of patching sloppy equations with obscure prose; distinguish universal core equations from toy notation-introducing equations (keep the latter inline or unemphasized so repeated `\eqref` does not invite over-generalization).
   - Check **"technically true yet reader-misleading" ambiguity traps** and **text–theorem–figure premise & boundary-condition consistency** (never print a truncated partial subset of theorem premises or specific-model symbols as generic in a figure label; keep boundary conditions consistent across Abstract, Main Text, and Theorem; keep Main Text focused on one clean primary setting with secondary variants in Discussion/Appendix).
   - **`ANALOGY_OBJECT_CHECK`**: for any prose bridge (`correspond to`, `analogous to`, `for instance`, `the three ... are the ...`), verify LHS and RHS are genuinely the same mathematical object (never equate distinct objects by a count coincidence).
   - **`SCOPE_MISREADING_STRESS_TEST`**: on `setup` / `result` / `theorem` / `definition` paragraphs (surfaced in `check_skeleton_drift.phase15_flags` and `mentor_lint --role setup|result|theorem`), clarify model-class or symmetry scope **only where a skimming reader could misread the scope** (never clutter already-unambiguous prose with premature qualifiers), pairing abstract claims with a concrete or counter-stereotype example (`e.g.`, `for instance`, concrete `$H$`) when helpful.
   - **`THEOREM_SELF_CONTAINMENT`**: verify key physical qualifiers (`local`, primitive unit cell vs supercell scope, conditional existence `if it exists`), back-references to defining equations/overview figures, and trim redundant modifiers inside theorem/result statements.
   - **`MOTIVATION_BRIDGE_AND_RECIPE`**: open technical derivations with a concise **statement of purpose in body prose** (not a blunt question; prefer a two-beat method-then-result pivot when bridging from setup to results), give numbered steps for existence constructions, and map `Example 1..k` 1-to-1 onto theorem clauses.
3. **(c) `NOTATION_ERGONOMICS_CHECK`, `PROGRESSIVE_DISCLOSURE_AUDIT`, Acronym, Citation & Jargon Cleanup:**
   - **`PROGRESSIVE_DISCLOSURE_AUDIT`**: inspect `progressive_disclosure_clues` (*result → roadmap → explicit mechanism* gradient), hoist/defer Abstract proof-machinery details when they obscure the main physics claim, and respect the Anti-Pop-Sci Floor via `.asr-rules.yaml` `abstract_core_symbols`.
   - **`NOTATION_ERGONOMICS_CHECK`**: inspect the Top-5 core symbols for abstract single-letter symbols masking named transforms, review `notation_ergonomics_clues` (`TAUTOLOGICAL_ACRONYM_SYMBOL`, `ADJACENT_UPRIGHT_OPERATORS`, `AMBIGUOUS_SUBSCRIPT_HINT`) and `figure_abbr_clues`, verify complete index/representation conventions and **slot-unique notation** (globally unique semantic roles for subscript/superscript/argument slots), and avoid repurposing canonical field symbols for unrelated objects.
   - **Acronym & citation hygiene**: inspect `redundant_acronym_redefinition` (flagging body-to-body re-expansions where `from_abstract: false`) and `stacked_acronyms`; keep Introduction citations focused on shared premises and foundational works, move cross-paradigm connections to Discussion with clear scope limits, and check arXiv preprints for published updates before submission.
   - Remove remaining `non_academic_jargon` (R12), `internal_shorthand` (R13), and non-standard `coined_physics_term` (`COINED_PHYSICS_TERM`) across Main Text and SM, harmonize `sm_notation_divergences`, and record deprecated phrases in `paper_context.json` (`approved_rephrases`) or `.asr-rules.yaml` (`banned_phrases`).
4. **(d) Narrative Focus, Defensive-Hedge Pruning, Gap Protection & `[weight: ...]` Two-Step Workflow:**
   - **Abstract / Intro Gap Statement Guardrail:** When trimming or pruning, the literature **Gap Statement** anchoring paper significance must **NEVER** be marked `cut_candidate`.
   - Flag & trim **`MICRO_BRANCHING_IN_MOTIVATION`** (non-load-bearing `extend or replace` / `either ... or ...` hedges in motivation/abstract contexts) and **`UNANCHORED_DEFENSIVE_HEDGE`** (isolated `This ... is distinct from ...` / `Unlike ...` reviewer-warding clauses lacking a citation/section anchor), and inspect factual `concessive_hedge_cluster` and `ambiguous_spatial_backref` clues in `reader_path_clues` (replacing bare floating `above`/`below` references with explicit `Eq./Fig./Sec.` anchors and rewriting defensive concessive/causal chains as equal-footing coordination).
   - **Two-Step `[weight: core | context | cut_candidate]` Pruning Workflow (Worked Example):**
     1. *Triage*: Brain tags bullets `[weight: core]`, `[weight: context]`, or `[weight: cut_candidate]`:
        ```text
        [ROLE] intro
        [POINTS]
        - [rigor: literature] [weight: core] Longer-range interactions induce spatially modulated symmetries~\cite{Sala2022}.
        - [rigor: context] [weight: cut_candidate] Note that this symmetry class is distinct from fermionic classifications.
        ```
     2. *Confirm & Prune BEFORE `check-skeleton`*: Author confirms deleting `cut_candidate` bullets; Brain updates **both** `original` and skeleton (`prune_skeleton_cut_candidates(skeleton)`), then runs `stylus check-skeleton` (any unpruned `cut_candidate` warns `unpruned_cut_candidates:N` in `SkeletonCheckReport`).
     3. *Zero OOD Guarantee*: `mask`, `validate`, `check-skeleton`, `draft`, `redraft`, `draft-batch`, and `audit` all strip `[weight: ...]` tags deterministically before masking or prompting Comet-4.1.

### `paper_context.json` Structure

Exported by `stylus scan-paper main.tex [--sm supplement.tex] --export-context paper_context.json` and refreshed after each edited section:

```json
{
  "defined_symbols": ["H", "L", "\\Delta"],
  "known_acronyms": ["MPS", "DMRG", "LSM"],
  "approved_rephrases": {
    "interaction's geometry": "spatial support of a single interaction",
    "algebraic decay": "power-law decay"
  },
  "banned_phrases": ["new mechanism", "for the first time"],
  "allowed_jargon": ["protocol"],
  "abstract_core_symbols": ["\\Delta"],
  "tone_rules": {
    "allow_questions_in_abstract": true,
    "allow_questions_in_intro": true,
    "allow_questions_in_body": false,
    "allow_questions_in_captions": false
  },
  "symbol_decay": {
    "main_words": 250,
    "main_sections": 2,
    "sm_words": 500
  },
  "canonical_glossary": {
    "excitation gap": { "symbol": "\\Delta", "aliases": ["spectral gap", "energy gap"] }
  },
  "sm_divergent_symbols": ["B_m"],
  "detected_non_academic_terms": ["benchmark", "pipeline"]
}
```
*(In `paper_context.json`, `canonical_glossary` aliases automatically merge into `preferred_terms` and `approved_rephrases`, enforcing retired aliases during Phase 2 `draft`/`redraft`/`audit`.)*

---

## 3. Skeleton IR, Fidelity-Tiered Style-First, Guided Redraft & Batch SM

### Full Paragraph Skeleton IR Template

```text
[ROLE] abstract | intro | setup | derivation | result | discussion
[TRANSITION] (optional) 1-line link from the preceding paragraph.
[POINTS]
- [rigor: proof|derivation|numerical|conjecture|literature|definition|context] Atomic claim with role-anchored LaTeX and transparent locks, e.g. [[Lieb--Schultz--Mattis]] constraint for Hamiltonian $H = \dots$ at [[linear system size]] $L$, Eq.~\eqref{eq:1}, Ref.~\cite{wen1990}.
[CONDITIONS]
- Concise physical regimes, symmetries, boundary conditions, or limits (e.g., [[C1S2]] phase, finite [[coherence]] length).
[CAVEATS]
- (optional) Open obligations, finite-size/sampled caveats, unproved assumptions.
[LOCKED_TERMS]
- (optional alternative/supplement to inline [[...]] markers, one exact canonical term per bullet)
```

### Detailed Skeleton Contract Rules

1. **Zero hidden facts & honest `[rigor: ...]` tags**: never label a `derivation`, `numerical`, or `conjecture` point as `proof`.
2. **Keep primary symbols and load-bearing conditions inside `[POINTS]`**: on math-dense paragraphs (10+ math spans), weave primary symbols and relational conditions (`$N \mid L$`, `$L > 2m+2$`) into `[POINTS]` and keep `[CONDITIONS]` brief so the 12B Brush does not drop trailing placeholders.
3. **Vary grammatical role anchors naturally**: pair each LaTeX object with a crisp 1–2 word role noun (`Hamiltonian $H$`, `bulk gap $\Delta$`, `Eq.~\eqref{eq:1}`).
4. **No duplicate entities**: never repeat the same raw `$...$` / `\cite{}` / `\eqref{}` across `[POINTS]` and `[CONDITIONS]`.
5. **Apply macro & Phase 1.5 cleanups inside the skeleton**: unpack coined hyphen compounds, remove R12/R13 jargon/shorthand, and apply approved rephrases in the skeleton itself.
6. **Dense-proof modality, precision predicates & multi-citation hygiene**:
   - Keep weak/contingent negation modality (`need not`, `may fail to`, `does not necessarily`) strictly distinct from strong negation (`no longer`, `does not`, `cannot`) and preserve high-precision mathematical/algebraic predicates (`factors through`, `extends uniquely to`, `excludes`/`forbids`, `forces`/`fixes`, `guarantees`/`implies`, `spans`, `converges to`, `commutes with`, `is quasi-equivalent to`) and qualifiers (`irreducible`, `faithful`, `primitive`, `unital`, `injective`, `normal`, `simple`, `full rank`, `finite-rank`, `trivial center`).
   - Keep every `\cite[...]{...}` / `\ref{...}` / `\eqref{...}` tightly bound to its exact atomic claim inside `[POINTS]` — **never** float citations into `[CONDITIONS]` or merge distinct cited claims into a single bullet. On ultra-dense multi-citation proof paragraphs, split the paragraph into logical sub-steps before drafting so Comet never swaps citations across clauses.
   - Preview all active locks, built-in guarded precision predicates, auto-extracted premises, and per-clause citation/ref anchors beforehand via `stylus inspect-locks draft.tex [--rules .asr-rules.yaml] [--no-json]`.

### Pre-Draft Skeleton Overload Gate (`stylus check-skeleton` / `check_skeleton_draft`)

Before sending a skeleton to Comet 4.1, `check_skeleton_drift(..., profile="prl_main", strict_density=False)` computes `density_assessment` (bullets, estimated reading words, placeholders, distinct new/active symbols vs `prl_main` / `sm_appendix` / `abstract` caps):
- **`recommended_action`**: `keep` (within budget) | `prune_cut_candidates` (overload disappears once `[weight: cut_candidate]` bullets are pruned, or `[ROLE] abstract` where paragraph splitting is forbidden: `split_allowed: false`) | `split_paragraph` (outputs bullet-level `suggested_split` partitioning `[POINTS]` into `paragraph_1_bullets` vs `paragraph_2_bullets` and routing `[CONDITIONS]`/`[CAVEATS]` by symbol affinity, with global items in `shared_conditions_or_caveats`).
- **Advisory by default, opt-in hard gates**: default `strict_density=False` keeps `passed: true` and appends `skeleton_overload:<action>` to `warnings`. Passing `--strict-density` / `strict_density=True` escalates **unprunable** overload (`overload_reasons_after_prune` non-empty) to `hard_errors` (exit code `2`), while still allowing prunable-only skeletons (`overload_reasons_after_prune == []`) to pass with an advisory prune warning. Passing `--strict-alerts` / `strict_alerts=True` additionally escalates any HIGH-severity `drift_alerts` (weak-vs-strong `NEGATION_SHIFT`, precision-verb `CONCEPT_SUBSTITUTION`, algebraic `DROPPED_CONDITION`, project `MISSING_LOCKED_TERM`, or citation swap/detachment `ENTITY_BINDING_SHIFT`) to `hard_errors` (`high_drift_alert:<CODE>`, exit code `2`).

### Transparent Term Locking (`[[...]]`, `[LOCKED_TERMS]`, `--locked-term`), Project Locks & Auto-Premise Locking

- Wrap exact proper nouns, model/class identifiers, and precision physics qualifiers **outside** `$...$` math in `[[...]]` (e.g., `[[Lieb--Schultz--Mattis]]`, `[[linear system size]]`, `[[coherence]]`, `[[C1S2]]`), list them in `[LOCKED_TERMS]`, or pass repeatable `--locked-term "TERM"` / `locked_terms=[...]`.
- **Project-Level Extensible Locking (`.asr-rules.yaml` `locked_terms` & `locked_predicates`):** Define project-wide verbatim `locked_terms` and inflection-safe `locked_predicates` (string or `{term, forms, forbid_substitutes}`) in `.asr-rules.yaml`. Both are **source-scoped** — they activate automatically on any paragraph/skeleton where the term or predicate appears (0 false positives on unrelated paragraphs) and propagate through `paper_context.json`, `check-skeleton`, `draft`, `redraft`, `draft-batch`, `audit`, and all matching MCP tools. Inspect active locks on any paragraph with `stylus inspect-locks [FILE]`.
- **Auto-Premise Locking (`--auto-lock-premises`, default `True`):** Stylus automatically calls `extract_mandatory_premises(original or skeleton)` to lock high-precision qualifiers present in the skeleton — including weak-negation modality (`need not`, `may fail to`, `does not necessarily`, `may not`, `not always`), **conditional-existence clauses** (`if it exists`, `if they exist`, `when it exists`, `whenever it exists`, `provided it exists`, `assuming it exists`, `should it exist`, and general noun-inserted equivalents such as `if such a <noun> exists` / `if a <noun> exists`), algebraic qualifiers (`irreducible`, `faithful`, `primitive`, `unital`, `injective`, `surjective`, `bijective`, `normal`, `simple` eigenvalue/algebra, `full rank`, `invertible`, `finite-rank`, `quasi-equivalent`, `bounded`, `trivial center`), unique technical predicates (`factors through`, `extends uniquely to`, `anticommutes`), and regime/bound cues (`multiplicity-free`, `square-free`, `frustration-free`, `translation-invariant`, `reflection-invariant`, `single-quasiparticle`, `upper bound`, `lower bound`, `variational`, `multiplet`, `whenever`, `if and only if`, `thermodynamic limit`) — surfaced in `auto_locked_premises`. Matching is equivalence-aware (`need not` ↔ `does not necessarily`, `if it exists` ↔ `if such a state exists` / `when it exists` / `provided it exists`, `quasi-equivalent` ↔ `quasi-equivalence`, `irreducible` ↔ `irreducibility`, `extends uniquely to` ↔ `admits a unique extension to`), preventing false rejections on fluent academic rewrites.
- **Forbidden Terms (`--forbidden-term` / `forbidden_terms`):** Automatically populated from `banned_phrases` and `approved_rephrases` keys whenever `--context` or `--rules` is supplied; any hit demotes the candidate to Tier 2 (`forbidden_term:<term>`).
- **Pre-Brush stripping & Post-Brush canonical restoration:** Stylus strips `[[...]]` to plain English before masking/prompting (zero OOD bracket tokens), restores canonical spelling/dashes post-generation (`canonical_restorations`), flags absences in `repair_needed` (`missing_locked_term:<term>`), and hard-enforces them in `audit` (`MISSING_LOCKED_TERM`).

### Fidelity-Tiered Style-First Ranking & Native `### PREV_END` Continuity (`stylus draft`)

Under Stylus v5.3.0, candidates are sorted by **`(fidelity_tier, style_penalty, adjacent_4gram_repeats, len(warnings), not is_clean, candidate_index)`** (within **Tier 0**, apply [`fluency_constitution.md`](fluency_constitution.md) and `configs/advisor_fluency_constitution.md` to pick the single clearest, most natural, non-flat physics voice):
- **Tier 0 (`fidelity_tier == 0`)**: zero missing/extra placeholders, zero missing locked terms, `high_drift_count == 0`, zero forbidden term hits, zero `prev_bleed_overlap` / `inert_prev_token_leak`, zero syntax repairs needed. Within Tier 0, pure PRL/PRB voice (`style_penalty`, which penalizes long parentheticals at `1.50×`, stacked short prose parentheticals `max_sentence_parens >= 2` / `prose_paren_count >= 3`, `>40w` compound sentences, semicolon/paired em-dash cramming, and `+0.35×` per cross-paragraph boundary collision) ALWAYS wins.
- **Tier 1 (`fidelity_tier == 1`)**: syntax-only repair (`dmath_as_ref`, `bare_ref_parens`) with `high_drift_count == 0` and zero dropped placeholders/locked terms/forbidden hits/prev bleed.
- **Tier 2 (`fidelity_tier == 2`, `needs_redraft: true`)**: any missing placeholder, missing locked term, high-severity drift alert (`drift:<code>`), forbidden term hit (`forbidden_term:<term>`), verbatim preceding-paragraph bleed (`prev_bleed_overlap:<N>` for ≥4 overlapping non-skeleton 5-grams), or leaked inert continuity tag (`inert_prev_token_leak:<TOK>`). A smoother Tier-2 candidate NEVER outranks a Tier-0 candidate.
- **Native Comet 4.1 `### PREV_END` Continuity (`--prev-paragraph` / `--prev-file` / `prev_paragraph`):** Extracts the trailing 1–2 sentences (up to 65 words) of the preceding paragraph and replaces its math/citations/refs/macros/numbers with inert unnumbered tokens (`<EXPR>`, `<CITE>`, `<REF>`, `<TERM>`, `<NUM>`) inside a `### PREV_END` header so Comet 4.1 writes natural paragraph-to-paragraph transitions with zero entity-ID pollution.
- **Response metadata**: `prev_end`, `tier0_count`, `early_stopped`, `redraft_rounds_run`, `redraft_reason`, `auto_locked_premises`, `missing_premises_summary`, plus per-candidate `fidelity_tier`, `high_drift_count`, `drift_alerts`, `needs_redraft`, `round_index`.

### HARD BAN on Parenthetical Patching & Guided Redraft (`stylus redraft` / `redraft_latex_paragraph`)

- **Minimal-Span Surgical Repair** is strictly limited to punctuation, ref wrappers, or tiny typos (**≤3 words, ZERO new `(...)` parentheticals**).
- **NEVER** stuff dropped conditions/premises/quantifiers into manually added `(...)` parentheses.
- Whenever `draft` returns `tier0_count == 0` / `needs_redraft: true` (or `audit` returns `fidelity_passed: false` / non-empty `missing_premises`), invoke guided redraft (**回炉重排**):
  ```bash
  stylus redraft --input skeleton.txt \
    --missing-premise '$N \mid L$' \
    --missing-premise 'multiplicity-free' \
    --original draft.tex \
    --prev-file prev.tex \
    --forbidden-term 'bulk gap' \
    --style prl --n 4 --seed 1042
  ```
  Stylus deterministically folds `missing_premises` directly into `[POINTS]` (`inline_missing_premises_into_skeleton`, zero OOD tags) and re-flows the paragraph natively through Comet with `forbidden_terms` enforced. On `stylus draft` / `draft_latex_paragraph`, `auto_redraft=True` (default) also triggers 1 automatic redraft round if round 1 yields zero Tier-0 candidates.

### 8 GB Single-GPU Throughput & Batch Drafting (`stylus draft-batch` / `draft_latex_batch`)

- **Dynamic `n_predict`**: bounds per-request token budget from masked skeleton length up to `sampling.max_tokens` so short SM paragraphs never occupy a GPU slot for 640–768 tokens.
- **Adaptive Waves (`--adaptive-waves`)**: samples `wave_size=2` first; if ≥1 clean Tier-0 candidate lands with `style_penalty <= 1.5` and `long_parenthetical_count == 0`, sets `early_stopped: true` and skips Wave 2.
- **Bounded-Concurrency Batch Drafting (`stylus draft-batch`)**: reads a JSON array (`[...]`), JSON object (`{"items": [...]}`), or JSONL file where each item is:
  ```json
  {
    "item_id": "sm_sec2_p1",
    "skeleton": "[ROLE] derivation\n[POINTS]\n- ...",
    "original": "Optional raw LaTeX paragraph...",
    "prev_paragraph": "Optional preceding LaTeX paragraph for ### PREV_END continuity...",
    "style": "prb_prx",
    "locked_terms": ["multiplicity-free"],
    "must_preserve": ["$N \\mid L$"],
    "forbidden_terms": ["benchmark"],
    "max_words": 180
  }
  ```
  Defaults concurrency to `max(1, parallel_slots // wave_size)` (so 2-slot 8 GB GPUs never self-queue 4 requests into `ReadTimeout`, with an event-loop `Semaphore(parallel_slots)` and dynamic `>= 240s` local read timeout), routes short bridge paragraphs (<50 prose words) to 1 wave, and records per-item results without aborting the batch on single-item failures.

### Multi-Adapter Serving (No Retraining Required)

- **Mixed-Adapter Best-of-N (`--mix`)**: pass `--mix prb_prx:2,prl:2` (or `--mix prb_prx,prl` to split `--n` evenly, or configure `mix_styles:` in `configs/styles.yaml`) to sample concurrently across **`Comet-4.1-Prelude`** (`prl`) and **`Comet-4.1-Fugue`** (`prb_prx`) in one call; `adapter_label` marks each candidate's source adapter.
- **Runtime Additive Multi-LoRA (`lora_adapters`)**: define a virtual profile under `styles:` in `configs/styles.yaml`:
  ```yaml
  prl_prb_blend:
    display_name: "PRL + PRB/PRX Additive Blend"
    description: "Runtime additive LoRA blend combining Comet-4.1-Prelude and Comet-4.1-Fugue."
    lora_adapters:
      - { id: 0, scale: 0.5 }
      - { id: 1, scale: 0.5 }
  ```
  `llama-server` evaluates `s1*B1*A1*x + s2*B2*A2*x` per request with zero cross-terms and zero duplicated GGUFs in VRAM.

---

## 4. Cross-Step Audit (`stylus audit`) & Build Gate (`stylus check-build`)

### All 15 Deterministic `drift_alerts` (9 v4.3 High-Risk Blockers + `DROPPED_TERM_GLOSS` + 5 Medium Advisories)

| Alert | Severity | Trigger / Action |
|---|---|---|
| `NEGATION_SHIFT` | **high** *(hard-block)* | Polarity, negation, or **weak-vs-strong negation modality** shifted between original and candidate *(distinguishes weak/contingent negation `need not`, `may fail to`, `does not necessarily`, `may not`, `not always` from strong negation `no longer`, `does not`, `cannot`, `never`, `fails to`; allows equivalent weak paraphrases like `need not cancel` ↔ `does not necessarily cancel`, plus closed-up `non<stem>` ↔ `non-<stem>` and `non-<adj>` ↔ `not <adj>`)* |
| `QUANTIFIER_SHIFT` | **high** *(hard-block)* | Count-aware quantifier drop or mismatch (`all`, `every`, `each`, `some`, `unique`, `only`, `sufficient`, `necessary`; `each other` and weak-negation idioms `not always`/`not necessarily` exempted) |
| `DROPPED_CONDITION` | **high** *(hard-block)* | Regime, limit, divisibility (`divides`/`modulo`), `whenever`/`iff`, **conditional-existence clauses** (`if it exists`, `if they exist`, `when it exists`, `whenever it exists`, `provided it exists`, `assuming it exists`, `should it exist`, `if such a <noun> exists` / `if a <noun> exists` — equivalence-safe across paraphrases, hard-blocking silent deletion and surfacing in `missing_premises`), variational bound, spectral qualifier (`multiplicity-free`, `frustration-free`, etc.), or **algebraic/operator-algebra qualifier** (`irreducible`, `faithful`, `primitive`, `unital`, `injective`, `surjective`, `bijective`, `normal`, `simple` eigenvalue/algebra, `full rank`, `invertible`, `finite-rank`, `quasi-equivalent`, `bounded`, `trivial center`, `factors through`, `anticommutes`, `annihilates`; inflection/nominalization-safe) omitted |
| `DROPPED_TERM_GLOSS` | **high** *(fidelity-blocker)* | Author-written inline term gloss (`normal (ultraweakly continuous)`, `a factor (a von Neumann algebra with trivial center)`, `X, i.e., ...`, `X, namely ...`, `by X we mean ...`, `X is defined as ...`) silently dropped during `check-skeleton`, `draft`, or `audit`. Smoothly unpacking parentheses into appositive clauses or equivalent wording passes cleanly; dropped glosses feed directly into `missing_premises` / `missing_premises_summary` for guided `stylus redraft` (`redraft_latex_paragraph`) |
| `CERTAINTY_INFLATION` | **high** *(hard-block)* | Unnegated epistemic inflation (negation-aware: `"suggests---but does not prove---that"` produces **zero** false alarms) |
| `SIGN_OR_BOUND_SHIFT` | **high** *(hard-block)* | Sign, inequality direction, or bound qualifier changed *(strips inert `<EXPR>`/`<CITE>` tags before counting `<`/`>`)* |
| `MISSING_LOCKED_TERM` | **high** *(hard-block)* | A `[[...]]` / `[LOCKED_TERMS]` / `--locked-term` term or source-scoped `.asr-rules.yaml` `locked_terms` / `locked_predicates` entry is absent |
| `MISSING_MATH_QUALIFIER` | **high** *(hard-block)* | Math-prefixed hyphen compound (e.g. `$\tau$-invariant`, `$G$-symmetric`, `$\mathbb{Z}_2$-odd`) dropped and not unpacked nearby |
| `CONCEPT_SUBSTITUTION` | **high** *(hard-block)* | High-precision physical object or **mathematical/academic predicate verb** replaced with a conflicting/weaker substitute (count-aware & inflection-safe: `factors through` → `depends on`/`passes through`, `extends uniquely to` → `maps to`/`induces`, `quasi-equivalent` → `unitarily equivalent`/`isomorphic`, `forces`/`fixes` → `favors`/`suggests`/`influences`, `excludes`/`forbids`/`precludes`/`rules out` → `suppresses`/`disfavors`/`reduces`, `guarantees`/`implies`/`entails` → `suggests`/`indicates`/`supports`, `spans` → `covers`/`generates`/`lies in`, `converges to` → `approaches`/`approximates`, `commutes with` → `preserves`/`stabilizes`, `cancels` → `suppresses`, `preserves`/`stabilizes` → `breaks`/`affects`, `obeys`/`satisfies` → `approximates`/`violates`, `supported in` → `localized near`, `implemented by` → `approximated by`, plus `.asr-rules.yaml` `locked_predicates` `forbid_substitutes` and variational bound → bulk gap / multiplet → minima / obstruction → existence / sufficiency ↔ necessity) |
| `ENTITY_BINDING_SHIFT` | **high** *(hard-block)* | Exclusive math/number anchors cross-wired across sentences (e.g., `$\chi=128$` paired with `$E_2$` instead of `$E_1$`), OR **citation/reference claim misbinding** — cross-sentence swap, intra-sentence clause swap, or citation/ref sliding onto a different claim (tracks `\cite[...]{...}` pinpoint theorem/prop args & `\ref`/`\eqref` across `check-skeleton`, `draft`, `redraft`, and `audit`; 0 FP when clauses reorder *together with* their own citations) |
| `PAREN_PATCH_REGRESSION` | medium | Candidate adds more long/conditional parentheticals `(...)` than original — use `stylus redraft` instead |
| `DENSITY_REGRESSION` | medium | Advisory diagnostic when candidate crosses readability caps relative to original (merged `>cap` sentence with `+8w` jump, `>=2` parens/sent, Track 1 `+2` load & `+1.5/100w`, or Track 3 `+2` prose load & `+2/100w`; PRL prose tightening with conserved symbols never false-triggers). Reported alongside `density_comparison` (`original`, `candidate`, `delta`, `verdict: improved \| neutral \| regressed`). |
| `INERT_PREV_TOKEN_LEAK` | medium *(also sets `hard_passed=False`)* | Candidate leaked inert `### PREV_END` continuity tags (`<EXPR>`, `<CITE>`, `<REF>`, `<TERM>`, `<NUM>`) |
| `MISSING_TERMS` | medium | Significant technical term dropped *(automatically exempts `approved_rephrases` in `paper_context.json` and `non-<stem>` ↔ `not <stem>`)* |
| `DEPRECATED_TERM_RETAINED` | medium | An `approved_rephrases` source phrase was still retained in the candidate |

### `fidelity_passed`, `missing_premises` & `claim_checklist` Verification

- `AuditReport` returns `hard_passed`, `fidelity_passed` (`hard_passed and high_alert_count == 0`), `high_alert_count`, and `missing_premises` (deduplicated list of dropped math conditions, locked terms, math qualifiers, and condition cues ready to feed directly into `redraft_latex_paragraph` / `stylus redraft`).
- MCP `audit_latex_rewrite` defaults to `strict_alerts=True` (high-severity alerts hard-block `hard_passed` / `fidelity_passed`). CLI `stylus audit` supports `--strict-alerts` (exit code `2` on high drift) and highlights `fidelity_passed: False` with a `stylus redraft` recommendation.
- Every sentence (`S1..Sk`) and skeleton point (`P1..Pm`) in `claim_checklist` MUST be classified as `ENTAILED | STRENGTHENED | INVERTED | DROPPED | INVENTED`. Accept **ONLY** at **100% `ENTAILED`** with `hard_passed: true` and `fidelity_passed: true`.

### Compile-Loop Regression Gate (`stylus check-build`)

- **Default `--log-only` (`run_build=False`)**: instant, side-effect-free `.log` regression parsing.
- **Active compile `--run-build` (`run_build=True`)**: runs detected TeX engine (`latexmk` > `pdflatex` > `xelatex` > `lualatex`, configurable via `--engine`).
- **PRL length check**: pass `--page-limit 4` (`page_limit=4`) to flag `page_limit_exceeded`.
- **External Ref Binding & Bundle Freshness (`EXTREF_BINDING_AND_BUNDLE_FRESHNESS`)**: automatically verifies `\declareexternalref{label}{val}` and `\extref{label}` against compiled `*.aux` `\newlabel` entries (`orphan_external_ref`, `external_ref_value_mismatch`, `undeclared_extref`, with a `partner_aux_missing` guardrail when a partner `.tex` has not been compiled yet) and flags stale `submission/*_arxiv.tex` / `submission/figures/*` bundles (`stale_submission_bundles`, escalating `"ok"` to `"warnings"`).
- **Hygiene & Combined PDF Navigation Visibility (`--combined-pdf`, `PLACEHOLDER_AND_DANGLING_PROSE_REF`):** always attaches `hygiene_observations` (unfilled placeholders and SM cross-doc prose refs checked against main headings) and, when `--combined-pdf <path>` (`combined_pdf` in MCP) is passed, inspects merged PDF links & bookmarks via PyMuPDF (`combined_pdf_navigation`: `page_count`, `bookmark_count`, `toc_max_depth`, `invalid_toc_entries`, `valid_goto_links`, `named_links`, `uri_links`, `out_of_range_links`, and factual `observations` flagging e.g. 0 bookmarks or 0 valid `LINK_GOTO` links from naive `insert_pdf()` merging). **Never** degrades `compiled_ok` or `status`.
- **Reported fields**: `status` (`ok | warnings | failed | log_missing | engine_missing`), `errors`, `undefined_refs`, `undefined_citations`, `multiply_defined_labels`, `overfull_hboxes` (`>= overfull_threshold_pt`, default `5.0` pt), `external_ref_issues`, `stale_submission_bundles`, `hygiene_observations`, `combined_pdf_navigation`, `page_count`, `page_limit_exceeded`, and `suggested_render_pages` (feed directly to `stylus render-pages --pages <pages>`).

---

## 5. Complete CLI Flag Reference

```bash
# Onboarding, Weights & Agent Integration
stylus setup [--non-interactive] [--agent auto|claude|antigravity|codex|cursor|copilot|windsurf|opencode|generic|all] \
  [--scope user|project] [--workspace DIR] [--backend auto|local|colab|hf_space|phase1_only] \
  [--quant auto|Q4_K_M|IQ4_XS|Q3_K_M] [--with-mcp | --no-mcp] [--download | --no-download] [--force] [--dry-run] [--json | --no-json]
stylus download-models [--quant auto|Q4_K_M|IQ4_XS|Q3_K_M] [--dry-run] [--json | --no-json]
stylus install-agent [--agent auto|claude|antigravity|codex|cursor|copilot|windsurf|opencode|generic|all] \
  [--scope user|project] [--workspace DIR] [--with-mcp | --no-mcp] [--force] [--dry-run] [--json | --no-json]

# Environment & Serving
stylus detect-env [WORKSPACE] [--no-check-server] [--json | --no-json]
stylus styles [--json]
stylus serve [--preset default|12gb|8gb|apple-16gb|cpu] [--device Vulkan0] [--n-gpu-layers 36] [--model PATH] [--port 8080] [--dry-run]
stylus serve-cmd [--preset default|12gb|8gb|apple-16gb|cpu] [--device Vulkan0] [--n-gpu-layers 36] [--shell auto|posix|powershell] [--model PATH]
stylus colab-serve start|tunnel|status|cmd|stop [--gpu T4|L4] [--transport auto|ssh|exec_bridge] [--no-json]

# Phase 1 — Whole-Manuscript Review (Zero GPU, Main + Appendix + SM)
stylus scan-paper main.tex [--sm supplement.tex] [--rules .asr-rules.yaml] [--profile auto|prl_main|sm_appendix] \
  [--main-decay-words 250] [--main-decay-sections 2] [--sm-decay-words 500] [--export-context paper_context.json] [--json | --no-json]
stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8] [--dpi 150] [--max-pages 20] [--extract-text | --no-extract-text] [--json | --no-json]

# Phase 2 — Masking, PhysAnchor, Skeleton Gate, Drafting, Guided Redraft, Batch SM, Audit, Lint & Build Gate
stylus mask [FILE|-]
stylus unmask [FILE|-]
stylus from-physanchor path/to/physanchor.toml [--list-nodes] [--eval-json frontier.json] \
  [--nodes C-1,S-2] [--role derivation] [--transition "..."] [--allow-refuted]
stylus check-skeleton --original draft.tex --skeleton skeleton.txt \
  [--variant auto|physanchor_ir|plain_bullets] [--profile auto|prl_main|sm_appendix] \
  [--strict-density | --no-strict-density] [--strict-alerts | --no-strict-alerts] \
  [--context paper_context.json] [--rules .asr-rules.yaml] [--json | --no-json]
stylus inspect-locks [FILE|-] [--rules .asr-rules.yaml] [--context paper_context.json] \
  [--mask-numbers | --no-mask-numbers] [--json | --no-json]
stylus draft --style <prl|prb_prx> --n 4 --input skeleton.txt [--original draft.tex] \
  [--prev-paragraph "..." | --prev-file prev.tex] [--seed 42] \
  [--selection-mode style_first|clean_first] [--mix prb_prx:2,prl:2] \
  [--locked-term "TERM"] [--must-preserve "PREMISE"] [--forbidden-term "TERM"] [--max-words N] \
  [--adaptive-waves | --no-adaptive-waves] [--auto-redraft | --no-auto-redraft] \
  [--auto-lock-premises | --no-auto-lock-premises] [--top-k K] \
  [--context paper_context.json] [--rules .asr-rules.yaml] \
  [--backend llama_server|openai_compat|hf_space] [--base-url URL] [--json | --no-json]
stylus redraft --input skeleton.txt --missing-premise "PREMISE" [--missing-premise "PREMISE2"] \
  [--original draft.tex] [--prev-paragraph "..." | --prev-file prev.tex] \
  [--forbidden-term "TERM"] [--locked-term "TERM"] [--max-words N] \
  [--style <prl|prb_prx>] [--n 4] [--seed 1042] [--mix prb_prx:2,prl:2] \
  [--context paper_context.json] [--rules .asr-rules.yaml] [--json | --no-json]
stylus draft-batch --input items.json [--style prb_prx] [--n 4] [--seed 42] \
  [--concurrency 2] [--adaptive-waves | --no-adaptive-waves] [--auto-redraft | --no-auto-redraft] \
  [--out batch_results.json] [--context paper_context.json] [--rules .asr-rules.yaml] [--json | --no-json]
stylus validate --source skeleton_masked.txt --candidate cand_masked.txt --style <prl|prb_prx>
stylus audit --original draft.tex --candidate cand.tex [--skeleton skeleton.txt] --style <prl|prb_prx> \
  [--profile auto|prl_main|sm_appendix] [--locked-term "TERM"] [--context paper_context.json] [--rules .asr-rules.yaml] \
  [--physanchor path/to/physanchor.toml] [--known-acronyms "MPS,DMRG"] [--strict-alerts] [--json | --no-json]
stylus check-build main.tex [--log-only | --run-build] [--engine auto|latexmk|pdflatex|xelatex|lualatex] \
  [--overfull-pt 5.0] [--page-limit 4] [--timeout 120] [--combined-pdf combined.pdf] [--json | --no-json]
stylus lint [FILE] [--masked] [--context paper_context.json] [--rules .asr-rules.yaml] [--known-acronyms "MPS,DMRG"] \
  [--profile auto|prl_main|sm_appendix] [--role abstract|intro|setup|derivation|result|discussion] [--abstract | --no-abstract] [--json | --no-json]
```

---

## 6. Complete 13-Tool MCP Server Signatures (`stylus-mcp` / `asr-mcp`)

1. `detect_environment(workspace_dir=".", check_server=True)`
2. `list_styles()`
3. `scan_latex_paper(main_tex, sm_tex=None, rules_path=None, export_context=None, profile="auto", main_symbol_decay_words=None, main_symbol_decay_sections=None, sm_symbol_decay_words=None)`
4. `render_pdf_for_visual_review(pdf_path, out_dir, pages=None, dpi=150, max_pages=20, extract_text=True)`
5. `check_latex_build(tex_path, run_build=False, engine="auto", overfull_threshold_pt=5.0, page_limit=None, timeout_seconds=120, combined_pdf=None)`
6. `physanchor_to_skeleton(toml_path, node_ids=None, role="derivation", transition="", include_closure=True, eval_json=None, allow_refuted=False)`
7. `check_skeleton_draft(original, skeleton, variant="auto", context_path=None, rules_path=None, profile="prl_main", strict_density=False)`
8. `draft_latex_paragraph(skeleton, style="prl", n=4, seed=42, context_path=None, rules_path=None, selection_mode="style_first", mix=None, locked_terms=None, top_k=None, original=None, must_preserve=None, forbidden_terms=None, max_words=None, adaptive_waves=False, auto_redraft=True, auto_lock_premises=True, prev_paragraph=None)`
9. `redraft_latex_paragraph(skeleton, missing_premises, style="prl", original=None, forbidden_terms=None, locked_terms=None, max_words=None, n=4, seed=1042, mix=None, top_k=None, context_path=None, rules_path=None, prev_paragraph=None)`
10. `draft_latex_batch(items, style="prb_prx", n=4, seed=42, concurrency=None, adaptive_waves=True, wave_size=2, auto_redraft=True, context_path=None, rules_path=None)`
11. `validate_latex_draft(skeleton, candidate, style="prl")`
12. `audit_latex_rewrite(original, candidate, skeleton=None, style="prl", physanchor_toml=None, known_acronyms=None, context_path=None, rules_path=None, locked_terms=None, strict_alerts=True, profile="auto")`
13. `mentor_lint_draft(text, known_acronyms=None, context_path=None, rules_path=None, profile="prl_main", role=None, is_abstract=False)`

---

## 7. Optional Recipes: `.asr-rules.yaml` & `PhysAnchor`

### `.asr-rules.yaml` (Auto-Discovered Upward from Manuscript Directory)

```yaml
banned_phrases:
  - "new mechanism"
  - "for the first time"
preferred_terms:
  "interaction's geometry": "spatial support of a single interaction"
  "algebraic decay": "power-law decay"
notation_rules:
  uppercase_dimension_d: true      # Flag `2d`, `$n+1$d` -> `2D`, `$n+1$D`
  max_chained_equalities: 3        # Flag equations with >= 4 chained `=` signs
known_acronyms: ["HOCA", "SymTFT"]
known_symbols: ["\\mathbb{Z}_2", "\\mathbb{F}_2"]
abstract_core_symbols: ["\\Delta"] # Optional compact core symbols whitelisted for Abstract usage (honored by ABSTRACT_SYMBOL_BUDGET)
allowed_compounds: ["site-centered", "bond-centered", "unit-cell"]
allowed_jargon: ["protocol"]       # Optional whitelist exempting legitimate domain terms from R12/R13 & non_physics_domain_clues
tone_rules:                        # Optional overrides for direct questions (`?`) per region
  allow_questions_in_abstract: true
  allow_questions_in_intro: true
  allow_questions_in_body: false
  allow_questions_in_captions: false
symbol_decay:                      # Optional working-memory decay windows (also accepts `reader_rules:` or top-level keys)
  main_words: 250
  main_sections: 2
  sm_words: 500
canonical_glossary:                # Optional canonical terms + retired aliases (auto-merged into `preferred_terms` & `approved_rephrases`)
  "excitation gap":
    symbol: "\\Delta"
    aliases: ["spectral gap", "energy gap"]
locked_terms:                      # Optional source-scoped verbatim terms enforced whenever present in original/skeleton
  - "quasi-equivalent"
  - "trivial center"
locked_predicates:                 # Optional source-scoped inflection-safe mathematical/academic verbs (string or {term, forms, forbid_substitutes})
  - term: "factors through"
    forms: ["factorization through"]
    forbid_substitutes: ["depends on", "passes through", "involves"]
  - term: "extends uniquely to"
    forms: ["unique extension to", "uniquely extends to"]
    forbid_substitutes: ["maps to", "induces"]
  - "commutes with"
```

### Optional `PhysAnchor` Workflow (`physanchor_static` / `physanchor_full`)

```bash
# Inspect ledger nodes (works even when physanchor CLI is absent)
stylus from-physanchor path/to/physanchor.toml --list-nodes

# In physanchor_full mode: export dynamic frontier grades & REFUTED status, then project IR
physanchor frontier --manifest path/to/physanchor.toml --json > frontier.json
stylus from-physanchor path/to/physanchor.toml --eval-json frontier.json --nodes C-1,S-2 --role derivation
# Hard-blocks REFUTED nodes with exit code 4 unless --allow-refuted is passed.

# Closed-loop post-edit checks in physanchor_full mode
stylus audit --original draft.tex --candidate cand.tex --skeleton skeleton.txt --physanchor path/to/physanchor.toml --strict-alerts
physanchor lint && physanchor coverage
```
