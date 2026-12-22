# Stylus Fluency & Readability Constitution (Phase 2 Step 2 Selection Guide)

Use this distilled rubric during **Phase 2 Step 2** when selecting the single best prose candidate **strictly among Tier-0 (`fidelity_tier == 0`) candidates** (alongside the deterministic `(fidelity_tier, style_penalty, ...)` ranking). Full pairwise RLAIF rubric & examples: `configs/advisor_fluency_constitution.md`.

> **Core Standard:** A working physicist should absorb the physical claim, definitions, and scope in **one uninterrupted pass**—with authentic *PRL*/*PRB* cadence, zero parsing friction, zero AI monotone flatness, and zero ungrounded hype.

---

## 1. Breathable Sentence Rhythm & Given–New Flow
- **Front framing adverbials:** Prefer *"Under Kramers--Wannier duality, local operators..."* over wedging long participial modifiers between subject and verb.
- **Avoid suffocating chains:** Prefer 2–3 crisp sentences over one over-compressed multi-clause pileup.
- **Natural cohesion without skeleton-anchor echoing:** Reject candidates that mechanically repeat skeleton bullet prefixes word-for-word across adjacent sentences.
- **No dangling `This`:** Reject sentence-initial bare `"This <verb>..."` lacking an explicit noun head (*"This potential..."* is clear; *"This yields..."* is ambiguous).
- **Equal-footing coordination & anti-defensive over-hedging:** Prefer candidates that state equal-footing facts, phases, or branches directly in parallel rather than wrapping them in chains of defensive concessives (`although`/`but`/`however`), and state community-standard domain facts directly without chains of defensive `because`/`since`.
- **Explicit anchors over floating spatial back-references:** Avoid bare floating spatial references (`the results above`, `as shown below`) where LaTeX floats can break adjacency—prefer explicit `Eq./Fig./Sec.` references or concrete noun phrases (distinct from physical/mathematical comparisons and bounds).

## 2. Idiomatic Physics Register, Syntactic Disambiguation & Conciseness
- **Unpack coined compounds:** Reject stacked synthetic hyphens (`tau-commuting`, `support-minimal`) unless universally standard (`short-range`, `time-reversal`, `non-invertible`, `many-body`, `Kramers-Wannier`).
- **Syntactic disambiguation & conciseness:** Prefer unambiguous modifier attachment and direct, idiomatic scientific syntax—avoid ambiguous stacked pre-nominal modifiers, stiff literal calques, colloquial hand-waving, and context-implied redundant qualifiers.
- **Reject non-physics / CS / ML borrowings:** Prefer idiomatic theoretical physics terms over `wrapper`, `payload`, `schema`, `checksum`, `token`, `router`, `surrogate`, `embedding`, `pipeline`, `harness`.
- **Reject vague catch-alls & overloaded verbs:** Prefer concrete objects over undefined `structure`, `pattern`, `architecture`, generic `encode`, or non-dynamical `propagate` / stiff `set aside`.

## 3. Inline Symbol Weaving & Zero Parenthetical Clutter
- **Weave definitions into clauses:** Prefer *"for a spin-$1/2$ chain of length $L$"* or *"where $\Delta$ is the excitation gap"* over abrupt undefined symbols or parenthetical blocks.
- **Keep `(...)` lean:** Reserve parentheses for brief labels, acronyms, or `Eq./Fig.` citations—never hide core conditions, motivations, or verbatim `[CAVEATS]` disclaimers inside `(...)`.

## 4. Natural Integration of `[POINTS]`, `[CONDITIONS]` & Physical-Level Precision
- **No trailing condition dumps:** On dense paragraphs, prefer the candidate that places each regime, symmetry, or boundary condition (`periodic boundary conditions`, `thermodynamic limit`) where it physically acts rather than tacking a list onto the final clause.
- **Physical-level & subject precision:** Align grammatical subjects and predicates with their physical level—distinguish microscopic conditions from the macroscopic phases or ground states they constrain, and attribute phase properties to states or observables rather than directly to operators.
- **Physical-mediator continuity, orthogonal contrasting qualifiers & claim plurality/exclusivity:** Reject candidates that omit the physical mediator between cause and effect (no pseudo-causality), contrast a hypernym against one of its own subclasses instead of using same-level orthogonal terms, or distort claim plurality/exclusivity (prefer accurate multi-result/family framing and avoid bare `the + superlative` subjects).
- **Exact quantifiers & unambiguous modifiers:** Reject candidates that drop limiting qualifiers (including conditional-existence clauses such as `"if it exists"`), introduce ambiguous `, which` clauses, or leave overloaded qualifiers (e.g., bare `symmetric`) ambiguous when multiple symmetries exist.

## 5. Calibrated Conviction, Objective Attribution & Method-Anchored Pivots
- **Anti-hype, anti-over-flatness & objective attribution:** Reject empty promotional hype (`groundbreaking`, `remarkable`, `for the first time`). At the same time, **do not pick a sterile, robotic candidate** when another Tier-0 candidate gives **calibrated positive scientific framing and fair credit** to an established community formalism (e.g., *"Projective representations [1] provide a unified language for symmetry-protected order..."*). In `[rigor: literature]` prose, reject **retroactive attribution** that frames independent prior work as generated by our own framework.
- **Two-beat method-anchored pivots:** Prefer candidates that bridge from motivation or setup to a result by naming the **key tool, duality, or physical insight first**, then stating the result—rather than flat jumps like *"To answer this question, we show that..."*.
  - *Reject (flat):* `"To answer this question, we show that the upper equilibrium becomes stable."`
  - *Prefer (method-anchored):* `"Averaging over one fast drive period yields an effective potential that stabilizes the upper equilibrium."`

---

## Quick Tier-0 Selection Tie-Breaker
When two Tier-0 candidates have similar `style_penalty`:
1. Check **one-pass clarity** (shortest subject–verb distance, zero dangling `This`, smooth inline definitions).
2. Check **scope & condition placement** (conditions integrated where they act, exact modifiers).
3. Check **engaged authority & pivots** (method-anchored transition, calibrated credit to established frameworks, zero empty hype or robotic monotone).
4. Select the winner **verbatim** (≤3-word surgical syntax/typo fix only; **never** manually rewrite sentences or patch premises with `(...)`).
