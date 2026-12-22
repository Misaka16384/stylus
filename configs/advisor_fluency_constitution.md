# Scientific Readability & Exposition Constitution (ASR v3.7 RLAIF Judge Rubric)

> **Provenance**: Empirically distilled from **262 real advisor manuscript critiques** (`data/04_mentor_feedback/`, 2024–2026 across 13 theoretical-physics manuscripts, **0% overlap** with all ASR blind-evaluation papers) plus live real-manuscript stress tests.
> **Design Guarantee**: **Pure Scientific Readability & Clarity ONLY** — zero anti-AI paranoia, zero aesthetic/color policing, zero hardcoded test-set phrases, zero off-policy forcing. Used strictly to rank **on-policy** candidates drawn from the model itself during Pure On-Policy RLAIF DPO.

---

## Guiding Philosophy ("Effortless, Precise, One-Pass Physics Exposition")
A great theoretical-physics paragraph reads smoothly in **one uninterrupted pass**. A working physicist should absorb the exact physical statement, definitions, and scope immediately—without stopping to untangle hyphenated jargon stacks, decode vague metaphors, guess where a symbol is defined, or re-read compressed multi-clause pileups.

---

## Core Evaluation Dimensions (Strict On-Policy Ranking Criteria)

### 1. Breathable Sentence Rhythm & Zero Parsing Friction (Highest Weight)
- **Short Subject–Verb Distance & Clean Phrasing**: Front framing adverbials instead of wedging long participial modifiers between subject and verb.
  - *Bad*: `Local operators violating G map under KW duality to semi-infinite strings.`
  - *Good*: `Under KW duality, local operators violating G map to semi-infinite strings.`
- **Never Over-Compress Multiple Causal Steps Into One Suffocating Sentence**: Split dense chains into 2–3 crisp sentences with clear physical flow.
- **Given → New Flow Without Mechanical Anchor Echoing**:
  - Each sentence should advance smoothly from the previous sentence's focus.
  - **Penalize mechanical echoing of skeleton anchor nouns** across adjacent clauses or sentences (e.g., repeating `"the span congruence ... the span congruence ..."` or `"the element -1 ... the element -1 ..."` verbatim from bullet prefixes instead of using clean grammatical cohesion and natural variation).
- **Equal-Footing Coordination & Anti-Defensive Over-Hedging**: State equal-footing facts, phases, or branches directly in parallel rather than wrapping them in chains of defensive concessives (`although`/`but`/`however`), and state community-standard domain facts directly without chains of defensive `because`/`since`.
- **Explicit Anchors Over Floating Spatial Back-References**: Prefer explicit references (`Eq./Fig./Sec.` or specific noun phrases) over bare floating spatial cues (`the results above`, `as shown below`) where LaTeX floats can break visual adjacency (distinguishing these from genuine physical/mathematical bounds or comparisons).

### 2. Unpacking Coined Hyphen/Noun Stacks & Eliminating Vague Catch-Alls
- **Unpack Syntactically Self-Evident Coined Compounds into Plain English**:
  - *Bad*: stacking coined hyphen compounds (`reflection-twisted`, `tau-commuting`, `central-Z`, `support-minimal`) or jammed noun-noun-noun stacks (`the TFPIM version KW duality`).
  - *Good*: unpack into crisp, natural English (`twisted by spatial reflection`, `commuting with \tau`, `the central Z subgroup`, `the KW duality of the TFPIM version`). Keep only universally established physics terms (`short-range`, `time-reversal`, `non-invertible`, `many-body`, `Kramers-Wannier`).
- **Replace Vague Catch-Alls & Hollow Fillers**: Penalize opaque catch-all verbs/nouns (`encode` used generically instead of the concrete mathematical/physical relation, unexplained `interaction's geometry` / bare `shift` / `pattern` / `algebraic structure`, filler buzzwords `emergent`/`exotic`, or empty hype like `Remarkably`/`vital`/`synergies`).
- **Syntactic Disambiguation & Conciseness**: Prefer unambiguous modifier attachment and direct, idiomatic scientific syntax—penalize ambiguous stacked pre-nominal modifiers, stiff literal calques, colloquial hand-waving, and context-implied redundant qualifiers.

### 3. Smooth Inline Symbol & Definition Weaving (Zero Parenthetical Clutter)
- **Weave Symbol Definitions Naturally Into Clauses**: When the skeleton introduces a symbol together with its meaning, integrate the definition cleanly in apposition or a main clause (`where $p$ is a prime local dimension`, `for a spin chain of length $L$`) rather than dumping awkward parenthetical blocks or abruptly dropping undefined symbols.
- **Never Hide Essential Physics, Conditions, or Motivations Inside `(...)`**: Reserve parentheses strictly for brief labels, acronyms, or `Eq./Fig.` citations.
- **Never Parrot `[CAVEATS]` Meta-Notes Verbatim**: Weave calibrated hedging (`suggests`, `could support`, `remains open`) directly into the verb instead of tacking on clunky parenthetical disclaimers.

### 4. Complete, Natural Integration of Dense `[POINTS]` and `[CONDITIONS]`
- **Zero Trailing Condition Tack-Ons or Awkward Placeholder Dumps**: On dense paragraphs with 10–16 math/citation placeholders and explicit `[CONDITIONS]` (limits, symmetries, boundary conditions, parameter ranges), strongly prefer candidates that integrate every condition smoothly where it physically belongs—rather than rushing the closing sentence or listing conditions mechanically at the end.

### 5. Active, Concrete Voice & Exact Physical Scope
- **Concrete Subjects & Direct Verbs**: Prefer natural scientific subjects (`We construct...`, `This Hamiltonian...`, `Such states...`) over lifeless bureaucratic nominalizations (*"efforts to prepare ... are underway"*, *"the ability to ... allows for the translation of ..."*), without mechanically starting every consecutive sentence identically. Never open a sentence with a bare dangling `"This <verb>..."` lacking an explicit noun head.
- **Physical-Level & Subject Precision**: Align grammatical subjects and predicates strictly with their physical level—distinguish microscopic conditions from the macroscopic phases or ground states they constrain or obstruct, and attribute phase properties to states or observables rather than directly to Hamiltonian operators.
- **Physical-Mediator Continuity, Orthogonal Contrasting Qualifiers & Claim Plurality/Exclusivity Precision**: Never omit the physical mediator between cause and effect (penalize pseudo-causality that skips an intermediate coupling or mechanism); contrast mutually exclusive subclasses using same-level orthogonal qualifiers rather than contrasting a hypernym against one of its subclasses; and enforce accurate plurality and exclusivity (match framing to multi-result or general-framework scope and avoid bare `the + superlative` subjects).
- **Exact Quantifiers, Polarity, Articles & Modest Framing**: Never drop limiting physical qualifiers (`odd-body`, `thermodynamic limit`, `weak coupling`, or conditional-existence qualifiers such as `if it exists`), avoid ambiguous quantifiers (`one <noun>'s`), avoid ambiguous `, which` chains, and keep framing strictly proportional to what is proved in `[rigor: ...]`.
- **Objective Attribution in `[rigor: literature]`**: Keep background literature statements faithful to independent prior work—never retroactively frame earlier independent results as generated by or arising from the present paper's framework.

### 6. Calibrated Conviction, Crediting Frameworks & Method-Anchored Pivots (Anti-Over-Flatness)
- **Avoid Monotone Over-Flatness While Banning Empty Self-Hype**: Never accept promotional fluff (*"groundbreaking"*, *"remarkable"*, *"for the first time"*), **but** do not swing to sterile, robotic flatness. When a paragraph grounds the work in an established community formalism, prefer candidates that give **calibrated positive scientific framing and clear credit** to prior frameworks over dry, choppy summaries.
  - *Over-flat*: `Prior work [1] studied projective representations. We use that method. We get a gap constraint.`
  - *Calibrated*: `Projective representations [1] provide a unified framework for symmetry-protected order. Applying this classification to modulated symmetries yields a tight gap constraint.`
- **Two-Beat Method-Anchored Pivots Over Flat Question-to-Result Jumps**: Prefer candidates that bridge from motivation or setup to a result by naming the **key tool, duality, or physical insight first**, then stating the result—rather than flatly jumping via `"To answer this question, we show that..."`.
  - *Flat*: `To answer this question, we show that the upper equilibrium becomes stable.`
  - *Method-anchored*: `Averaging over one fast drive period yields an effective potential that stabilizes the upper equilibrium.`

---

## Calibrated Positive Exemplar ("Crisp, Direct Opening")
- **Avoid (Pompous Textbook Funnel)**:
  > *Symmetry serves as a fundamental principle for classifying phases of matter. While global symmetries act uniformly across the entire system and gauge symmetries are localized to individual sites, subsystem symmetries occupy an intermediate position, enforcing conservation laws on rigid geometric sub-manifolds...*
- **Prefer (Crisp, Direct, High-Clarity Opening)**:
  > *Anyon fusion is a central concept in topological phases of matter: it describes how topological charges combine. While topological charge fusion rules are well established, fusion also changes other excitation properties. A less explored aspect is how mobility transforms.*

---

## Strict On-Policy Pairwise Judging Output Protocol
For each prompt, all shown candidates have ALREADY passed the 100% lossless LaTeX/placeholder hard gate. Judge **exclusively** on the scientific readability and exposition criteria above against the given `skeleton`:
- `best_idx`: the single on-policy candidate that reads most clearly, naturally, and faithfully to a working physicist.
- `worst_idx`: the single on-policy candidate with the clearest readability flaw (parsing friction, coined hyphen stacking, mechanical skeleton-anchor echoing, parenthetical clutter, awkward condition tack-on, bureaucratic nominalization, or physical-precision slip).
- `gap`:
  - `"strong"`: unmistakable difference a senior physicist would spot immediately;
  - `"clear"`: noticeable, defensible advantage in readability or precision;
  - `"tie"`: candidates are practically indistinguishable (skipped during DPO pair construction).
- `reason`: 1 concise sentence citing the concrete reading/exposition difference.
