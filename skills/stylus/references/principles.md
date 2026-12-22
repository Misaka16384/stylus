# Stylus Positive Writing Principles (`P1`–`P6`)

Read these six principles **before** drafting or editing any paragraph. They define what good theoretical physics exposition looks like.

> **Precedence Rule:** When a soft readability alert or count heuristic conflicts with **`P1`–`P6`**, **the principle wins**. Deterministic scripts (`scan-paper`, `lint`, `reader_locators`) are **Visibility Lenses** run after narrative edits to surface locations and clues—never the editing target. Strict hard gates remain reserved exclusively for LaTeX/entity conservation, claim fidelity (`100% ENTAILED`), `page_limit_exceeded`, and compile-clean TeX.

---

## P1 — Progressive Disclosure & Working-Memory Care

- **Principle & Reason:** Introduce each symbol, assumption, or technical detail only when the reader needs it, and refresh distant ones with a 2–3 word re-anchor; a working physicist reads sequentially with finite working memory and rarely flips backward.
- **Keep Prerequisite Stacks Shallow & Offload Routine Details:**
  - Do not pack specific numerical parameter grids, model-size inventories, or algorithm internals into an overview or abstract.
  - **Anti-Pop-Sci Floor & compact core symbol calibration:** Reading friction stems from obscure notation combined with unexplained jargon, not from crisp standard symbols. Never strip a theoretical physics paper down to formula-free pop-science prose; 1–2 compact, self-evident core symbols are welcome in the Abstract or Introduction whenever prose-only phrasing becomes convoluted (whitelist intentional Abstract symbols in `.asr-rules.yaml` `abstract_core_symbols`).
  - **Avoid pedantic redefinition:** Once a basic term or convention is clearly established, do not pedantically redefine it when generalizing unless its mathematical meaning genuinely changes.
  - For established prior-art results, quote the known result with a direct citation rather than half-rederiving it with unexplained auxiliary symbols; defer routine generic method citations and background derivations to the Supplemental Material (SM) or Appendix.
  - **Cognitive bridge & anti-hollowing:** Technical main text should build a cognitive bridge rather than literally translating multi-page algebra into prose or punting hollowly to `"see Appendix"`. Anchor new work in the community's shared classical framework first, state the new constraint or physical ingredient and each logical step's payoff, and delegate algebraic details to the Appendix/SM with exact equation references.
  - **Formula precision & numbering discipline:** Write standard and model equations accurately in one step instead of sloppy equations patched by obscure prose; distinguish universal core equations from toy notation-introducing equations (keep the latter inline or unemphasized so repeated `\eqref` citations do not invite over-generalization).
  - When reviving a symbol or physical assumption introduced more than ~250 words or 2 sections earlier in the Main Text (or ~500 words in SM), attach a 2–3 word reminder (e.g., `"the bulk gap $\Delta$"`, `"assuming open boundaries"`).
  - Control the **implicit prerequisite stack**: do not expect an adjacent-subfield reader to hold multiple unstated background techniques simultaneously—insert a one-clause physical bridge or direct citation.
- **When It Does NOT Apply:**
  - **Formal definitions and theorem statements**, where omitting a core condition (`periodic boundary conditions`, `thermodynamic limit`, `local interactions`) breaks mathematical truth.
  - **Compact, self-evident core symbols in Abstract/Introduction** (`abstract_core_symbols`), where replacing 1–2 clean symbols with convoluted symbol-free prose reduces precision and readability.
  - **Immediate sequential derivations** within the same paragraph or adjacent display equation, where repeating `"the spin-$1/2$ chain Hamiltonian $H$"` every sentence creates mechanical clutter.
- **Before / After (Generic Physics Example):**
  - *Before:* `"Using a 48-site DMRG sweep at bond dimension $\chi=256$ with fourth-order Trotter steps $\delta t = 0.02$ and Krylov tolerance $10^{-10}$, we map the $1\mathrm{D}$ transverse-field Ising chain via Kramers--Wannier duality [see also standard tensor-network reviews] and show that $\Delta$ closes..."` *(Overloads the overview with numerical parameters, routine method citations, and an unanchored symbol $\Delta$.)*
  - *After:* `"Mapping the $1\mathrm{D}$ transverse-field Ising chain via Kramers--Wannier duality [Ref] shows that the excitation gap $\Delta$ closes at the self-dual point; numerical convergence checks are detailed in the SM [Ref]."` *(States the physical step cleanly and defers routine numerics to the SM.)*
- **Letter vs Long Paper:**
  - **Letter (*PRL*):** Strict. Technical derivations, auxiliary chains, and routine method reviews belong in the SM; keep the Main Text self-contained at the conceptual level with ~250-word / 2-section working-memory re-anchoring.
  - **Long paper (*PRB* / *PRX*):** Details stay in the Main Text but move to dedicated later setup/derivation sections or Appendices; section openings briefly orient the reader on what can be skipped without losing the main thread.

---

## P2 — Purpose First & Method-Anchored Pivots

- **Principle & Reason:** State what each paragraph or section accomplishes before diving into details, and bridge from questions to results through the key method or physical idea; a reader who sees the goal and tool upfront can follow—or skim—without getting lost.
- **Narrative Discipline, Objective Attribution & Pivots:**
  - **Every sentence must carry a function:** in literature overviews, synthesize what prior work achieved and what unified gap remains rather than listing papers encyclopedically.
  - **Abstract Gap Statement protection:** When trimming an Abstract or Introduction, never drop the literature **Gap Statement** that anchors the paper's significance; distinguish identifying an open gap from claiming prior work is wrong.
  - **Objective literature attribution:** Describe independent prior work faithfully on its own terms—never retroactively frame earlier independent results as `"generated by"` or `"arising from"` the present paper's framework.
  - **Equal-footing coordination & anti-over-hedging:** State equal-footing facts, phases, or branches directly in parallel rather than wrapping them in chains of defensive concessives (`although...but`/`however`), and state community-standard facts directly without chains of defensive `because`/`since`.
  - **Two-beat method-anchored pivot:** Prefer *"first name the key tool, duality, or physical insight; then state the resulting finding"* over flat transitions like `"To answer this question, we show that..."`.
  - **Preserve load-bearing pivots, eliminate dangling `This` & floating spatial back-references:** Keep genuine contrast/turning-point markers (`However`, `By contrast`), never start a sentence with a bare dangling `"This <verb>..."` whose noun antecedent is ambiguous, and never rely on bare `above`/`below` (`"the results above"`, `"as shown below"`) to reference earlier results, figures, or equations where LaTeX floats can break adjacency—anchor explicitly with `Eq./Fig./Sec.` or a specific noun phrase.
- **When It Does NOT Apply:**
  - A **short continuation paragraph** that directly finishes the calculation or example opened in the immediately preceding paragraph, where repeating a programmatic topic sentence feels robotic.
  - **Physical or mathematical comparisons and bounds** (`"above the gap"`, `"below $T_c$"`, `"bounded from above"`), which express physical relations rather than floating spatial back-references.
- **Before / After (Generic Physics Example):**
  - *Before:* `"Does a fast drive stabilize the inverted pendulum? To answer this question, we show that the upper equilibrium becomes linearly stable. Suppose the pivot oscillates at frequency $\omega$. This yields an effective potential..."` *(Flat question-to-result jump, delayed setup purpose, and a dangling sentence-initial `"This yields"`.)*
  - *After:* `"We determine when a high-frequency drive stabilizes the inverted pendulum. Averaging over one oscillation period of frequency $\omega$ yields an effective Kapitza potential with a local minimum at the upper equilibrium."` *(Purpose first, method-anchored pivot via period averaging, concrete noun phrase replacing dangling `This`.)*
- **Letter vs Long Paper:**
  - **Letter (*PRL*):** Every standalone paragraph opens with its purpose in its first sentence (`skim_view` test: reading only paragraph leads + captions tells the full story).
  - **Long paper (*PRB* / *PRX*):** Every paragraph opens with its function, **and** each major section begins with a short 1–2 sentence roadmap linking its subsections.

---

## P3 — Cognitive-Bandwidth Hierarchy

- **Principle & Reason:** Present a visual picture first, a plain-language physical argument second, and symbolic manipulation last; human physicists process **Visual/Figure > Physical Argument > Symbolic Manipulation** in descending speed and ascending cognitive cost.
- **Figures & Visual Anchors:**
  - If an object is geometric, positional, or a branching workflow (lattice geometry, equilibrium angles, phase diagram, theorem dependency), show it in a figure and refer to it concisely in prose instead of burning lines on coordinate prose.
  - Avoid long stretches of pure symbolic manipulation (consecutive equation-heavy paragraphs) without a figure reference or a 1-sentence physical takeaway.
  - **No hollow mechanism paragraphs:** Never leave a mechanism paragraph without a clear physical picture—either convey the physical picture concisely (backed by a figure or plain-language argument) or just state the theorem directly without pretending to explain the mechanism.
  - **Abstraction-level discipline in prose & schematics:** Lock one abstraction level per paragraph or diagram (no zig-zagging between general statements and one-off special cases), and never draw specific-model symbols inside a general schematic as if they were generic (label worked examples explicitly as examples).
  - Keep diagrams self-evident (consistent cross-branch row order, color/marker encoding, and 100% theorem-label coverage) without offloading decoding onto a dense caption legend.
- **When It Does NOT Apply:**
  - **Exact theorem statements and quantitative bounds**, which must be stated in full, unambiguous words and formulas rather than inferred from a schematic.
  - **Compact core symbols (`abstract_core_symbols`)** in theoretical physics prose—do not flatten rigorous physics into formula-free pop-science prose when 1–2 standard symbols are clearer and more exact.
  - A figure that would require a long prose key just to decode its symbols—keep that logic in structured text instead.
- **Before / After (Generic Physics Example):**
  - *Before:* `"Let $\theta$ measure the rod angle from the downward vertical so that $\theta = 0$ labels the lower equilibrium and $\theta = \pi$ labels the upper equilibrium, with pivot displacement $z(t) = a \cos(\omega t)$..."` *(Spends prose bandwidth on geometry a small schematic conveys instantaneously.)*
  - *After:* `"The driven pendulum has a lower ($\theta = 0$) and an inverted ($\theta = \pi$) equilibrium [Fig. 1(a)]."` *(Offloads geometry to the figure and keeps the text anchored to the physical regimes.)*
- **Letter vs Long Paper:**
  - **Letter (*PRL*):** Strong. Place an overview/anchor figure on **Page 1** so a skimming reader grasps the setup, core dichotomy, and main result at a glance.
  - **Long paper (*PRB* / *PRX*):** Figures reinforce intuition and summarize phase/proof architecture, while full mathematical definitions remain explicit in the text.

---

## P4 — Result & Intuition First, Mechanism Later

- **Principle & Reason:** Deliver the main result and a minimal concrete "aha" example early before unfolding the full proof or general construction; readers commit attention only once they see what the result buys them.
- **Early "Aha", Early Main Theorem, Clean Scope & Discipline on Novelty:**
  - Spend a few compact lines early on the simplest non-trivial concrete instance (e.g., spin-$1/2$ nearest-neighbor Ising chain before general $\mathbb{Z}_N$ models) so the reader immediately feels *"I get it"*, trimming later repetition to pay for the space.
  - **Complete worked examples & single abstraction level:** Lock one abstraction level per paragraph (no zig-zagging between general statements and one-off special cases) and finish each worked example end-to-end before starting the next (no interleaving).
  - Keep preliminaries tight so the **main theorem or central result** appears early with **complete, gapless parameter branches** (no silent holes in case splits).
  - **Cognitive bridge & short-paper pacing:** Deliver each logical step's conceptual payoff in the Main Text (delegating algebraic details to the Appendix/SM with exact equation references rather than transcribing multi-page algebra or punting hollowly to `"see Appendix"`), and avoid repetitive forward-teasing of upcoming theorems or corollaries in short Letters (place corollaries right after their parent theorems).
  - **Clean Main-Text scope:** Keep the Main Text focused on one clean primary setting (e.g., a single canonical boundary condition or geometry), and place secondary variants concisely in the Discussion and Appendix so the main argument stays sharp.
  - **"Technically true $\neq$ worth writing":** Never stack multiple technically valid modifiers onto one noun or inflate auxiliary lemmas into main-text headlines; verify exact attribution to prior work vs. this paper's contribution.
- **When It Does NOT Apply:**
  - **Model-building papers** where the central contribution *is* a single novel Hamiltonian or experimental architecture that cannot be stated until its 2–3 physical ingredients are defined. Even then, summarize the target phenomenon in the opening paragraph before defining terms.
- **Before / After (Generic Physics Example):**
  - *Before:* *(Pages 1–2 spent on abstract group cohomology, general $q$-state clock algebras, and three technical lemmas before stating on Page 3 when the topological phase persists.)*
  - *After:* *(Page 1 introduces the physical gap-closing mechanism on the $q=2$ Ising chain as a 3-line concrete anchor, states Main Theorem 1 before Page 2 with both gapped and gapless branches explicit, and defers the general cohomological proof to Sec. III / SM.)*
- **Letter vs Long Paper:**
  - **Letter (*PRL*):** Strong. Main result / Theorem 1 should arrive **well before Page 3** (ideally Page 1–2) with complete branches; general proofs go to the SM.
  - **Long paper (*PRB* / *PRX*):** Measured build-up in an Overview/Setup section is appropriate, provided the Introduction states the main results upfront and includes a crisp concrete motivating example.

---

## P5 — One Word Per Thing, One Symbol Per Object, Idiomatic Physics Register

- **Principle & Reason:** Bind each physical or mathematical object to one canonical English name and one distinct symbol, expressed in idiomatic theoretical-physics English with upfront boundary conditions; synonym drift, overloaded symbols, and CS/ML imports force readers to stop and disambiguate.
- **Lexical, Symbolic, Physical-Level & Scope Hygiene:**
  - **One word per thing:** Once defined via `"By <term>, we mean..."` or `\emph{<term>}`, keep that exact canonical term uniformly across Abstract, Main Text, captions, figures, and SM (never alternate `"spectral gap"` / `"excitation gap"` / `"energy gap"` for the same $\Delta$, or `"unit cell"` / `"primitive cell"`), and avoid reusing a core technical term in an unrelated casual or geometric sense where ambiguity could arise.
  - **One symbol per object, slot-unique notation & canonical field symbols:** Never reuse one symbol for two distinct physical objects in different sections (e.g., $N$ for number of sites in Sec. II and number of particles in Sec. III), assign globally unique semantic roles to subscript, superscript, and argument slots across the manuscript, and avoid repurposing symbols with entrenched field-wide meaning (e.g., perturbative `$H_0$` in a non-perturbative paper) for unrelated objects.
  - **Formula precision & numbering discipline:** Write standard and model equations accurately in one step instead of sloppy equations patched by obscure prose; distinguish universal core equations from toy notation-introducing equations (keep the latter inline or unemphasized so repeated `\eqref` references do not invite over-generalization).
  - **Complete index and representation conventions:** Whenever writing explicit indexed composite objects, matrices, or local bases, declare the local index and representation convention completely even if summed observables are invariant.
  - **Physical-level, mediator & orthogonal-qualifier precision:** Align grammatical subjects and predicates with their physical level—distinguish microscopic conditions from the macroscopic phases or ground states they constrain or obstruct (the microscopic condition itself is not `"obstructed"`), attribute phase properties to states or observables rather than directly to the Hamiltonian operator (e.g., `"a Hamiltonian whose ground state realizes ..."`), never omit the physical mediator between cause and effect (no pseudo-causality), and contrast mutually exclusive subclasses using same-level orthogonal terms (never contrast a hypernym against one of its subclasses).
  - **Idiomatic physics register & acronym hygiene:** Reject CS/software/ML borrowings for physical objects (`wrapper`, `payload`, `schema`, `checksum`, `token`, `router`, `surrogate`, `embedding`, `pipeline`, `harness`), undefined philosophical filler nouns (`structure`, `pattern`, `architecture`), and physics-overloaded verbs used casually outside their technical domain (e.g., `propagate` when no dynamics/propagator/excitation spread is involved; stiff idioms like `set aside`). Never redefine an already-expanded acronym in body text (distinct from intentional Abstract→Main-Text first expansion) or stack redundant consecutive acronyms in titles, abstracts, or prose.
  - **Exact modifier attachment, disambiguation & upfront BCs:** Ensure adjectives modify the intended object (algebraic vs. spatial), qualify overloaded terms (do not write bare `"symmetric"` when both spin-rotation and lattice-inversion symmetries exist), declare boundary conditions (infinite chain, PBC, or OBC) upfront when introducing the Hamiltonian or unique ground state, and restrain unnecessary subscript proliferation.
- **When It Does NOT Apply:**
  - **Genuine subfield-native terms** (e.g., `decoder` or `syndrome` in quantum error correction, `kernel` in integral equations, `protocol` in quantum communication)—confirm domain fit and whitelist in `.asr-rules.yaml` `allowed_jargon`.
  - **Compact, self-evident core symbols** (`abstract_core_symbols` in `.asr-rules.yaml`) that keep Abstract/Introduction prose crisp without sacrificing mathematical clarity.
  - **Conventional comparative prose** (`"similarly"`, `"in contrast"`) or genuinely distinct physical quantities that *require* distinct subscripts (e.g., $\Delta_{\mathrm{bulk}}$ vs. $\Delta_{\mathrm{edge}}$).
- **Before / After (Generic Physics Example):**
  - *Before:* `"Our parity checksum wrapper encodes a symmetric state structure whose constraints propagate along the 1D chain; in Sec. IV, $N$ denotes the particle count (whereas $N$ denoted sites in Eq. (1))."`
  - *After:* `"On an infinite spin-$1/2$ chain with periodic boundary conditions, the local $\mathbb{Z}_2$ parity operator acts on a translation-invariant state; its eigenvalues constrain adjacent bonds. Here $N_{\mathrm{p}}$ denotes particle number (distinct from lattice size $L$)."`
- **Letter vs Long Paper:**
  - **Letter (*PRL*):** Zero slack—every redundant synonym or overloaded symbol wastes scarce lines and invites referee confusion across Main Text and SM.
  - **Long paper (*PRB* / *PRX*):** Same strict rule across all sections, Appendices, and comparison tables; use `canonical_glossary` in `.asr-rules.yaml` to lock terms across multi-section drafting.

---

## P6 — Measured, Engaged Academic Tone

- **Principle & Reason:** Write in direct, declarative scientific prose with calibrated conviction—ban empty self-hype, but avoid robotic monotone by giving established community frameworks fair, positive credit; balanced tone signals scholarly authority and places the paper cleanly within active literature.
- **Genre Tone & Anti-Over-Flatness:**
  - **Declarative discipline:** Keep body paragraphs and figure captions strictly declarative (avoid blunt rhetorical questions inside derivations or captions).
  - **Anti-flatness & objective attribution:** Do not strip prose into sterile, emotionless bullet translations. While banning empty hype (`"groundbreaking"`, `"remarkable"`, `"for the first time"`), **explicitly use calibrated positive framing** when grounding the work in a widely accepted community formalism (e.g., recognizing an established framework as a powerful, versatile language and crediting its authors). Describe independent prior results strictly on their own terms—never retroactively frame earlier work as `"generated by"` or `"arising from"` the present paper's framework.
  - **Equal-footing coordination & anti-defensive over-hedging:** State community-standard facts directly without chains of defensive `because`/`since`, and state equal-footing facts, phases, or branches directly in parallel rather than wrapping them in chains of defensive concessives (`although...but`/`however`).
  - **Achieved-result framing, gap vs. error & claim precision:** Distinguish identifying an open gap from claiming prior work is wrong; avoid underselling verbs when relaxing core assumptions; state established results in decisive achieved-result framing (not tentative future-direction phrasing); and enforce accurate claim plurality and exclusivity (`one of our main results` when multiple central results exist, plural families when a general framework produces classes of models/phases, and avoid bare `the + superlative` subjects).
  - **Citation scoping & arXiv publication hygiene:** Keep Introduction citations focused on shared premises and foundational works, move cross-paradigm connections to the Discussion with explicit scope limits, and check arXiv preprints for published journal updates before submission.
  - **Configurable per venue/group:** Defaults allow direct guiding questions in Abstract/Introduction and flag them in Body/Captions; override via `tone_rules` in `.asr-rules.yaml`.
- **When It Does NOT Apply:**
  - **Abstract and Introduction openings** (especially in Letters), where a brief motivating question or engaging physical contrast sharpens the central puzzle—provided it is followed by a two-beat method-anchored pivot (`P2`), not a flat `"To answer this question..."`.
- **Before / After (Generic Physics Example):**
  - *Before (empty hype):* `"Remarkably, our groundbreaking formalism completely revolutionizes Lieb--Schultz--Mattis theorems! Why does Eq. (4) hold?"` *(Self-hype plus an informal body question.)*
  - *Before (over-flat AI monotone):* `"Prior work [1] defined a topological invariant. We use the method of [1]. We obtain a bound."` *(Robotic, unengaged prose that fails to situate the paper in the literature.)*
  - *After:* `"Building on the projective-representation framework of Ref. [1]—which provides a unified language for symmetry-protected order—we extend the Lieb--Schultz--Mattis constraint to modulated symmetries. Equation (4) follows directly from the anomaly inflow argument."` *(Calibrated credit, engaged authority, declarative body prose.)*
- **Letter vs Long Paper:**
  - **Letter (*PRL*):** Abstract and Introduction may be slightly conversational and pose one focused motivating question; Body and Captions remain strictly declarative.
  - **Long paper (*PRB* / *PRX*):** Declarative nearly throughout, with crisp signposting in the Introduction and Discussion that credits foundational frameworks without hype.
