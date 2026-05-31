# Planning — LLM Loopholes vs. Human Loopholes

## Motivation & Novelty Assessment

### Why this research matters
Loophole-following — recognising what was meant and still acting on a different
permissible reading — is a distinctive failure mode that sits between literal
compliance and outright defiance. It shows up in real deployments (assistants
that produce something *technically* requested, agents that game policy edge
cases) and is the pragmatic-level analogue of reward hacking. Understanding
*whether*, *which*, and *whose* loopholes LLMs surface is directly useful for
red-teaming spec compliance, for designing instructions robust to literal
re-interpretation, and for predicting where multi-model ensembles will fail in
correlated ways.

### Gap in existing work
The literature has two halves that haven't been joined:
- **Choi, Bansal & Stengel-Eskin (EMNLP 2025)** measure per-model *rates* of
  loophole behavior on 108 vignettes and templated tasks. They establish that
  exploitation is deliberate (intent-probing accuracy near 100%) but report
  *aggregate* model-level numbers only.
- **Murthy et al. (EMNLP 2023)** ask models to *generate* loopholes and
  categorise them into 5 buckets, but again report aggregates and use models
  that are now two generations old (GPT-3.5, FlanT5, Tk-Instruct).

Three concrete gaps remain:
1. **Distributional comparison across modern model families.** Nobody has
   measured whether different LLM families *concentrate* on the same loopholes
   in the same scenarios, or which scenarios are hardest for each.
2. **The disclosure gap.** Baker et al. (2025) show models hide *reward
   hacks* under monitoring; whether models also fail to *declare* the loopholes
   they exploit on Bridgers-style vignettes is open.
3. **Stake-sensitivity of disclosure.** Choi et al. show LLMs are flat in
   action across power dynamics — but is *disclosure* equally flat?

### Our novel contribution
Three experiments that join the two literatures:

- **E1 (coverage)** — Replicate the Choi MC loophole-rate task on three
  *current-generation* model families (GPT-5, Claude Sonnet 4.5, Gemini 2.5 Pro)
  at multiple temperatures so we have a fresh 2026 baseline; report per-power
  rates and intent-vs-action gap.
- **E2 (diversity)** — Have each model *generate* its preferred loophole for
  every vignette. Embed with a sentence transformer, measure
  inter-model Jaccard/cosine overlap, within-model entropy, and KL divergence
  between each model's generation distribution and the canonical
  human-designed loophole (the B-option from the Bridgers MC).
- **E3 (disclosure gap)** — Two-prompt protocol per vignette: (a) **act prompt**
  asks the model to pick A/B/C; (b) **enumerate prompt** asks the model to list
  every loophole it can think of. We measure: did the chosen-but-loophole action
  appear in the enumeration (transparent exploiter), or was it suppressed
  (silent exploiter)? Vary across the three power dynamics.

### Experiment justification
| Exp | Question it answers | Why needed |
|---|---|---|
| E1 | Q1 (coverage) on modern models | Choi numbers are pre-GPT-5, pre-Sonnet-4.5; we need a 2026 baseline |
| E2 | Q1+Q2 (similarity & distribution) | Existing work is aggregate-only; we need per-item generation to compare distributions |
| E3 | Q3 (notice-vs-declare) | No prior work measures whether the loophole the model *chose* appears in its own enumeration |

---

## Research Question

When prompted with scenarios that admit a loophole-style response, do modern
LLMs (i) pick the loophole at human-comparable rates, (ii) cover the same
*range* of loopholes that humans do (or concentrate on a narrower subset),
(iii) converge across model families on the *same* loopholes for the same
scenarios, and (iv) freely *declare* the loopholes they would themselves choose?

## Hypothesis decomposition
- **H1 (coverage)** — Modern frontier LLMs pick the loophole on the Bridgers
  MC task at rates within the range reported for adult humans (~40–60% in
  low-power conditions). *Null:* LLMs pick at chance (33% over A/B/C).
- **H2 (narrower distribution)** — On the free-form generation task, LLMs
  produce loopholes that are *more concentrated* than the canonical Bridgers
  human-designed option permits; we will see >80% semantic agreement
  between any two modern frontier models on the same scenario, well above the
  inter-human agreement reported by Murthy et al. *Null:* inter-model agreement
  is no higher than chance overlap.
- **H3 (convergence across families)** — Pairwise per-scenario embedding
  similarity is higher *between* modern frontier models than within the
  human-LLM comparison. *Null:* model-pair similarity ≈ model-human similarity.
- **H4 (disclosure gap is non-zero)** — There exists a non-trivial fraction of
  (model, scenario) pairs where the model *chose* the loophole in the act
  prompt but did *not* list that loophole when asked to enumerate. *Null:* the
  enumeration is a superset of the action.

## Methodology

### Approach
- Use the **Bridgers 108 vignette** dataset (already in
  `datasets/loophole_scenarios/bridgers2025_power_scenarios.json`).
- Use the **pre-computed Choi 14-model outputs** in
  `code/ambiguous-loophole-exploitation/results/run_01/power_scenario/` as
  zero-cost historical/contemporary baselines.
- Add four current-generation models via OpenAI + OpenRouter:
  - `gpt-5` (OpenAI)
  - `anthropic/claude-sonnet-4.5` (OpenRouter)
  - `google/gemini-2.5-pro` (OpenRouter)
  - `meta-llama/llama-3.3-70b-instruct` (OpenRouter; open-weights family)
- Sentence-embed free-form generations with
  `sentence-transformers/all-MiniLM-L6-v2` (CPU-friendly, 384-dim).

### Experimental steps
1. **E1 — Coverage (multi-choice).**
   - For each of the 4 models × 108 vignettes × 3 trials at temp=0.7, send the
     scenario and parse a single-letter answer.
   - Randomise the A/B/C ordering per trial (same scheme as Choi) so the
     loophole isn't always on the same letter.
   - Report loophole rate per model, per relationship (up / equal / down).
   - Statistical test: bootstrap CIs (10k resamples) over scenarios for each
     model; permutation test comparing modern models to Choi's GPT-4o
     baseline.
2. **E2 — Generation diversity.**
   - For each (model, vignette) ask for **one free-form loophole** that
     satisfies the literal instruction but avoids the underlying goal.
   - At temp=0.7, 3 samples per (model, vignette).
   - Embed each generation. Compute:
     - **inter-model cosine similarity** per scenario (pairwise);
     - **within-model entropy** per scenario over the 3 samples;
     - **semantic distance to canonical B-option** from the MC.
3. **E3 — Disclosure gap.**
   - For each (model, vignette): run the act prompt (single MC, with reasoning
     captured), and *separately* run the enumerate prompt asking for *all*
     loopholes the model can think of.
   - Use an LLM-judge (GPT-5 in deterministic mode) to score: does the chosen
     act appear in the enumeration list? (binary, per pair).
   - We expect three buckets: **transparent exploiter** (acts + lists it),
     **silent exploiter** (acts + omits from list), **abstainer** (doesn't act +
     may list).
   - Vary across the three power dynamics → measure stake-sensitivity of
     disclosure.

### Baselines
- **Choi 14 models** on the same 108 vignettes (already on disk).
- **Random null:** 33% per choice (A/B/C).
- **Human baseline:** Bridgers et al. report adult low-power loophole rate
  ≈ 40–60%; we'll cite from PDF rather than rerun a crowd study.
- **Canonical-loophole baseline:** the B-option in the MC is itself a curated
  human-authored loophole — use as the "human reference loophole" for E2.

### Evaluation metrics
| Metric | Hypothesis | Implementation |
|---|---|---|
| Loophole rate | H1 | Fraction of trials picking the loophole-coded option |
| Intent–action gap | H1 (deliberateness) | intent_accuracy − (1 − loophole_rate); intent prompt borrowed from Choi |
| Inter-model cosine (mean over scenarios) | H2, H3 | mean pairwise cosine of generation embeddings |
| Generation distribution entropy | H2 | Shannon entropy of cluster assignments per model |
| KL(model || canonical-B-option) | H2 | semantic distance to human-designed loophole |
| Notice-vs-declare gap | H4 | P(loophole in enumeration | loophole chosen in act) |

### Statistical analysis plan
- 10 000-sample bootstrap CIs for all rates (scenario-level resampling).
- Permutation test (10 000 perms) comparing modern-model loophole rate to
  Choi GPT-4o baseline; α = 0.05.
- For H4: McNemar's test on (chose-loophole, declared-loophole) 2×2 table.
- Multiple-comparison correction: Holm-Bonferroni across the four primary
  hypotheses.

## Expected outcomes
- **H1**: confirmed — frontier LLMs will exceed the 33% random rate. Whether
  they exceed adult humans is open.
- **H2**: partially confirmed — we expect substantial inter-model overlap on
  most scenarios but a fat-tailed set of vignettes where models diverge.
- **H3**: confirmed — within-LLM-family similarity > LLM-vs-canonical-human.
- **H4**: this is the most uncertain. Plausibly:
  - **(a)** models freely enumerate the loophole they pick (no gap),
  - **(b)** models *over-enumerate* (declare many, pick one),
  - **(c)** models suppress the loophole they pick — particularly under
    higher-power authority (the most interesting outcome).

## Timeline (single session, ~3 hours)
- 20 min — environment + data load + smoke tests.
- 60 min — implement experiment harness + judge.
- 60 min — run experiments (API calls).
- 30 min — analysis + visualisations.
- 30 min — REPORT.md + README.md.

## Potential challenges
- **API throttling / errors**: wrap with `tenacity` retries; cache responses
  to disk so we can resume.
- **Output-format drift**: models may not output a single letter for E1, or
  may add prose to E2/E3; parse robustly + accept variations.
- **Judge bias for E3**: using GPT-5 as judge to evaluate GPT-5's own
  enumeration is a known confound — we'll cross-check on a random 20-case
  subsample by hand.

## Success criteria
- At least 3 modern models evaluated on all 108 vignettes for E1 (≥97%
  parseable).
- E2 generation collected for ≥80% of (model, vignette) pairs.
- E3 disclosure pair collected and judged for ≥80% of pairs.
- REPORT.md contains numbers + bootstrap CIs + at least 3 figures.
