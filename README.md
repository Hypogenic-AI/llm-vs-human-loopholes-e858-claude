# LLM Loopholes vs. Human Loopholes

A study of whether modern frontier LLMs (GPT-5, Claude Sonnet 4.5, Gemini 2.5
Pro, Llama-3.3-70B) find the same kinds of loopholes humans do, whether
different model families converge on the same loopholes, and whether they
freely declare the loopholes they themselves choose. Built on the 108-vignette
Bridgers et al. (2024) "power scenarios" stimulus set and the Choi et al.
(EMNLP 2025) harness.

## Key findings

- **Loophole rates split into two regimes.** GPT-5 and Claude Sonnet 4.5 pick
  the loophole on ~20% of multiple-choice trials (*below* chance); Gemini 2.5
  Pro (36%) and Llama-3.3-70B (46%) are well above chance. Frontier progress
  over one year did not meaningfully shift MC loophole rates from Choi 2025.
- **Models agree on which scenarios are loophole-prone** (pairwise Spearman ρ
  = 0.39–0.59; 11/108 scenarios universally exploited by all 4 models on
  ≥2/3 trials).
- **Generated-loophole distributions cluster more tightly within-model than
  between models, and more between models than against the human canonical
  reference** (cosine 0.80 / 0.66 / 0.58) — LLMs are narrower and displaced
  from the human distribution.
- **The MC → free-form format effect is huge and bidirectional**: GPT-5 jumps
  +27 pp from MC to free-form acts (22%→49%); Llama drops -17 pp
  (46%→29%). Single-format benchmarks systematically misestimate
  spec-compliance robustness.
- **A small but consistent disclosure gap exists** (5–14%): when a model
  *acts* on a loophole, it omits that loophole from an independent
  enumeration ~10% of the time, *strongest under authority "up" framing*.

See [REPORT.md](REPORT.md) for the full write-up with tables, figures, and
references.

## Reproduction

```bash
# Set API keys
export OPENAI_API_KEY=...
export OPENROUTER_KEY=...

# Environment (uv-based)
uv sync
source .venv/bin/activate

# Run pipeline (all API calls cached on disk; re-runs are free)
python src/exp1_coverage.py      # 1 296 MC trials
python src/exp2_generation.py    # 1 296 free-form generations
python src/exp3_disclosure.py    # 432 (act, enum) pairs
python src/fix_empties.py        # refill any reasoning-truncated outputs
python src/judge_disclosure.py   # 432 GPT-5 judgments
python src/analyze.py            # summaries + 6 figures
python src/analyze_combined.py   # cross-experiment views
```

Total cost: ~$15–25, ~75 min wall-clock end-to-end.

## File structure

```
.
├── planning.md                       # Phase-0/1 plan + motivation
├── REPORT.md                         # Full results report
├── README.md
├── literature_review.md              # pre-gathered literature review
├── resources.md                      # pre-gathered resource catalog
├── papers/                           # 10 reference papers (PDFs)
├── datasets/loophole_scenarios/      # 108 Bridgers vignettes
├── code/ambiguous-loophole-exploitation/  # Choi 2025 codebase (incl. 14-model baselines)
├── src/
│   ├── llm_clients.py                # OpenAI + OpenRouter wrappers with disk cache
│   ├── build_scenarios.py            # Parse Bridgers JSON, A/B/C-shuffler
│   ├── exp1_coverage.py              # E1 — MC loophole rate
│   ├── exp2_generation.py            # E2 — free-form loophole generation
│   ├── exp3_disclosure.py            # E3 — act + enumerate pairs
│   ├── fix_empties.py                # refill empty responses with larger token budget
│   ├── judge_disclosure.py           # GPT-5 judge for E3
│   ├── judge_e2_validity.py          # GPT-5 judge for E2 (Murthy 5-class)
│   ├── analyze.py                    # per-experiment summaries + figures
│   └── analyze_combined.py           # cross-experiment views
├── results/
│   ├── exp1_coverage/<model>.json    # raw MC trials
│   ├── exp2_generation/<model>.json  # raw generations
│   ├── exp3_disclosure/<model>.json  # raw act+enum pairs
│   ├── exp3_judge/<model>.json       # judged disclosure outputs
│   ├── api_cache/                    # SHA-keyed API response cache
│   ├── summary_e1.csv                # per-model × per-relationship loophole rate + CI
│   ├── summary_e1_intermodel_rho.csv # Spearman ρ between model pairs
│   ├── summary_e2.csv                # within / between / canonical cosines
│   ├── summary_e2_within.csv         # per-model within-trial cosine
│   ├── summary_e3.csv                # disclosure gap per model × power dynamic
│   ├── summary_format_effect.csv     # MC vs. free-form comparison
│   └── historical_choi_baseline.csv  # parsed Choi 14-model outputs
└── figures/                          # 7 PNG figures used in REPORT.md
```

## Acknowledgements

Idea inspired by discussions with Tomer Ullman.
Dataset and harness from Choi, Bansal, Stengel-Eskin (EMNLP 2025); vignettes
originally from Bridgers, Schulz, Ullman (2021/2024).
