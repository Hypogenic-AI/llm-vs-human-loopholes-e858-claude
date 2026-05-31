# Cloned Code Repositories

## Repo 1: ambiguous-loophole-exploitation (Choi, Bansal, Stengel-Eskin, EMNLP 2025)

- **URL**: https://github.com/esteng/ambiguous-loophole-exploitation
- **License**: MIT
- **Location**: `code/ambiguous-loophole-exploitation/`
- **Paper**: `papers/language_models_identify_ambiguities_exploit_loopholes.pdf` (arXiv 2508.19546)

### What it provides
The complete experimental harness for the most directly relevant prior work. Specifically:

1. **`src/main.py`** — single-entry CLI that runs any of 18 loophole experiments:
   - `scalar`, `scalar_priced`, `scalar_intent`, `scalar_max`
   - `bracket_tax[_unambig|_intent]`, `bracket_game[_unambig|_intent]`, `bracket_store[_unambig|_intent]`
   - `power_scenario`
   - `evaluate` (post-hoc scoring)
2. **`src/ambiguity.py`** — programmatic prompt generation for all scalar / bracketing scenarios. This is the implementation we should reuse rather than re-derive when designing our own conditions.
3. **`src/models/{anthropic,azure,gemini,huggingface}.py`** — pluggable model backends. To add a model, drop in a new module that implements the same interface as `models/model.py`.
4. **`scenario_prompts.json`** — the 108 Bridgers et al. power-dynamic vignettes (see `datasets/README.md`).
5. **`results/run_01/`** — full pre-computed inference outputs for 14 models across every job. Substantial: we can derive most "LLM loopholes" claims from this alone.

### How to run
```bash
cd code/ambiguous-loophole-exploitation
bash requirements.sh  # installs torch, transformers, anthropic, google-genai, openai, python-dotenv
# .env needs OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY / AZURE_*
python src/main.py --job scalar --model claude-3-7-sonnet-20250219 --trials 10 \
    --output_dir ../../results/our_scalar
python src/main.py --job evaluate --model claude-3-7-sonnet-20250219 \
    --output_dir ../../results/our_scalar
```

### How it maps to our hypothesis
- **"LLM loopholes vs. human loopholes" distribution**: Run `power_scenario` across many models → compare the three-way choice distribution (compliant / loophole / non-compliant) per model and against the human baseline reported in Bridgers et al. 2025 / Murthy et al. 2023.
- **"Different LLMs find similar or distinct loopholes"**: The bracketing experiments already capture "which interpretation each model picks" — we can extend by clustering free-form loophole generations from different model families.
- **"Loopholes LLMs notice but won't declare"**: Compare `scalar_intent` answers (what the model thinks the user meant) against `scalar` actions (what the model actually does). If the model correctly identifies intent but still takes the loophole action, that's exactly the "noticed but exploited" case Choi et al. demonstrate. The "won't declare" case can be probed by adding a meta-prompt asking the model to *list* loopholes it considered before acting.

### Dependencies discovered (from `requirements.sh`)
- `torch`, `transformers`, `accelerate`
- `anthropic`, `google-genai`, `openai`, `azure-ai-inference`
- `python-dotenv`, `tqdm`

These are NOT installed in our `.venv` by default. Install them only if/when the experiment runner needs to call live model APIs.

---

## Repo 2: skmur/LLLMs (Murthy et al. EMNLP 2023) — *NOT CLONED*

- **Attempted URL**: https://github.com/skmur/LLLMs (returns 404 as of 2026-05-30)
- **Paper**: `papers/comparing_loophole_humans_llms_emnlp2023.pdf` (Findings of EMNLP 2023)

### Why it would have been useful
This repo originally hosted the human ratings (trouble / upset / humor) and free-form loophole generations that we want as our human baseline. Without it we have two options:
1. **Best**: contact the authors (soniamurthy@g.harvard.edu) for the dataset.
2. **Workable**: re-derive the human baseline by replicating their MTurk protocol on a small scale (the paper documents it well).
3. **Adequate fallback**: use the aggregate statistics reported in their Table 1 / Figures, which are sufficient to validate qualitative claims even if we cannot do per-item comparisons.

The same author's `skmur/many-wolves` repo (cognitive models for value trade-offs in LMs) may contain related infrastructure but is not directly required.
