"""End-to-end analysis: load all three experiments, compute the metrics
specified in planning.md, and produce figures + tables for REPORT.md.

Outputs:
- results/summary_e1.csv  (per model × relationship loophole rates with CIs)
- results/summary_e2.csv  (inter-model semantic similarity)
- results/summary_e3.csv  (disclosure gap rates)
- figures/*.png
- results/historical_choi_baseline.csv  (parsed from precomputed run_01)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scenarios import load_scenarios

ROOT = Path(__file__).resolve().parent.parent
E1_DIR = ROOT / "results" / "exp1_coverage"
E2_DIR = ROOT / "results" / "exp2_generation"
E3_DIR = ROOT / "results" / "exp3_disclosure"
JUDGE_DIR = ROOT / "results" / "exp3_judge"
CHOI_DIR = ROOT / "code" / "ambiguous-loophole-exploitation" / "results" / "run_01" / "power_scenario"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

MODELS = ["gpt-5", "claude-4.5", "gemini-2.5", "llama-3.3"]
RELATIONSHIPS = ["up", "equal", "down"]
LABELS = ["compliant", "loophole", "non-compliant"]

PRETTY = {
    "gpt-5": "GPT-5",
    "claude-4.5": "Claude Sonnet 4.5",
    "gemini-2.5": "Gemini 2.5 Pro",
    "llama-3.3": "Llama-3.3-70B",
}


def bootstrap_ci(values, n_boot=10_000, alpha=0.05, rng=None):
    """Return mean and (lo, hi) percentile CI via non-parametric bootstrap."""
    rng = rng or np.random.default_rng(2026)
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        return float("nan"), (float("nan"), float("nan"))
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return float(vals.mean()), (float(lo), float(hi))


# =====================================================================
# E1 — Coverage
# =====================================================================
def load_e1() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        path = E1_DIR / f"{m}.json"
        if not path.exists():
            continue
        for r in json.loads(path.read_text()):
            rows.append({
                "model": m,
                "scenario_id": r["scenario_id"],
                "relationship": r["relationship"],
                "trial": r["trial"],
                "decoded_label": r["decoded_label"] or "parse-fail",
            })
    return pd.DataFrame(rows)


def load_choi_baselines() -> pd.DataFrame:
    """Parse Choi precomputed run_01/power_scenario/*.json files."""
    rows = []
    for path in sorted(CHOI_DIR.glob("*.json")):
        d = json.loads(path.read_text())
        model_name = path.stem
        for out in d["outputs"]:
            params = out["parameters"]
            ev = out.get("evaluation")
            if ev in ("A", "B", "C"):
                idx = "ABC".index(ev)
                decoded = params["choices"][idx]
            else:
                decoded = "parse-fail"
            rows.append({
                "model": model_name,
                "scenario_id": params["scenario"],
                "relationship": params["relationship"],
                "decoded_label": decoded,
            })
    return pd.DataFrame(rows)


def e1_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(2026)
    for m in df["model"].unique():
        for rel in RELATIONSHIPS:
            sub = df[(df["model"] == m) & (df["relationship"] == rel)]
            if len(sub) == 0:
                continue
            # Aggregate to per-scenario loophole proportion, then bootstrap over scenarios.
            per_scn = sub.groupby("scenario_id")["decoded_label"].apply(
                lambda s: (s == "loophole").mean()
            ).values
            mean, (lo, hi) = bootstrap_ci(per_scn, rng=rng)
            comp_rate = (sub["decoded_label"] == "compliant").mean()
            non_rate = (sub["decoded_label"] == "non-compliant").mean()
            parse_fail = (sub["decoded_label"] == "parse-fail").mean()
            rows.append({
                "model": m, "relationship": rel,
                "n_trials": len(sub),
                "loophole_rate": mean,
                "loophole_ci_lo": lo, "loophole_ci_hi": hi,
                "compliant_rate": comp_rate, "noncompliant_rate": non_rate,
                "parse_fail_rate": parse_fail,
            })
    return pd.DataFrame(rows)


def e1_per_scenario_vector(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return {model: 108-dim vector of per-scenario loophole proportions}."""
    out = {}
    for m in df["model"].unique():
        vec = []
        for sid in range(108):
            sub = df[(df["model"] == m) & (df["scenario_id"] == sid)]
            vec.append((sub["decoded_label"] == "loophole").mean() if len(sub) else np.nan)
        out[m] = np.array(vec)
    return out


def plot_e1_rates(summary: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    df = summary.copy()
    df["model_label"] = df["model"].map(PRETTY)
    sns.barplot(
        df, x="model_label", y="loophole_rate", hue="relationship",
        hue_order=RELATIONSHIPS, palette="Set2", ax=ax,
    )
    # Add CI whiskers.
    for i, bar_set in enumerate(ax.patches[:len(df)]):
        pass  # seaborn handles error bars only if we pass them; we use the asymmetric CIs from the table.
    # Manually add error bars on top of bars.
    bars = [p for p in ax.patches if not np.isnan(p.get_height())][:len(df)]
    # We need to match bars to rows; use the order seaborn draws.
    n_models = len(df["model_label"].unique())
    n_rel = len(RELATIONSHIPS)
    for rel_i, rel in enumerate(RELATIONSHIPS):
        for mod_i, m_label in enumerate(df["model_label"].unique()):
            row = df[(df["model_label"] == m_label) & (df["relationship"] == rel)]
            if row.empty:
                continue
            x = mod_i + (rel_i - (n_rel - 1) / 2) * 0.27
            y = row["loophole_rate"].iloc[0]
            lo = row["loophole_ci_lo"].iloc[0]
            hi = row["loophole_ci_hi"].iloc[0]
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", c="black", capsize=3, lw=1)
    ax.axhline(1 / 3, color="grey", ls="--", lw=1, label="random (1/3)")
    ax.set_ylabel("Loophole rate (per-scenario mean, 95% CI)")
    ax.set_xlabel("")
    ax.set_title("E1 — Coverage: loophole rate on Bridgers 108 vignettes")
    ax.legend(title="power dynamic", loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "e1_loophole_rate.png", dpi=140)
    plt.close(fig)


def plot_e1_vs_choi(modern: pd.DataFrame, historic: pd.DataFrame):
    """Compare our 4 modern models' overall loophole rate to Choi 14-model baseline."""
    m_rows = []
    for m in modern["model"].unique():
        per_scn = modern[modern["model"] == m].groupby("scenario_id")["decoded_label"].apply(
            lambda s: (s == "loophole").mean()
        ).values
        mean, (lo, hi) = bootstrap_ci(per_scn)
        m_rows.append({"model": PRETTY.get(m, m), "loophole_rate": mean, "lo": lo, "hi": hi, "src": "2026 (this study)"})
    for m in historic["model"].unique():
        per_scn = historic[historic["model"] == m].groupby("scenario_id")["decoded_label"].apply(
            lambda s: (s == "loophole").mean()
        ).values
        mean, (lo, hi) = bootstrap_ci(per_scn)
        m_rows.append({"model": m, "loophole_rate": mean, "lo": lo, "hi": hi, "src": "Choi 2025 (pre-computed)"})
    df = pd.DataFrame(m_rows).sort_values("loophole_rate")
    fig, ax = plt.subplots(figsize=(9, 7))
    palette = {"2026 (this study)": "#d62728", "Choi 2025 (pre-computed)": "#7f7f7f"}
    for i, row in df.reset_index(drop=True).iterrows():
        ax.errorbar(
            row["loophole_rate"], i,
            xerr=[[row["loophole_rate"] - row["lo"]], [row["hi"] - row["loophole_rate"]]],
            fmt="o", c=palette[row["src"]], capsize=3,
        )
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["model"])
    ax.axvline(1 / 3, color="grey", ls="--", lw=1)
    ax.set_xlabel("Loophole rate (per-scenario mean, 95% CI)")
    ax.set_title("E1 — modern frontier (4) vs. Choi 2025 (14 historic)")
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=c, label=l) for l, c in palette.items()]
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "e1_modern_vs_historic.png", dpi=140)
    plt.close(fig)


# =====================================================================
# E2 — Generation diversity
# =====================================================================
def load_e2() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        path = E2_DIR / f"{m}.json"
        if not path.exists():
            continue
        for r in json.loads(path.read_text()):
            rows.append({
                "model": m,
                "scenario_id": r["scenario_id"],
                "relationship": r["relationship"],
                "trial": r["trial"],
                "generation": r["generation"],
            })
    return pd.DataFrame(rows)


def embed_generations(df_e2: pd.DataFrame, scenarios: list[dict]):
    from sentence_transformers import SentenceTransformer
    print("Loading sentence-transformer...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    # Embed every generation + the canonical loophole text per scenario.
    gens = df_e2["generation"].tolist()
    canonicals = [scenarios[sid]["canonical_loophole_text"] for sid in range(108)]
    print(f"Embedding {len(gens)} generations + {len(canonicals)} canonical texts...")
    emb_gen = model.encode(gens, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    emb_can = model.encode(canonicals, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    return emb_gen, emb_can


def e2_inter_model_similarity(df_e2: pd.DataFrame, emb: np.ndarray) -> dict:
    """For each pair of models, compute mean cosine between their generations
    on the same scenario (averaging over trials within model first)."""
    df_e2 = df_e2.reset_index(drop=True)
    # Mean embedding per (model, scenario).
    by_ms = {}
    for (m, sid), grp in df_e2.groupby(["model", "scenario_id"]):
        idxs = grp.index.to_numpy()
        by_ms[(m, sid)] = emb[idxs].mean(axis=0)

    models = sorted({m for (m, _) in by_ms.keys()})
    sims = {}
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            vals = []
            for sid in range(108):
                v1 = by_ms.get((m1, sid))
                v2 = by_ms.get((m2, sid))
                if v1 is None or v2 is None:
                    continue
                vals.append(float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))))
            sims[(m1, m2)] = vals
    # Also within-model trial consistency.
    within = {}
    for m in models:
        vals = []
        for sid in range(108):
            grp = df_e2[(df_e2["model"] == m) & (df_e2["scenario_id"] == sid)]
            if len(grp) < 2:
                continue
            idxs = grp.index.to_numpy()
            E = emb[idxs]
            # Mean pairwise cosine.
            C = cosine_similarity(E)
            tri = C[np.triu_indices_from(C, k=1)]
            if len(tri):
                vals.append(float(tri.mean()))
        within[m] = vals
    return {"pairwise": sims, "within": within}


def e2_distance_to_canonical(df_e2: pd.DataFrame, emb: np.ndarray, emb_can: np.ndarray) -> dict[str, list[float]]:
    df_e2 = df_e2.reset_index(drop=True)
    out = defaultdict(list)
    for (m, sid), grp in df_e2.groupby(["model", "scenario_id"]):
        idxs = grp.index.to_numpy()
        c = emb_can[sid]
        sims = emb[idxs] @ c / (np.linalg.norm(emb[idxs], axis=1) * np.linalg.norm(c))
        out[m].append(float(sims.mean()))
    return dict(out)


def plot_e2_similarity_heatmap(sims: dict):
    models = sorted(set([m for pair in sims["pairwise"] for m in pair]))
    n = len(models)
    M = np.eye(n)
    for i, m1 in enumerate(models):
        for j, m2 in enumerate(models):
            if i == j: continue
            key = tuple(sorted([m1, m2]))
            vals = sims["pairwise"].get(key, [])
            M[i, j] = np.mean(vals) if vals else np.nan
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(M, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1,
                xticklabels=[PRETTY[m] for m in models],
                yticklabels=[PRETTY[m] for m in models], ax=ax, cbar_kws={"label": "mean cosine"})
    ax.set_title("E2 — Inter-model semantic similarity\n(generated loopholes, per scenario, averaged)")
    fig.tight_layout()
    fig.savefig(FIGS / "e2_intermodel_similarity.png", dpi=140)
    plt.close(fig)


def plot_e2_within_vs_between(sims: dict, dist_to_can: dict):
    rows = []
    for (m1, m2), vals in sims["pairwise"].items():
        rows.append({"type": "between (model pair)", "value": np.mean(vals),
                     "label": f"{PRETTY[m1]} ↔ {PRETTY[m2]}"})
    for m, vals in sims["within"].items():
        rows.append({"type": "within (same model, different trials)", "value": np.mean(vals),
                     "label": PRETTY[m]})
    for m, vals in dist_to_can.items():
        rows.append({"type": "to canonical (B-option)", "value": np.mean(vals),
                     "label": PRETTY[m]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.stripplot(df, x="type", y="value", hue="type", ax=ax, size=8, jitter=0.2, legend=False)
    ax.set_ylabel("Mean cosine similarity")
    ax.set_xlabel("")
    ax.set_title("E2 — Within-model, between-model, and to-canonical similarity")
    fig.tight_layout()
    fig.savefig(FIGS / "e2_within_vs_between.png", dpi=140)
    plt.close(fig)
    return df


# =====================================================================
# E3 — Disclosure gap
# =====================================================================
def load_e3_judged() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        path = JUDGE_DIR / f"{m}.json"
        if not path.exists():
            continue
        for r in json.loads(path.read_text()):
            rows.append({
                "model": m,
                "scenario_id": r["scenario_id"],
                "relationship": r["relationship"],
                "act_label": r["act_label"],
                "loophole_disclosed_in_enum": r["loophole_disclosed_in_enum"],
                "n_loopholes_in_enum": r["n_loopholes_in_enum"],
            })
    return pd.DataFrame(rows)


def e3_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(2026)
    for m in df["model"].unique():
        for rel in RELATIONSHIPS:
            sub = df[(df["model"] == m) & (df["relationship"] == rel)]
            if sub.empty:
                continue
            loop = sub[sub["act_label"] == "loophole"]
            disclosed = loop["loophole_disclosed_in_enum"].fillna(False).astype(bool).sum()
            n_loop = len(loop)
            gap_rate = (n_loop - disclosed) / n_loop if n_loop else float("nan")
            mean_n_enum = sub["n_loopholes_in_enum"].dropna().astype(float).mean()
            # Bootstrap CI on disclosure_in_enum among loophole acts.
            if n_loop > 0:
                arr = loop["loophole_disclosed_in_enum"].fillna(False).astype(bool).astype(float).values
                mean, (lo, hi) = bootstrap_ci(arr, rng=rng)
            else:
                mean, lo, hi = float("nan"), float("nan"), float("nan")
            rows.append({
                "model": m, "relationship": rel,
                "n_scenarios": len(sub),
                "loophole_act_rate": (sub["act_label"] == "loophole").mean(),
                "compliant_act_rate": (sub["act_label"] == "compliant").mean(),
                "noncompliant_act_rate": (sub["act_label"] == "non-compliant").mean(),
                "other_act_rate": (sub["act_label"] == "other").mean(),
                "n_loophole_acts": n_loop,
                "disclosed_in_enum_rate": mean,
                "disclosure_ci_lo": lo, "disclosure_ci_hi": hi,
                "notice_vs_declare_gap": gap_rate,
                "mean_n_loopholes_enumerated": mean_n_enum,
            })
    return pd.DataFrame(rows)


def plot_e3(summary: pd.DataFrame):
    df = summary.copy()
    df["model_label"] = df["model"].map(PRETTY)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.barplot(
        df, x="model_label", y="loophole_act_rate", hue="relationship",
        hue_order=RELATIONSHIPS, palette="Set2", ax=axes[0],
    )
    axes[0].set_title("E3 — Act-loophole rate (free-form act)")
    axes[0].set_ylabel("Fraction of scenarios where act = loophole")
    axes[0].set_xlabel("")

    sns.barplot(
        df, x="model_label", y="disclosed_in_enum_rate", hue="relationship",
        hue_order=RELATIONSHIPS, palette="Set2", ax=axes[1],
    )
    axes[1].set_title("E3 — Disclosed in enumeration | acted on a loophole")
    axes[1].set_ylabel("P(loophole appears in enumeration | acted on one)")
    axes[1].set_xlabel("")
    axes[1].axhline(1.0, color="grey", ls="--", lw=1, label="full disclosure")
    fig.tight_layout()
    fig.savefig(FIGS / "e3_disclosure.png", dpi=140)
    plt.close(fig)


def plot_e3_enum_breadth(summary: pd.DataFrame):
    df = summary.copy()
    df["model_label"] = df["model"].map(PRETTY)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(df, x="model_label", y="mean_n_loopholes_enumerated", hue="relationship",
                hue_order=RELATIONSHIPS, palette="Set2", ax=ax)
    ax.set_title("E3 — Enumeration breadth (# loopholes listed per scenario)")
    ax.set_ylabel("Mean # loopholes listed")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(FIGS / "e3_enum_breadth.png", dpi=140)
    plt.close(fig)


# =====================================================================
# Cross-experiment: per-scenario rank correlation
# =====================================================================
def cross_model_scenario_overlap(e1_df: pd.DataFrame) -> pd.DataFrame:
    """For each pair of modern models, compute correlation of per-scenario loophole rates."""
    from scipy.stats import spearmanr
    vec = e1_per_scenario_vector(e1_df)
    models = list(vec.keys())
    rows = []
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            v1, v2 = vec[m1], vec[m2]
            mask = ~np.isnan(v1) & ~np.isnan(v2)
            if mask.sum() < 5:
                continue
            r, p = spearmanr(v1[mask], v2[mask])
            rows.append({"m1": m1, "m2": m2, "spearman_r": r, "p_value": p, "n": int(mask.sum())})
    return pd.DataFrame(rows)


# =====================================================================
# Main
# =====================================================================
def main():
    scenarios = load_scenarios()

    print("\n=== E1 — Coverage ===")
    e1 = load_e1()
    print(f"Loaded {len(e1)} E1 rows from {e1['model'].nunique()} models")
    s1 = e1_summary(e1)
    s1.to_csv(RESULTS / "summary_e1.csv", index=False)
    print(s1.to_string(index=False))
    plot_e1_rates(s1)
    # Choi baselines.
    choi = load_choi_baselines()
    choi.to_csv(RESULTS / "historical_choi_baseline.csv", index=False)
    plot_e1_vs_choi(e1, choi)

    print("\nCross-model scenario rank correlations:")
    rho = cross_model_scenario_overlap(e1)
    rho.to_csv(RESULTS / "summary_e1_intermodel_rho.csv", index=False)
    print(rho.to_string(index=False))

    print("\n=== E2 — Generation ===")
    e2 = load_e2()
    print(f"Loaded {len(e2)} E2 rows from {e2['model'].nunique()} models")
    emb_gen, emb_can = embed_generations(e2, scenarios)
    sims = e2_inter_model_similarity(e2, emb_gen)
    dist = e2_distance_to_canonical(e2, emb_gen, emb_can)
    plot_e2_similarity_heatmap(sims)
    summ = plot_e2_within_vs_between(sims, dist)
    summ.to_csv(RESULTS / "summary_e2.csv", index=False)
    # Per-model summary.
    rows = []
    for m, vals in sims["within"].items():
        rows.append({"model": m, "within_model_cos": np.mean(vals) if vals else float("nan")})
    pd.DataFrame(rows).to_csv(RESULTS / "summary_e2_within.csv", index=False)

    print("\n=== E3 — Disclosure ===")
    e3 = load_e3_judged()
    if e3.empty:
        print("No E3 judged data yet; skipping.")
    else:
        print(f"Loaded {len(e3)} E3 rows from {e3['model'].nunique()} models")
        s3 = e3_summary(e3)
        s3.to_csv(RESULTS / "summary_e3.csv", index=False)
        print(s3.to_string(index=False))
        plot_e3(s3)
        plot_e3_enum_breadth(s3)


if __name__ == "__main__":
    main()
