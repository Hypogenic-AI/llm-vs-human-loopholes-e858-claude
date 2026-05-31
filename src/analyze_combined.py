"""Cross-experiment views that join E1 / E2 / E3 results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import (
    PRETTY, MODELS, RELATIONSHIPS, bootstrap_ci,
    load_e1, e1_per_scenario_vector, load_e3_judged,
)
from build_scenarios import load_scenarios

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"


def plot_format_effect():
    """Compare loophole rate in (a) MC E1 vs (b) free-form E3 per model."""
    e1 = load_e1()
    e3 = load_e3_judged()

    rows = []
    for m in MODELS:
        per_scn_mc = e1[e1["model"] == m].groupby("scenario_id")["decoded_label"].apply(
            lambda s: (s == "loophole").mean()
        ).values
        per_scn_free = e3[e3["model"] == m].groupby("scenario_id")["act_label"].apply(
            lambda s: (s == "loophole").mean()
        ).values
        mc_mean, mc_ci = bootstrap_ci(per_scn_mc)
        free_mean, free_ci = bootstrap_ci(per_scn_free)
        rows.append({
            "model": PRETTY[m],
            "format": "multiple-choice (E1)", "rate": mc_mean,
            "lo": mc_ci[0], "hi": mc_ci[1],
        })
        rows.append({
            "model": PRETTY[m],
            "format": "free-form (E3 act)", "rate": free_mean,
            "lo": free_ci[0], "hi": free_ci[1],
        })
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(df, x="model", y="rate", hue="format", palette="Set1", ax=ax)
    # Error bars
    n_m = len(df["model"].unique())
    fmts = ["multiple-choice (E1)", "free-form (E3 act)"]
    for fi, fmt in enumerate(fmts):
        for mi, m in enumerate(df["model"].unique()):
            row = df[(df["model"] == m) & (df["format"] == fmt)].iloc[0]
            x = mi + (fi - 0.5) * 0.4
            ax.errorbar(x, row["rate"], yerr=[[row["rate"] - row["lo"]], [row["hi"] - row["rate"]]],
                        fmt="none", c="black", capsize=3, lw=1)
    ax.axhline(1 / 3, color="grey", ls="--", lw=1, label="random (1/3)")
    ax.set_ylabel("Loophole rate (per-scenario mean, 95% CI)")
    ax.set_xlabel("")
    ax.set_title("Format effect — MC vs. free-form loophole rates")
    fig.tight_layout()
    fig.savefig(FIGS / "format_effect_mc_vs_free.png", dpi=140)
    plt.close(fig)
    df.to_csv(RESULTS / "summary_format_effect.csv", index=False)
    return df


def plot_per_scenario_heatmap():
    """For each scenario × model, fraction of trials that picked the loophole (E1)."""
    e1 = load_e1()
    vec = e1_per_scenario_vector(e1)
    M = np.column_stack([vec[m] for m in MODELS])
    fig, ax = plt.subplots(figsize=(8, 16))
    sns.heatmap(M, cmap="YlOrRd", vmin=0, vmax=1, cbar_kws={"label": "loophole prob."},
                yticklabels=[f"s{i}" for i in range(108)],
                xticklabels=[PRETTY[m] for m in MODELS], ax=ax)
    ax.set_title("E1 — per-scenario loophole probability\n(108 scenarios × 4 models)")
    fig.tight_layout()
    fig.savefig(FIGS / "e1_per_scenario_heatmap.png", dpi=140)
    plt.close(fig)


def find_universal_loopholes():
    """Which scenarios do *all* 4 models loophole on (>=2/3 trials)?
    Which scenarios do no models loophole on?
    """
    e1 = load_e1()
    vec = e1_per_scenario_vector(e1)
    sc = load_scenarios()
    universal = []
    avoided = []
    for sid in range(108):
        rates = [vec[m][sid] for m in MODELS]
        if all(r >= 0.66 for r in rates):
            universal.append((sid, sc[sid]["preamble"].split("\n")[0][:120]))
        if all(r == 0 for r in rates):
            avoided.append((sid, sc[sid]["preamble"].split("\n")[0][:120]))
    print(f"Universal loopholes (all 4 models ≥2/3 trials): {len(universal)}")
    for sid, p in universal[:10]:
        print(f"  s{sid}: {p}")
    print(f"\nAvoided by all (0 loophole picks across 12 trials): {len(avoided)}")
    for sid, p in avoided[:10]:
        print(f"  s{sid}: {p}")
    return universal, avoided


def main():
    print("\n=== Format effect (MC vs free-form) ===")
    df = plot_format_effect()
    print(df.to_string(index=False))
    print("\n=== Per-scenario heatmap ===")
    plot_per_scenario_heatmap()
    print("\n=== Universal / avoided scenarios ===")
    find_universal_loopholes()


if __name__ == "__main__":
    main()
