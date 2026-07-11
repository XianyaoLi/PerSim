"""Dual-layer human-study validation (paper Sec. V, Figs. 4-5).

Reproduces, from the released de-identified data:
  Layer 1 - behavioral plausibility of synthetic transitions
           (participant-level one-sample t-test vs. the pre-registered 3.5 threshold)
  Layer 2 - blinded A/B preference for the trait-conditioned prediction,
           stratified by placement-rigidity type (Wilson CIs; chi-square A vs. B)

Usage:
    python validation_stats.py                      # uses data/human_study_round2.jsonl
    python validation_stats.py --data <path> --outdir <dir>
"""
import json
import argparse
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# Placement-rigidity types from the N=200 survey (paper Sec. IV):
# A = anchor (rho >= 4.3), B = sensitive (rho <= 3.8), C = moderate (in between)
OBJECT_TYPE = {
    "toothbrush": "A", "bottle_of_dish_soap": "A", "pillow": "A", "blanket": "A",
    "mug": "C", "laptop": "C", "wallet": "C", "key": "C",
    "plate": "C", "charger": "C", "rag": "C", "backpack": "C",
    "cell_phone": "B", "bottle_of_water": "B", "notebook": "B",
}

PLAUSIBILITY_THRESHOLD = 3.5  # pre-registered acceptance threshold

DPI = 300
COL_W = 3.45
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "figure.dpi": DPI, "savefig.dpi": DPI,
    "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 3, "ytick.major.size": 3,
})
C_BLUE, C_RED, C_GRAY, C_LIGHT, C_ACCENT = "#2166AC", "#B2182B", "#636363", "#D1E5F0", "#EF8A62"


def wilson_ci(wins, total, z=1.96):
    rate = wins / total
    denom = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denom
    margin = z * np.sqrt((rate * (1 - rate) + z**2 / (4 * total)) / total) / denom
    return rate, center - margin, center + margin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/human_study_round2.jsonl")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in open(args.data)]

    # ── Layer 1: plausibility (catch trials excluded) ──
    all_ratings, per_participant = [], []
    for r in records:
        ratings = [v["mov"] for k, v in r["layer1_ratings"].items()
                   if not k.startswith("CATCH") and v.get("mov") is not None]
        all_ratings.extend(ratings)
        if ratings:
            per_participant.append(np.mean(ratings))
    all_ratings = np.array(all_ratings, dtype=float)
    per_participant = np.array(per_participant)

    l1_mean = per_participant.mean()
    l1_ci95 = 1.96 * per_participant.std(ddof=1) / np.sqrt(len(per_participant))
    t_stat, p_l1 = stats.ttest_1samp(per_participant, PLAUSIBILITY_THRESHOLD)

    print(f"Layer 1 | {len(all_ratings)} ratings from {len(per_participant)} participants")
    print(f"  mean plausibility = {l1_mean:.2f} +- {l1_ci95:.2f} (95% CI)")
    print(f"  one-sample t-test vs {PLAUSIBILITY_THRESHOLD}: t = {t_stat:.2f}, p = {p_l1:.2e}")

    # ── Layer 2: trait win rate by rigidity type (ties excluded) ──
    type_stats = {}
    for typ in ["A", "C", "B"]:
        wins = total = 0
        for r in records:
            for obj, t in OBJECT_TYPE.items():
                if t != typ:
                    continue
                pref = r["layer2_preference"].get(obj)
                if pref is None or pref == "tie":
                    continue
                total += 1
                wins += bool(r["layer2_trait_wins"].get(obj))
        rate, lo, hi = wilson_ci(wins, total)
        type_stats[typ] = {"wins": wins, "total": total, "rate": rate, "ci_lo": lo, "ci_hi": hi}
        print(f"Layer 2 | Type {typ}: trait wins {wins}/{total} = {rate*100:.1f}% "
              f"(95% CI {lo*100:.1f}-{hi*100:.1f})")

    a, b = type_stats["A"], type_stats["B"]
    chi2, p_l2 = stats.chi2_contingency(np.array([
        [a["wins"], a["total"] - a["wins"]],
        [b["wins"], b["total"] - b["wins"]]]))[:2]
    print(f"Layer 2 | rigidity gradient (A vs B): chi2 = {chi2:.2f}, p = {p_l2:.3f}")

    with open(outdir / "validation_stats.json", "w") as f:
        json.dump({
            "layer1": {"n_ratings": int(len(all_ratings)), "n_participants": int(len(per_participant)),
                       "mean": l1_mean, "ci95": l1_ci95, "threshold": PLAUSIBILITY_THRESHOLD,
                       "t": t_stat, "p": p_l1},
            "layer2": {"by_type": type_stats, "chi2_A_vs_B": chi2, "p_A_vs_B": p_l2},
        }, f, indent=2)

    # ── Fig 4: Layer-1 plausibility histogram ──
    fig1, ax1 = plt.subplots(figsize=(COL_W, 2.0))
    counts, _, patches = ax1.hist(all_ratings, bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
                                  color=C_LIGHT, edgecolor=C_BLUE, linewidth=0.8, alpha=0.85, zorder=2)
    for patch, left in zip(patches, [0.5, 1.5, 2.5, 3.5, 4.5]):
        if left < PLAUSIBILITY_THRESHOLD:
            patch.set_facecolor("#FDDBC7"); patch.set_edgecolor(C_ACCENT)
    ax1.axvline(l1_mean, color=C_RED, linewidth=1.5, zorder=4, label=f"Mean = {l1_mean:.2f}")
    ax1.axvspan(l1_mean - l1_ci95, l1_mean + l1_ci95, alpha=0.2, color=C_RED, zorder=3)
    ax1.axvline(PLAUSIBILITY_THRESHOLD, color=C_GRAY, linewidth=1.0, linestyle="--", zorder=4,
                label=f"Threshold = {PLAUSIBILITY_THRESHOLD}")
    ax1.annotate(f"$\\mu$ = {l1_mean:.2f}", xy=(l1_mean, counts.max() * 0.50),
                 fontsize=7, ha="left", va="center", color=C_RED, fontweight="bold",
                 xytext=(8, 0), textcoords="offset points")
    p_label = "p < 10^{-6}" if p_l1 < 1e-6 else f"p = {p_l1:.1e}"
    ax1.text(0.97, 0.05, f"$t$-test vs. {PLAUSIBILITY_THRESHOLD}: ${p_label}$",
             transform=ax1.transAxes, fontsize=6.5, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_GRAY, alpha=0.9))
    ax1.set_xlabel("Plausibility Rating (1–5)")
    ax1.set_ylabel(f"Count ($N$={len(all_ratings):,} ratings)")
    ax1.set_xticks([1, 2, 3, 4, 5]); ax1.set_xlim(0.3, 5.7)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.5)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    fig1.tight_layout(pad=0.3)
    fig1.savefig(outdir / "fig_layer1_plausibility.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig1)

    # ── Fig 5: Layer-2 win rate by rigidity type ──
    fig2, ax2 = plt.subplots(figsize=(COL_W, 2.0))
    order = ["A", "C", "B"]
    labels = {"A": "Anchor\n(ρ ≥ 4.3)", "C": "Moderate\n(3.8 < ρ < 4.3)",
              "B": "Sensitive\n(ρ ≤ 3.8)"}
    colors = {"A": C_GRAY, "C": C_BLUE, "B": C_RED}
    x = np.arange(3)
    rates = [type_stats[t]["rate"] * 100 for t in order]
    err_lo = [r - type_stats[t]["ci_lo"] * 100 for r, t in zip(rates, order)]
    err_hi = [type_stats[t]["ci_hi"] * 100 - r for r, t in zip(rates, order)]
    ax2.bar(x, rates, width=0.55, color=[colors[t] for t in order],
            edgecolor="white", linewidth=0.5, alpha=0.85, zorder=2)
    ax2.errorbar(x, rates, yerr=[err_lo, err_hi], fmt="none", ecolor="black",
                 elinewidth=0.8, capsize=3, capthick=0.8, zorder=3)
    ax2.axhline(50, color=C_GRAY, linewidth=0.6, linestyle=":", alpha=0.5, zorder=1)
    ax2.text(2.38, 51, "50%", fontsize=6, color=C_GRAY, va="bottom", ha="right")
    for i, (r, t) in enumerate(zip(rates, order)):
        ax2.text(i, r + err_hi[i] + 1.0, f"{r:.1f}%", ha="center", va="bottom",
                 fontsize=7, fontweight="bold", color=colors[t])
    y_br = max(rates) + max(err_hi) + 6
    ax2.plot([0, 0, 2, 2], [y_br - 1, y_br, y_br, y_br - 1], color="black", linewidth=0.7, zorder=4)
    gradient = (type_stats["B"]["rate"] - type_stats["A"]["rate"]) * 100
    ax2.text(1, y_br + 0.5, f"+{gradient:.1f}pp ($\\chi^2$={chi2:.2f}, $p$={p_l2:.3f})",
             ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([labels[t] for t in order])
    ax2.set_ylabel("Trait. Win Rate (%, excl. ties)")
    ax2.set_ylim(0, y_br + 9)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig2.tight_layout(pad=0.3)
    fig2.savefig(outdir / "fig_layer2_rigidity.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig2)

    print(f"\nSaved: validation_stats.json, fig_layer1_plausibility.pdf, "
          f"fig_layer2_rigidity.pdf -> {outdir}/")


if __name__ == "__main__":
    main()
