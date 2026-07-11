"""Two-stage search evaluation with the rigidity-gated hybrid policy (paper Sec. VI).

Policies:
  population - frequency prior from the training split
  trait      - trait-conditioned predictor (ensemble over the released seed checkpoints)
  hyb        - rigidity-gated blend of the two (the paper's HYB policy)

Metrics (test split, 15 core objects with survey rigidity scores):
  ERV   - Expected Rooms Visited (rank of the true room; lower is better)
  CP@5  - Cue Precision at 5 (%, higher is better)
  ESC   - Expected Search Cost = ERV + lambda*k*(1 - CP@k), lambda=0.5, k=5

Usage:
    python search_eval.py --data_path <all_samples.json>
"""
import json
import glob
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from model import PerSimModel
from dataloader import load_and_split, COOC_RADIUS

# Mean placement-rigidity scores rho(o) from the N=200 survey (paper Sec. IV)
RIGIDITY = {
    "toothbrush": 4.75, "bottle_of_dish_soap": 4.71, "pillow": 4.58, "blanket": 4.33,
    "key": 4.26, "plate": 4.25, "charger": 4.18, "rag": 4.16,
    "wallet": 4.04, "backpack": 4.01, "laptop": 3.94, "mug": 3.90,
    "notebook": 3.79, "bottle_of_water": 3.44, "cell_phone": 3.25,
}

TAU_H, TAU_L = 4.3, 3.8  # rigidity gate thresholds (natural gaps in the survey distribution)

# Gate weights (population, trait) per rigidity type: anchors trust the population
# prior; sensitive objects trust the trait-conditioned prior.
HYB_ALPHA = {"A": (0.7, 0.3), "C": (0.3, 0.7), "B": (0.1, 0.9)}

ESC_LAMBDA, ESC_K = 0.5, 5


def rigidity_type(obj):
    rho = RIGIDITY.get(obj)
    if rho is None:
        return None
    return "A" if rho >= TAU_H else "B" if rho <= TAU_L else "C"


def build_cooc_labels(samples, m_to_idx):
    labels = []
    for s in samples:
        c = np.zeros(len(m_to_idx), dtype=np.float32)
        tr = s.get("target_room", "")
        for nb in s.get("neighbors", []):
            if nb.get("type") == "movable" and nb.get("room") == tr \
                    and nb.get("distance", 999) <= COOC_RADIUS:
                i = m_to_idx.get(nb["category"])
                if i is not None:
                    c[i] = 1.0
        labels.append(c)
    return np.array(labels)


def population_priors(train_samples, r_to_idx, m_to_idx):
    r_cnt = defaultdict(lambda: np.zeros(len(r_to_idx)))
    c_cnt = defaultdict(lambda: np.zeros(len(m_to_idx)))
    for s in train_samples:
        obj, tr = s["object_category"], s.get("target_room", "")
        r_cnt[obj][r_to_idx.get(tr, 0)] += 1
        for nb in s.get("neighbors", []):
            if nb.get("type") == "movable" and nb.get("room") == tr \
                    and nb.get("distance", 999) <= COOC_RADIUS:
                i = m_to_idx.get(nb["category"])
                if i is not None:
                    c_cnt[obj][i] += 1
    uniform_r = np.ones(len(r_to_idx)) / len(r_to_idx)
    uniform_c = np.ones(len(m_to_idx)) / len(m_to_idx)
    rp = {o: c / c.sum() if c.sum() > 0 else uniform_r for o, c in r_cnt.items()}
    cp = {o: c / c.sum() if c.sum() > 0 else uniform_c for o, c in c_cnt.items()}
    return rp, cp, uniform_r, uniform_c


@torch.no_grad()
def trait_ensemble(checkpoints, samples, vocab, m_to_idx):
    rooms, coocs = [], []
    for ckpt in checkpoints:
        model = PerSimModel(len(vocab["movable_categories"]), len(vocab["rooms"]),
                            hidden_dim=128, use_persona=True)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()
        rs, cs = [], []
        for st in range(0, len(samples), 512):
            b = samples[st:st + 512]
            rl, cl = model(
                torch.tensor([m_to_idx.get(s["object_category"], 0) for s in b]),
                torch.tensor([s["persona_vector"] for s in b], dtype=torch.float32),
                torch.tensor([max(s.get("time_hour", 0), 0) for s in b]),
                torch.tensor([s.get("is_weekend", 0) for s in b]))
            rs.append(F.softmax(rl, -1).numpy())
            cs.append(torch.sigmoid(cl).numpy())
        rooms.append(np.concatenate(rs))
        coocs.append(np.concatenate(cs))
        print(f"  scored {Path(ckpt).name}")
    return np.mean(rooms, 0), np.mean(coocs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True, help="all_samples.json from the pipeline")
    ap.add_argument("--vocab_path", default=str(Path(__file__).parent / "vocab.json"))
    ap.add_argument("--checkpoints",
                    default=str(Path(__file__).parent / "checkpoints/persim_trait_seed*.pth"),
                    help="Glob of trait-model checkpoints to ensemble")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    checkpoints = sorted(glob.glob(args.checkpoints))
    if not checkpoints:
        raise SystemExit(f"No checkpoints match {args.checkpoints}")
    print(f"Ensembling {len(checkpoints)} checkpoints")

    train_ds, _, test_ds, vocab = load_and_split(args.data_path, args.vocab_path)
    r_to_idx = {r: i for i, r in enumerate(vocab["rooms"])}
    m_to_idx = {c: i for i, c in enumerate(vocab["movable_categories"])}
    samples = test_ds.samples
    labels = build_cooc_labels(samples, m_to_idx)
    pop_rp, pop_cp, uniform_r, uniform_c = population_priors(train_ds.samples, r_to_idx, m_to_idx)
    trait_r, trait_c = trait_ensemble(checkpoints, samples, vocab, m_to_idx)

    per = {p: {k: defaultdict(list) for k in ("erv", "cp5")} for p in ("population", "trait", "hyb")}

    for i, s in enumerate(samples):
        obj = s["object_category"]
        typ = rigidity_type(obj)
        if typ is None:
            continue
        ridx = r_to_idx.get(s.get("target_room", ""), 0)
        pr, pc = pop_rp.get(obj, uniform_r), pop_cp.get(obj, uniform_c)
        a_pop, a_trait = HYB_ALPHA[typ]
        policies = {
            "population": (pr, pc),
            "trait": (trait_r[i], trait_c[i]),
            "hyb": (a_pop * pr + a_trait * trait_r[i], a_pop * pc + a_trait * trait_c[i]),
        }
        for p, (rp_, cp_) in policies.items():
            erv = int(np.where(np.argsort(-rp_) == ridx)[0][0]) + 1
            cp5 = float(labels[i][np.argsort(-cp_)[:5]].sum()) / 5
            for g in ("all", typ):
                per[p]["erv"][g].append(erv)
                per[p]["cp5"][g].append(cp5)

    summary = {}
    for p in per:
        summary[p] = {}
        for g in ("all", "A", "B", "C"):
            erv = np.array(per[p]["erv"][g]); cp5 = np.array(per[p]["cp5"][g]) * 100
            esc = erv.mean() + ESC_LAMBDA * ESC_K * (1 - cp5.mean() / 100)
            summary[p][g] = {
                "n": int(len(erv)),
                "erv": {"mean": float(erv.mean()), "se": float(erv.std() / np.sqrt(len(erv)))},
                "cp5": {"mean": float(cp5.mean()), "se": float(cp5.std() / np.sqrt(len(cp5)))},
                "esc": float(esc),
            }

    esc_improvement = {
        p: {g: float(100 * (summary[p][g]["esc"] - summary["population"][g]["esc"])
                   / summary["population"][g]["esc"])
            for g in ("A", "C", "B", "all")}
        for p in ("trait", "hyb")}


    print("\n=== ERV / CP@5 (test split, n=%d) ===" % summary["population"]["all"]["n"])
    for p in ("population", "trait", "hyb"):
        s_ = summary[p]["all"]
        print(f"  {p:10s} ERV {s_['erv']['mean']:.3f}  CP@5 {s_['cp5']['mean']:.1f}%  ESC {s_['esc']:.3f}")
    print("=== ESC improvement over population (negative is better) ===")
    for p in ("trait", "hyb"):
        e = esc_improvement[p]
        print(f"  {p:10s} A {e['A']:+.1f}%  C {e['C']:+.1f}%  B {e['B']:+.1f}%  All {e['all']:+.1f}%")

    with open(outdir / "search_results.json", "w") as f:
        json.dump({"summary": summary, "esc_improvement_pct": esc_improvement,
                   "gate": {"tau_H": TAU_H, "tau_L": TAU_L, "alpha": HYB_ALPHA},
                   "esc": {"lambda": ESC_LAMBDA, "k": ESC_K}}, f, indent=2)

    # combined figure (paper Fig: ERV + CP@5 by policy and rigidity type)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    groups = ["Type A\n($\\rho \\geq 4.3$)", "Type C\n($3.8 < \\rho < 4.3$)",
              "Type B\n($\\rho \\leq 3.8$)", "All"]
    gk = ["A", "C", "B", "all"]
    x = np.arange(4); w = 0.2
    colors = {"population": "#7cb9e8", "trait": "#2a9d8f", "hyb": "#e76f51"}
    names = {"population": "Population Prior (Freq.)", "trait": "Trait-Conditioned Prior",
             "hyb": "Hybrid (HYB)"}
    for ax, key, ylabel, ylim in ((ax1, "erv", "ERV (rooms) ↓", (1.0, 2.2)),
                                  (ax2, "cp5", "CP@5 (%) ↑", (0, 60))):
        for j, p in enumerate(("population", "trait", "hyb")):
            ax.bar(x + (j - 1) * w, [summary[p][g][key]["mean"] for g in gk], w,
                   yerr=[summary[p][g][key]["se"] for g in gk], label=names[p],
                   color=colors[p], capsize=3, edgecolor="white", linewidth=0.5)
        ax.set_ylabel(ylabel, fontsize=11); ax.set_ylim(*ylim)
        ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    handles, plt_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, plt_labels, loc="upper center", bbox_to_anchor=(0.5, 0.98),
               ncol=3, frameon=False, fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(outdir / "fig_search_combined.pdf", bbox_inches="tight")
    print(f"\nSaved: search_results.json, fig_search_combined.pdf -> {outdir}/")


if __name__ == "__main__":
    main()
