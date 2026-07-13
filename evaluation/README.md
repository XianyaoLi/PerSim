# PerSim Evaluation

Human-study validation data and (coming soon) the rigidity-gated hybrid policy and search-cost evaluation from [PerSim (arXiv:2607.00022)](https://arxiv.org/abs/2607.00022).

## Data

`data/human_study_round2.jsonl` — de-identified Round-2 responses of the N=200 human study (UF IRB #ET00049546), one record per participant (`P001`–`P200`):

| Field | Meaning |
|---|---|
| `big5_vector` | Participant's Big-Five scores (O/C/E/A/N in [0,1], from BFI-10) |
| `matched_config`, `match_distance` | Nearest discrete persona configuration and its distance (used in the trait-space generalization test) |
| `layer1_ratings` | Layer 1: behavioral-plausibility ratings (1–5) of sampled synthetic transitions — each card presented the object movement together with the resident's persona sketch and the event's trigger and time of day — keyed by transition id; includes catch trials |
| `catch_transition_passed`, `catch_rating` | Layer 1 catch-trial quality control |
| `layer2_ab_positions` | Layer 2: blinded A/B presentation side per object (`trait_left`/`trait_right`) |
| `layer2_preference` | Layer 2: which side the participant preferred per object |
| `layer2_trait_wins` | Whether the trait-conditioned prediction won the blinded comparison |
| `layer2_satisfaction` | Per-object satisfaction rating (1–5) |
| `attention_check_passed` | Global attention-check flag |

All records are pseudonymized; no demographics, free text, or platform identifiers are included. Round-1 responses (the SFT supervision source) are released with the [SFT dataset](https://huggingface.co/datasets/xianyao/persim-sft) as `persim_sft_source_raw.jsonl`.

## Code

### Dual-layer human validation (paper Sec. V, Figs. 4–5)

```bash
pip install -r requirements.txt
python validation_stats.py        # reads data/human_study_round2.jsonl
```

Recomputes, from the released de-identified data:

- **Layer 1** — behavioral plausibility of synthetic transitions, rated in context (persona sketch, event trigger, time of day): 1,000 ratings from 200 participants, mean **3.85 / 5**, one-sample t-test vs. the pre-registered 3.5 threshold: t = 7.93, **p < 10⁻⁶**;
- **Layer 2** — blinded A/B preference stratified by placement rigidity: trait-conditioned predictions are favored significantly more for sensitive (Type B) than anchor (Type A) objects (+7.9 pp, **χ² = 8.02, p = 0.005**), the rigidity-modulated gradient that motivates the gate.

Reference outputs are in [`results/`](results/) (`validation_stats.json` + the two paper figures).

### Rigidity-gated search evaluation (paper Sec. VI)

```bash
python search_eval.py --data_path path/to/all_samples.json
```

Rebuild `all_samples.json` from the [synthetic dataset](https://huggingface.co/datasets/xianyao/persim-synthetic-data) with `../data_generation/generate_relations.py`. The script evaluates three policies on the test split (n = 1,711 queries over the 15 rigidity-scored objects), using the 5-seed ensemble of the paper's trait-conditioned prior shipped in `checkpoints/`:

| Policy | ERV ↓ | CP@5 ↑ | ESC ↓ |
|---|---|---|---|
| population (freq.) | 1.749 | 41.0% | 3.224 |
| trait (ours) | 1.628 | 45.5% | 2.990 |
| **HYB (rigidity-gated)** | **1.620** | **45.9%** | **2.973** |

Expected Search Cost improvement over the population prior (ESC = ERV + λ·k·(1−CP@k), λ = 0.5, k = 5; negative is better):

| Policy | Type A | Type C | Type B | All |
|---|---|---|---|---|
| trait | −4.1% | −5.5% | −11.6% | −7.3% |
| HYB | −3.7% | −6.4% | −12.0% | **−7.8%** |

These match the paper's ESC table cell-for-cell. The rigidity gate is defined in `search_eval.py`: thresholds τ_H = 4.3 / τ_L = 3.8 over the survey rigidity scores ρ(o), with per-type blend weights (population, trait) = A (0.7, 0.3), C (0.3, 0.7), B (0.1, 0.9). Reference outputs: `results/search_results.json`, `results/fig_search_combined.pdf`.

### Assets

`model.py`, `dataloader.py`, `vocab.json`, and `checkpoints/persim_trait_seed{42,123,456,789,1024}.pth` are the paper's trait-conditioned prior (a small trait-conditioned network, ~1.1 MB per seed, CPU-friendly), provided so the search results above are exactly reproducible. They are evaluation assets, not a training-framework release; the architecture and training protocol are described in the paper, and the training data can be rebuilt with [`../data_generation/`](../data_generation/).
