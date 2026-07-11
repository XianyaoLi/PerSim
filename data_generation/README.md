# PerSim Data-Generation Pipeline

Data-generation pipeline for [PerSim (arXiv:2607.00022)](https://arxiv.org/abs/2607.00022), accepted to IROS 2026.

Large-scale, personality-conditioned simulation of household object movements: given a Big-Five personality profile and an interactive home scene, an LLM simulates *where a person with that personality keeps and moves their belongings* over multiple days. The resulting data can be used to train and evaluate personalized object-search policies for household robots.

> **Scope.** This pipeline is provided exactly as used in the paper. The paper's human validation (dual-layer, N=200) applies to **one specific data batch** — the [released trajectory dataset](https://huggingface.co/datasets/xianyao/persim-trajectories), generated under the paper's exact configuration — not to the pipeline as such. Data you generate with other models, scenes, or item sets (including the open-weight generator below) inherits only the **automatic** checks (`check_*.py`: format, containment, vocabulary, consistency); behavioral plausibility is a property of a generator + configuration + batch, so claims about your data require your own human validation — the [`../evaluation/`](../evaluation/) module documents the paper's protocol as a template.
>
> Note also that **plausibility is not distributional fidelity**: the human anchors calibrate static placement preferences (rooms, co-occurring items, rigidity), while multi-day dynamics (movement frequency, timing, triggers) come from the generator and are only filtered by plausibility judgments and automatic checks. No claim is made that the synthetic data matches real-world household distributions (see the paper's Limitations). Collecting richer anchors — e.g. movement-frequency or routine surveys, additional resident dimensions beyond Big Five — and re-fine-tuning the generator is the intended way to tighten this gap. The pipeline is designed for exactly this loop: generate → validate → improve the generator → regenerate.

## Pipeline overview

```
scenes/*_summary.json          all_movable_items.json
        │                              │
        ▼                              ▼
1. generate_persona.py      16 Big-Five personas (L16 orthogonal design)
2. generate_layouts.py      personality-conditioned initial item placements
3. merge_layouts.py         merge placements into full scene layouts
4. check_layouts.py         ── automatic validation ──
5. generate_trajectories.py multi-day object-movement diaries (default 14 days)
6. update_layouts.py        apply daily movements → per-day scene states
7. check_trajectories.py    ── automatic validation ──
8. generate_relations.py    geometric spatial relations (on/in/beside/under/hanging_on)
9. check_relations.py       ── automatic validation ──
```

All LLM stages (1, 2, 5) go through a single OpenAI-compatible client (`api_client.py`); everything else is deterministic and runs offline.

## Installation

```bash
git clone https://github.com/XianyaoLi/PerSim.git
cd PerSim/data_generation
pip install -r requirements.txt
cp .env.example .env   # then edit .env
```

All commands below are run from `data_generation/`.

## Bring your own LLM

The pipeline talks to **any OpenAI-compatible endpoint**. Set three variables in `.env`:

| Variable | Meaning | Example |
|---|---|---|
| `LLM_BASE_URL` | OpenAI-compatible endpoint | `http://localhost:8000/v1` (vLLM) |
| `LLM_API_KEY` | API key (`EMPTY` for local servers) | `sk-or-...` |
| `LLM_MODEL` | Model name your endpoint understands | `your-org/your-model` |

For example, to serve a local model with [vLLM](https://github.com/vllm-project/vllm):

```bash
vllm serve <model-id>  # exposes http://localhost:8000/v1
```

In the paper, the generator was a supervised-fine-tuned Gemini 2.5 Flash (Vertex AI), which cannot be redistributed — Vertex AI does not allow exporting tuned weights; the tuned model exists only as a Google-hosted endpoint. We release [**persim-gemma-12b**](https://huggingface.co/xianyao/persim-gemma-12b) — Gemma 4 12B IT fine-tuned on the same SFT data — as an open-weight generator for the pipeline's **placement/layout stage**. Its model card recommends a per-stage split under open weights (fine-tune for `generate_layouts.py`, base `google/gemma-4-12B-it` for persona and trajectory generation, via each script's `--model` flag); see the card for validated scope and known gaps:

```bash
vllm serve xianyao/persim-gemma-12b   # exposes http://localhost:8000/v1
# .env: LLM_BASE_URL=http://localhost:8000/v1  LLM_API_KEY=EMPTY
python generate_layouts.py --model xianyao/persim-gemma-12b
```

Any sufficiently capable instruction-following model will also run the pipeline; output quality should be checked with the validation scripts below.

## Running the pipeline

```bash
# 1. Generate 16 persona profiles (L16(2^5) orthogonal Big-Five design, see config.py)
python generate_persona.py

# 2. Personality-conditioned initial placements for each persona × scene
python generate_layouts.py

# 3. Merge placements into full room-level layouts
python merge_layouts.py

# 4. Validate layouts (containment, room membership, duplicates, ...)
python check_layouts.py

# 5. Simulate day-by-day object movements (default: 14 days per persona × scene)
python generate_trajectories.py

# 6. Roll trajectories forward into per-day scene states
python update_layouts.py

# 7. Validate trajectories
python check_trajectories.py

# 8. Compute geometric spatial relations for every day state
python generate_relations.py

# 9. Validate relations
python check_relations.py
```

Most scripts accept `--persona`, `--layout`/`--output`, and (for LLM stages) `--model` to override the defaults; run with `-h` for details. Generation is resumable — already-generated files are skipped or can be resumed with `--resume-from`.

### Output structure

```
output/
└── p1/ ... p16/                  # one folder per persona
    ├── persona.json              # generated persona profile + Big-Five vector
    └── layouts/
        └── l1/ ... l5/           # one folder per scene
            ├── movable_items.json        # personality-conditioned placements
            ├── initial_positions.json    # merged full layout (day 0)
            ├── trajectory/
            │   ├── day_1.json ... day_14.json      # movement diaries
            │   ├── positions_day_*.json            # per-day positions
            │   └── meta.json
            └── daily_states/              # per-day scene states + relations
```

### How positions and co-occurrence are computed

In the paper, validated layouts were instantiated in OmniGibson and per-day object centroids were extracted from simulator state; the in-simulator placement itself samples a random pose on the anchor surface (OmniGibson's `OnTop` kinematics sampling — the mechanism behind [`../simulator/place_objects.py`](../simulator/)). Anchor-furniture geometry (positions, bounding boxes, room membership) is exported from the same scene state and shipped as `scene_info/` in the [trajectory dataset](https://huggingface.co/datasets/xianyao/persim-trajectories).

For users who cannot run per-day simulator snapshots (OmniGibson rendering is GPU-heavy), `generate_relations.py` includes a **CPU-only fallback** that approximates this process: each movable object's daily position is resolved relative to its anchor's bounding box (objects sharing an anchor spread in a ring, with small jitter) — random placement on the anchor, just without the physics. Neighbors are then collected within `--max_radius` (default 4.0 m, distance-binned at 0.5 m).

Downstream, co-occurrence labels count same-room neighbors within δ = 2.5 m (`COOC_RADIUS` in the evaluation module's `dataloader.py`). Both radii are parameters you can change for your own scenes or label definitions.

## Scenes and items

- `scenes/` ships room-level summaries of the five interactive scenes used in the paper (`Rs_int`, `Ihlen_1_int`, `Merom_1_int`, `Wainscott_0_int`, `house_single_floor`), exported from the [BEHAVIOR-1K OmniGibson](https://behavior.stanford.edu/getting_started/installation.html) simulator with [`../simulator/export_scene_layouts.py`](../simulator/) (pinned to OmniGibson 3.7.0-alpha). The movable-item vocabulary is likewise grounded in BEHAVIOR-1K object categories. OmniGibson itself is **not** required to run the pipeline; anchor-object positions for these scenes are included in the [trajectory dataset](https://huggingface.co/datasets/xianyao/persim-trajectories) (`scene_info/`).
- To add a new scene (from any simulator, or a real home), provide a `<scene>_summary.json` following the format of the shipped files — rooms with their fixed furniture and positions — and list the scene in `LAYOUTS` in `config.py`.
- `all_movable_items.json` defines the movable-item vocabulary. Edit it to extend the item set — the prompts and validators pick it up automatically.

## Customization

| What | Where |
|---|---|
| Personas / trait levels | `PERSONAS`, `TRAIT_LEVELS` in `config.py` |
| Scenes | `LAYOUTS` in `config.py` + a `<scene>_summary.json` in `scenes/` |
| Item vocabulary | `all_movable_items.json` |
| Days per trajectory | `DAYS_PER_TRAJECTORY` in `config.py` |
| Prompts | `prompt_templates.py` |
| LLM endpoint | `.env` (see `.env.example`) |

## Citation

If you use this pipeline or the generated data, please cite:

```bibtex
@article{li2026personalize,
  title   = {When to Personalize Household Object Search: A Rigidity-Gated Hybrid Policy},
  author  = {Li, Xianyao and Wang, Yuhai and Xiao, Hu and Smith, Kaleb and Ye, Gilbert Yang and Du, Eric Jing},
  journal = {arXiv preprint arXiv:2607.00022},
  year    = {2026}
}
```

## License

Code is released under the [MIT License](LICENSE). BEHAVIOR-1K / OmniGibson scenes are subject to their own [license](https://behavior.stanford.edu/).
