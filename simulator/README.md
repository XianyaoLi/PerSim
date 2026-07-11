# PerSim × OmniGibson (as-is)

Utilities for working with the [BEHAVIOR-1K OmniGibson](https://behavior.stanford.edu/getting_started/installation.html) simulator, provided **as-is** for provenance and reuse.

> **Version pin.** These scripts were developed and run against **OmniGibson 3.7.0-alpha** (BEHAVIOR-1K `main`, August 2025 checkout) and the Isaac Sim release bundled with it. OmniGibson evolves quickly — scene/object asset lists, scene info schemas, and APIs change between releases — so **we do not guarantee these scripts run unmodified on newer versions**. They document exactly how the paper's scene data was produced and are a working starting point for adaptation.

## Contents

| Script | Purpose |
|---|---|
| `export_scene_layouts.py <scene_model>` | Loads an interactive scene and exports (i) `<scene>_pos_info.json` — positions/AABBs of all anchor and movable objects, and (ii) `<scene>_summary.json` — the room-level summary consumed by [`../data_generation/`](../data_generation/). Writes to `output/scene_info/`. |
| `run_all_exports.sh` | Exports all five paper scenes (`Rs_int`, `Ihlen_1_int`, `Merom_1_int`, `Wainscott_0_int`, `house_single_floor`). |
| `persim_og_demo.py --query <object>` | In-simulator demo: loads `Wainscott_0_int`, spawns a PerSim-style object arrangement (target + co-occurrence cues + fillers per room), and provides keyboard robot control for interactive search. |

The exported artifacts for the five paper scenes are already released — summaries in [`../data_generation/scenes/`](../data_generation/scenes/) and `scene_info/` in the [trajectory dataset](https://huggingface.co/datasets/xianyao/persim-trajectories) — so none of this is required to run the pipeline or evaluation; it is only needed to export **new** scenes or to run the in-simulator demo.

## Setup

Install BEHAVIOR-1K / OmniGibson following the [official instructions](https://behavior.stanford.edu/getting_started/installation.html) (ideally the pinned version above), then run the scripts from this directory inside that environment.
