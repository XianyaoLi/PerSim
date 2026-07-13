# PerSim × OmniGibson (as-is)

Utilities for working with the [BEHAVIOR-1K OmniGibson](https://behavior.stanford.edu/getting_started/installation.html) simulator, provided **as-is** for provenance and reuse.

> **Version pin.** Developed and run against **OmniGibson 3.7.0-alpha** (BEHAVIOR-1K `main` @ `d9dd02fde`, August 2025) with **Isaac Sim 4.5.0** (the version pinned by that BEHAVIOR-1K checkout). OmniGibson evolves quickly — object/asset lists, scene contents, and APIs change between releases — so **these scripts are not guaranteed to run unmodified on newer versions**. They document exactly how the paper's scene data was produced and are a working starting point for adaptation.

## Contents

| Script | Purpose |
|---|---|
| `export_scene_layouts.py [scenes ...]` | Exports, for any scene model in your OmniGibson dataset, (i) `<scene>_pos_info.json` — positions/AABBs/rooms of all anchor objects, and (ii) `<scene>_summary.json` — the room-level summary consumed by [`../data_generation/`](../data_generation/). No arguments = the 5 paper scenes. |
| `place_objects.py --scene <model> --placements <json>` | Loads a scene and places movable objects on furniture via the `OnTop` state (stochastic pose sampling on the support surface, with a drop-above fallback), then runs the simulator viewer for inspection. This is the building block of the paper's per-day in-simulator instantiation; a CPU-only geometric fallback lives in [`../data_generation/generate_relations.py`](../data_generation/). |
| `placements_example.json` | Example placement spec for `Wainscott_0_int`: `[name, category, surface_name]` triples forming target + co-occurrence-cue clusters per room. Surface names come from the scene's `pos_info` export. |

## Using your own scenes

- **Any OmniGibson scenes**: pass its model name to `export_scene_layouts.py` — nothing is specific to the five paper scenes.
- **Scenes from other simulators or real homes**: skip OmniGibson entirely and write the two JSONs by hand — `<scene>_summary.json` is just `{room_name: [anchor_object_names]}` and `pos_info` is per-object `{category, position, aabb_center, aabb_extent, rooms}`. Match the shipped examples ([summaries](../data_generation/scenes/), [`scene_info/`](https://huggingface.co/datasets/xianyao/persim-synthetic-data) in the synthetic dataset) and the [`../data_generation/`](../data_generation/) pipeline and relation extraction will consume them unchanged.

Exported artifacts for the five paper scenes are already released, so this module is only needed to export **new** scenes or to inspect arrangements in-simulator.

## Setup

Install BEHAVIOR-1K / OmniGibson following the [official instructions](https://behavior.stanford.edu/getting_started/installation.html) (ideally the pinned version above), then run these scripts inside that environment.
