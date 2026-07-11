"""Export room-level scene information from OmniGibson scenes.

For each scene this writes:
  <scene>_pos_info.json   positions / orientations / AABBs / rooms of every
                          non-structural object (the anchor furniture)
  <scene>_summary.json    room -> [object names], the format consumed by the
                          PerSim data-generation pipeline

Usage:
    python export_scene_layouts.py                    # the 5 paper scenes
    python export_scene_layouts.py Rs_int Benevolence_1_int --output_dir my_scene_info
Works with any scene model registered in your OmniGibson dataset.
"""
import os
import json
import argparse
import traceback

import numpy as np
import omnigibson as og

PAPER_SCENES = ["Rs_int", "Ihlen_1_int", "Merom_1_int", "Wainscott_0_int", "house_single_floor"]

IGNORE_CATEGORIES = {"walls", "floors", "ceilings", "doors", "windows"}


def export_scene_layout(scene_model, output_dir):
    print(f"\nProcessing scene: {scene_model}...")
    cfg = {
        "scene": {"type": "InteractiveTraversableScene", "scene_model": scene_model},
        "objects": [],
        "task": {"type": "DummyTask"},
        "headless": True,
    }
    env = og.Environment(configs=cfg)
    try:
        env.reset()
        og.sim.step()

        pos_info, room_summary = {}, {}
        for obj in env.scene.objects:
            if getattr(obj, "category", None) in IGNORE_CATEGORIES:
                continue
            try:
                pos, ori = obj.get_position_orientation()
                aabb = np.array(obj.aabb)
                in_rooms = list(obj.in_rooms) if getattr(obj, "in_rooms", None) else []

                pos_info[obj.name] = {
                    "category": obj.category,
                    "type": "anchor",
                    "position": np.array(pos).tolist(),
                    "orientation": np.array(ori).tolist(),
                    "aabb_center": ((aabb[0] + aabb[1]) / 2).tolist(),
                    "aabb_extent": (aabb[1] - aabb[0]).tolist(),
                    "aabb_raw": aabb.tolist(),
                    "rooms": in_rooms,
                }
                if hasattr(obj, "scale"):
                    pos_info[obj.name]["scale"] = np.array(obj.scale).tolist()

                for room in in_rooms:
                    room_summary.setdefault(room, []).append(obj.name)
            except Exception as e:
                print(f"  Could not process object '{obj.name}': {e}")

        os.makedirs(output_dir, exist_ok=True)
        for suffix, data in (("pos_info", pos_info), ("summary", room_summary)):
            path = os.path.join(output_dir, f"{scene_model}_{suffix}.json")
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            print(f"  Saved: {path}")

        print(f"  {len(pos_info)} objects across {len(room_summary)} rooms: "
              f"{sorted(room_summary)}")
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description="Export OmniGibson scene layouts for PerSim")
    ap.add_argument("scenes", nargs="*", default=PAPER_SCENES,
                    help="Scene model names (default: the 5 paper scenes)")
    ap.add_argument("--output_dir", default="scene_info")
    args = ap.parse_args()

    for scene in args.scenes:
        try:
            export_scene_layout(scene, args.output_dir)
        except Exception as e:
            print(f"ERROR processing {scene}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
