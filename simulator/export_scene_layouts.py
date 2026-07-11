import omnigibson as og
import json
import numpy as np
import os
import sys


def export_scene_layout(scene_model: str):
    print(f"\nProcessing scene: {scene_model}...")

    cfg = {
        "scene": {
            "type": "InteractiveTraversableScene",
            "scene_model": scene_model,
        },
        "objects": [],
        "task": {"type": "DummyTask"},
        "headless": True,
    }

    env = og.Environment(configs=cfg)

    try:
        env.reset()
        og.sim.step()

        ignore_categories = {"walls", "floors", "ceilings", "doors", "windows"}

        pos_info = {}
        room_summary = {}

        print(f"Extracting object information from {scene_model}...")
        for obj in env.scene.objects:
            if hasattr(obj, "category") and obj.category in ignore_categories:
                continue

            try:
                pos, ori = obj.get_position_orientation()
                aabb = np.array(obj.aabb)
                aabb_min = aabb[0]
                aabb_max = aabb[1]
                aabb_center = ((aabb_min + aabb_max) / 2).tolist()
                aabb_extent = (aabb_max - aabb_min).tolist()

                in_rooms = []
                if hasattr(obj, 'in_rooms') and obj.in_rooms:
                    in_rooms = list(obj.in_rooms)

                scale = None
                if hasattr(obj, "scale"):
                    scale = np.array(obj.scale).tolist()

                pos_info[obj.name] = {
                    "category": obj.category,
                    "type": "anchor",
                    "position": np.array(pos).tolist(),
                    "orientation": np.array(ori).tolist(),
                    "aabb_center": aabb_center,
                    "aabb_extent": aabb_extent,
                    "aabb_raw": aabb.tolist(),
                    "rooms": in_rooms,
                }
                if scale is not None:
                    pos_info[obj.name]["scale"] = scale

                for room in in_rooms:
                    if room not in room_summary:
                        room_summary[room] = []
                    room_summary[room].append(obj.name)

            except Exception as e:
                print(f"Could not process object '{obj.name}'. Reason: {e}")

        output_dir = os.path.join("output", "scene_info")
        os.makedirs(output_dir, exist_ok=True)

        pos_info_path = os.path.join(output_dir, f"{scene_model}_pos_info.json")
        with open(pos_info_path, "w") as f:
            json.dump(pos_info, f, indent=2)
        print(f"Saved: {pos_info_path} ({len(pos_info)} objects)")

        summary_path = os.path.join(output_dir, f"{scene_model}_summary.json")
        with open(summary_path, "w") as f:
            json.dump(room_summary, f, indent=2)
        print(f"Saved: {summary_path} ({len(room_summary)} rooms)")

        print(f"\nScene {scene_model} stats:")
        print(f"  Total objects: {len(pos_info)}")
        print(f"  Rooms: {list(room_summary.keys())}")
        for r, objs in room_summary.items():
            print(f"    {r}: {len(objs)} objects")

    finally:
        env.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: python export_scene_layouts.py <scene_model>")
        print("Example: python export_scene_layouts.py Rs_int")
        return

    scene_model = sys.argv[1]
    try:
        export_scene_layout(scene_model)
    except Exception as e:
        print(f"ERROR processing {scene_model}: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
