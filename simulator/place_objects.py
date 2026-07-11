"""Load an OmniGibson scene and place movable objects on furniture.

Placements are read from a JSON list of [name, category, surface_name] entries
(surface names are anchor-object names from the scene — see the corresponding
<scene>_pos_info.json produced by export_scene_layouts.py). Objects are placed
with the OnTop object state, falling back to a position slightly above the
surface when sampling fails. The simulator then runs with the viewer open so
the arrangement can be inspected (Ctrl+C to exit).

Usage:
    python place_objects.py                                    # example arrangement
    python place_objects.py --scene Rs_int --placements my_placements.json
"""
import json
import argparse
from pathlib import Path

import torch as th
import omnigibson as og
from omnigibson.macros import gm

gm.USE_GPU_DYNAMICS = False
gm.ENABLE_FLATCACHE = True
gm.ENABLE_TRANSITION_RULES = False


def build_config(scene_model, placements):
    cfg = {
        "scene": {"type": "InteractiveTraversableScene", "scene_model": scene_model},
        "task": {"type": "DummyTask"},
        "objects": [],
    }
    for name, category, _surface in placements:
        cfg["objects"].append({
            "type": "DatasetObject",
            "name": name,
            "category": category,
            "position": [0, 0, 5.0],  # spawn high; placement happens after reset
            "orientation": [0, 0, 0, 1],
        })
    return cfg


def tidy_scene():
    """Hide ceilings and add a dome light for a clear top-down view."""
    from pxr import UsdGeom, UsdLux
    stage = og.lazy.omni.usd.get_context().get_stage()
    hidden = 0
    for prim in stage.Traverse():
        name = str(prim.GetPath()).split("/")[-1]
        if name.startswith("ceilings_") and prim.IsA(UsdGeom.Xform):
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden += 1
    dome_path = "/World/DomeLight"
    if not stage.GetPrimAtPath(dome_path).IsValid():
        dome = UsdLux.DomeLight(stage.DefinePrim(dome_path, "DomeLight"))
        dome.CreateIntensityAttr(1500.0)
        dome.CreateColorAttr((1.0, 1.0, 1.0))
    print(f"[tidy] hid {hidden} ceilings, dome light ready")


def place_objects(env, placements):
    from omnigibson.object_states import OnTop
    placed = 0
    for name, _category, surface_name in placements:
        obj = env.scene.object_registry("name", name)
        if obj is None:
            print(f"  [skip] {name}: not spawned")
            continue
        surface = env.scene.object_registry("name", surface_name) if surface_name else None
        if surface is None:
            print(f"  [skip] {name}: surface {surface_name!r} not found in scene")
            continue
        if OnTop in obj.states and obj.states[OnTop].set_value(surface, True):
            placed += 1
        else:
            # sampling failed — drop it just above the surface center
            spos = surface.get_position_orientation()[0]
            obj.set_position_orientation(position=spos + th.tensor([0, 0, 0.3]))
            placed += 1
            print(f"  [fallback] {name} -> above {surface_name}")
    print(f"[place] {placed}/{len(placements)} objects placed")


def main():
    ap = argparse.ArgumentParser(description="Place objects in an OmniGibson scene")
    ap.add_argument("--scene", default="Wainscott_0_int")
    ap.add_argument("--placements",
                    default=str(Path(__file__).parent / "placements_example.json"),
                    help="JSON list of [name, category, surface_name]")
    ap.add_argument("--no_tidy", action="store_true", help="Keep ceilings/lighting as-is")
    args = ap.parse_args()

    with open(args.placements) as f:
        placements = [tuple(p) for p in json.load(f)]

    env = og.Environment(configs=build_config(args.scene, placements))
    env.reset()
    if not args.no_tidy:
        tidy_scene()
    for _ in range(10):
        og.sim.step()
    place_objects(env, placements)

    print("Running. Ctrl+C to exit.")
    try:
        while True:
            og.sim.step()
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
