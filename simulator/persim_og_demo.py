#!/usr/bin/env python3
"""
PerSim OmniGibson Scene Setup + Manual Control
Usage:
    python persim_og_demo.py --query cell_phone
    python persim_og_demo.py --query bottle_of_dish_soap
    python persim_og_demo.py --query mug
Controls: j/l forward/back, i/k turn, arrows arm IK, R reset, M sensors, ESC quit
"""
import argparse
import torch as th
import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.macros import gm
from omnigibson.utils.ui_utils import KeyboardRobotController

gm.USE_GPU_DYNAMICS = False
gm.ENABLE_FLATCACHE = True
gm.ENABLE_TRANSITION_RULES = False
gm.RENDER_WIDTH = 1920
gm.RENDER_HEIGHT = 1080
# ============================================================
# ~30 objects: 3 target clusters + a few fillers per room
# Each entry: name, category, target_surface (for OnTop placement)
# ============================================================
SPAWN_OBJECTS = [
    # ═══ BEDROOM: cell_phone cluster on breakfast_table_skczfi_0 ═══
    ("cell_phone_0",  "cell_phone",          "breakfast_table_skczfi_0"),  # TARGET
    ("charger_0",     "charger",             "breakfast_table_skczfi_0"),  # cue ✓
    ("laptop_0",      "laptop",              "breakfast_table_skczfi_0"),  # cue ✓
    ("pen_0",         "pen",                 "breakfast_table_skczfi_0"),  # cue ✓
    ("mug_bedroom",   "mug",                 "breakfast_table_skczfi_0"),  # cue ✓
    ("alarm_clock_0", "alarm_clock",         "breakfast_table_skczfi_0"),
    # notebook on DIFFERENT table (cue ✗ for cell_phone, >2.5m away)
    ("notebook_0",    "notebook",            "console_table_emeeke_0"),
    ("pencil_0",      "pencil",              "console_table_emeeke_0"),

    # ═══ KITCHEN: dish_soap cluster — spread across adjacent countertops ═══
    ("dish_soap_0",   "bottle_of_dish_soap", "countertop_tpuwys_0"),  # TARGET (4.42, 12.46)
    ("sponge_0",      "sponge",              "countertop_tpuwys_0"),  # cue ✓
    ("rag_0",         "rag",                 "countertop_tpuwys_0"),  # cue ✓
    ("plate_k0",      "plate",               "countertop_tpuwys_5"),  # cue ✓ (5.35,10.60 — ~2.1m away)
    ("colander_0",    "colander",            "countertop_tpuwys_6"),  # cue ✓ (4.19,10.60 — ~1.9m away)
    # Kitchen filler on other countertop
    ("plate_0",       "plate",               "countertop_tpuwys_1"),
    ("bowl_0",        "bowl",                "countertop_tpuwys_1"),
    ("mug_kitchen",   "mug",                 "countertop_tpuwys_1"),

    # ═══ DINING: mug cluster on breakfast_table_zypvuv_0 ═══
    ("mug_dining",    "mug",                 "breakfast_table_zypvuv_0"),  # TARGET
    ("coaster_0",     "coaster",             "breakfast_table_zypvuv_0"),  # cue ✓
    ("gaming_ctrl_0", "gaming_controller",   "breakfast_table_zypvuv_0"),  # cue ✓
    ("magazine_0",    "magazine",            "breakfast_table_zypvuv_0"),  # cue ✗
    ("teacup_0",      "teacup",              "breakfast_table_zypvuv_0"),  # cue ✓
    ("newspaper_0",   "newspaper",           "breakfast_table_zypvuv_0"),  # cue ✗
    ("water_glass_0", "water_glass",         "breakfast_table_zypvuv_0"),

    # ═══ LIVING ROOMS: a few fillers ═══
    ("water_bottle_0","bottle_of_water",     "coffee_table_gpkbiw_0"),
    ("wallet_0",      "wallet",              "console_table_emeeke_2"),
    ("key_0",         "key",                 "console_table_emeeke_2"),
    ("key_1",         "key",                 "coffee_table_gpkbiw_1"),

    # ═══ BATHROOM ═══
    ("toothbrush_0",  "toothbrush",          "furniture_sink_zexzrc_0"),

    # ═══ CORRIDOR ═══
    # (no objects — backpack crashes physics tensor view)
]


def build_config():
    cfg = {
        "scene": {
            "type": "InteractiveTraversableScene",
            "scene_model": "Wainscott_0_int",
        },
        "robots": [{
            "type": "Fetch",
            "name": "fetch",
            "obs_modalities": ["rgb"],
            "sensor_config": {
                "VisionSensor": {
                    "sensor_kwargs": {
                        "image_height": 720,
                        "image_width": 1280,
                    }
                }
            },
            "action_type": "continuous",
            "action_normalize": True,
            "position": [0.0, 1.0, 0.0],
            "orientation": [0, 0, 0, 1],
        }],
        "task": {"type": "DummyTask"},
        "objects": [],
    }
    for name, cat, surface in SPAWN_OBJECTS:
        # Initial pos doesn't matter much — OnTop will reposition
        cfg["objects"].append({
            "type": "DatasetObject",
            "name": name,
            "category": cat,
            "position": [0, 0, 5.0],  # high up, will be repositioned
            "orientation": [0, 0, 0, 1],
        })
    return cfg


def setup_scene():
    from pxr import UsdGeom, UsdPhysics, UsdLux
    stage = lazy.omni.usd.get_context().get_stage()

    print("[setup] Disabling doors...")
    door_paths = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        name = path.split("/")[-1]
        if name.startswith("door_") and prim.IsA(UsdGeom.Xform) and path.count("/") <= 3:
            UsdGeom.Imageable(prim).MakeInvisible()
            door_paths.append(path)
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if any(path.startswith(dp) for dp in door_paths) and "collision" in path.lower():
            try:
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
            except:
                pass
    print(f"[setup] Disabled {len(door_paths)} doors")

    print("[setup] Hiding ceilings...")
    cc = 0
    for prim in stage.Traverse():
        name = str(prim.GetPath()).split("/")[-1]
        if name.startswith("ceilings_") and prim.IsA(UsdGeom.Xform):
            UsdGeom.Imageable(prim).MakeInvisible()
            cc += 1
    print(f"[setup] Hidden {cc} ceilings")

    dome_path = "/World/DomeLight"
    if not stage.GetPrimAtPath(dome_path).IsValid():
        dome = UsdLux.DomeLight(stage.DefinePrim(dome_path, "DomeLight"))
        dome.CreateIntensityAttr(1500.0)
        dome.CreateColorAttr((1.0, 1.0, 1.0))
    print("[setup] Dome light added")

    print("[setup] Setting viewport resolutions...")
    try:
        from omni.kit.viewport.utility import get_viewport_from_window_name
        for vp_name in ["Viewport", "Viewport 2"]:
            vp = get_viewport_from_window_name(vp_name)
            if vp:
                vp.resolution = (1920, 1080)
                print(f"  {vp_name} -> 1920x1080")
    except Exception:
        try:
            viewport_api = lazy.omni.kit.viewport.utility.get_active_viewport()
            if viewport_api:
                viewport_api.resolution = (1920, 1080)
                print("  Active viewport -> 1920x1080")
        except Exception:
            pass


def place_objects(env):
    """Use OnTop state to place objects on furniture."""
    from omnigibson.object_states import OnTop

    print("[place] Placing objects on furniture...")
    placed = 0
    for name, cat, surface_name in SPAWN_OBJECTS:
        if surface_name is None:
            # Floor object — just set low position
            obj = env.scene.object_registry("name", name)
            if obj:
                obj.set_position_orientation(position=th.tensor([-0.5, 1.2, 0.1]))
                placed += 1
            continue

        obj = env.scene.object_registry("name", name)
        surface = env.scene.object_registry("name", surface_name)
        if obj is None or surface is None:
            print(f"  [skip] {name} or {surface_name} not found")
            continue

        if OnTop in obj.states:
            success = obj.states[OnTop].set_value(surface, True)
            if success:
                placed += 1
            else:
                print(f"  [warn] {name} -> {surface_name} failed, using fallback pos")
                # Fallback: place slightly above surface center
                spos = surface.get_position_orientation()[0]
                obj.set_position_orientation(position=spos + th.tensor([0, 0, 0.3]))
                placed += 1
        else:
            # No OnTop state, use fallback
            spos = surface.get_position_orientation()[0]
            obj.set_position_orientation(position=spos + th.tensor([0, 0, 0.3]))
            placed += 1

    print(f"[place] {placed}/{len(SPAWN_OBJECTS)} objects placed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="cell_phone",
                        choices=["cell_phone", "bottle_of_dish_soap", "mug"])
    args = parser.parse_args()

    print("=" * 60)
    print("PerSim Object Search — OmniGibson Demo")
    print("Query:", args.query)
    print("=" * 60)

    cfg = build_config()
    env = og.Environment(configs=cfg)
    robot = env.robots[0]
    print(f"[OmniGibson] Loaded. {len(SPAWN_OBJECTS)} objects.")

    setup_scene()

    controller_config = {
        "base": {"name": "DifferentialDriveController"},
        "arm_0": {"name": "InverseKinematicsController"},
        "gripper_0": {"name": "MultiFingerGripperController"},
        "camera": {"name": "JointController"},
    }
    robot.reload_controllers(controller_config=controller_config)
    env.scene.update_initial_file()

    env.reset()
    robot.reset()

    # Tuck arm so it doesn't block camera
    print("[setup] Tucking arm...")
    robot.tuck()

    # Set Viewport 1 (main) to third-person overhead-forward view of robot
    # This creates a camera that looks from above+behind the robot, angled down
    print("[setup] Setting Viewport 1 to robot overhead view...")
    from pxr import UsdGeom, Gf
    stage = lazy.omni.usd.get_context().get_stage()

    # Create a dedicated camera for the overhead view
    cam_path = "/World/OverheadCam"
    if not stage.GetPrimAtPath(cam_path).IsValid():
        cam_prim = UsdGeom.Camera.Define(stage, cam_path)
        cam_prim.GetFocalLengthAttr().Set(18.0)  # wide angle

    # Position camera above and slightly behind robot, looking forward-down
    rpos = robot.get_position_orientation()[0]
    rquat = robot.get_position_orientation()[1]
    # Camera: 2m above, 1m behind robot, tilted ~45 deg down
    cam_pos = th.tensor([float(rpos[0]) - 0.8, float(rpos[1]), float(rpos[2]) + 2.5])

    cam_xform = UsdGeom.Xformable(stage.GetPrimAtPath(cam_path))
    cam_xform.ClearXformOpOrder()
    translate_op = cam_xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])))
    # Rotate to look forward and down (~50 deg pitch)
    rotate_op = cam_xform.AddRotateXYZOp()
    rotate_op.Set(Gf.Vec3f(40.0, 0.0, -90.0))

    # Set Viewport 1 to use this camera
    try:
        viewport1 = lazy.omni.kit.viewport.utility.get_active_viewport()
        if viewport1:
            viewport1.camera_path = cam_path
            print(f"[setup] Viewport 1 set to overhead cam")
    except Exception as e:
        print(f"[setup] Viewport 1 camera set skipped: {e}")

    # Tilt robot head slightly down
    for jname in robot.joints:
        if "head_tilt" in jname:
            robot.joints[jname].set_pos(th.tensor(-0.3))

    # Initial settle
    zero = th.zeros(robot.action_dim)
    for _ in range(100):
        env.step(action=zero)

    # Place objects using OnTop
    place_objects(env)

    # Post-placement settle
    print("[sim] Settling...")
    for _ in range(200):
        env.step(action=zero)
    print("[sim] Ready!")

    # Verify target + cue distances
    scenarios = {
        "cell_phone": ("cell_phone_0", ["charger_0","laptop_0","notebook_0","pen_0","mug_bedroom"]),
        "bottle_of_dish_soap": ("dish_soap_0", ["sponge_0","plate_k0","rag_0","colander_0"]),
        "mug": ("mug_dining", ["coaster_0","gaming_ctrl_0","magazine_0","teacup_0","newspaper_0"]),
    }
    tgt_name, cue_names = scenarios[args.query]
    tgt = env.scene.object_registry("name", tgt_name)
    if tgt:
        tp = tgt.get_position_orientation()[0]
        print(f"\n[verify] {tgt_name}: ({float(tp[0]):.2f}, {float(tp[1]):.2f}, {float(tp[2]):.2f})")
        for cn in cue_names:
            co = env.scene.object_registry("name", cn)
            if co:
                cp = co.get_position_orientation()[0]
                d = float(th.norm(tp[:2] - cp[:2]))
                print(f"  {cn}: d={d:.2f}m {'OK' if d < 2.5 else 'FAR'}")

    # Keyboard control
    action_gen = KeyboardRobotController(robot=robot)
    action_gen.register_custom_keymapping(
        key=lazy.carb.input.KeyboardInput.R,
        description="Reset robot",
        callback_fn=lambda: env.reset(),
    )
    action_gen.print_keyboard_teleop_info()
    print(f"\n  Navigate to find: {args.query}")
    print("  j/l=fwd/back  i/k=turn  R=reset  ESC=quit\n")

    # Helper to update overhead cam position following robot
    from pxr import UsdGeom, Gf
    stage = lazy.omni.usd.get_context().get_stage()
    cam_prim = stage.GetPrimAtPath("/World/OverheadCam")

    def update_overhead_cam():
        """Move overhead cam to follow robot each frame."""
        if cam_prim and cam_prim.IsValid():
            rp = robot.get_position_orientation()[0]
            rq = robot.get_position_orientation()[1]
            # Compute robot forward direction from quaternion
            # Forward = rotate [1,0,0] by quaternion
            qw, qx, qy, qz = float(rq[3]), float(rq[0]), float(rq[1]), float(rq[2])
            fwd_x = 1 - 2*(qy*qy + qz*qz)
            fwd_y = 2*(qx*qy + qw*qz)
            # Camera: above robot, offset backward along robot's forward
            cx = float(rp[0]) - fwd_x * 0.8
            cy = float(rp[1]) - fwd_y * 0.8
            cz = float(rp[2]) + 2.5
            # Yaw from forward direction
            import math
            yaw = math.degrees(math.atan2(fwd_y, fwd_x))

            xform = UsdGeom.Xformable(cam_prim)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
            xform.AddRotateXYZOp().Set(Gf.Vec3f(40.0, 0.0, yaw - 90.0))

    while True:
        try:
            action = action_gen.get_teleop_action()
            env.step(action=action)
            update_overhead_cam()
        except KeyboardInterrupt:
            break

    og.shutdown()


if __name__ == "__main__":
    main()
