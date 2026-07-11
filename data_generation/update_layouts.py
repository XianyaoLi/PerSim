import json
import os
import glob
import argparse
from config import (PERSONAS, PERSONA_SHORT_ID, LAYOUTS, LAYOUT_SHORT_ID,
                    OUTPUT_DIR, SCENE_DIR, DAYS_PER_TRAJECTORY)


VALID_RELATIONS = {"on", "in", "beside", "under", "hanging_on"}


def get_layout_dir(persona_id, layout_name, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    return os.path.join(base_dir, PERSONA_SHORT_ID[persona_id], "layouts", LAYOUT_SHORT_ID[layout_name])


def get_trajectory_dir(persona_id, layout_name, base_dir=None):
    return os.path.join(get_layout_dir(persona_id, layout_name, base_dir), "trajectory")


def get_states_dir(persona_id, layout_name, base_dir=None):
    return os.path.join(get_layout_dir(persona_id, layout_name, base_dir), "daily_states")


def load_scene_anchor_map(layout_name):
    path = os.path.join(SCENE_DIR, f"{layout_name}_summary.json")
    scene = json.load(open(path, "r", encoding="utf-8"))
    anchor_to_room = {}
    for room, objs in scene.items():
        for obj in objs:
            anchor_to_room[obj] = room
    return anchor_to_room


def update_positions_from_trajectory(positions, trajectory, anchor_set):
    updated = dict(positions)
    for event in trajectory:
        for action in event.get("actions", []):
            obj = action.get("object")
            relation = action.get("relation")
            target = action.get("target_location")
            current = action.get("current_location")
            if obj and relation and target and obj in updated and target in anchor_set:
                if current == target:
                    continue
                if relation not in VALID_RELATIONS:
                    relation = "on"
                updated[obj] = {"relation": relation, "anchor_object": target}
    return updated


def rebuild_layout_from_positions(positions, anchor_to_room, scene):
    layout = {}
    for room, objs in scene.items():
        layout[room] = {
            "unmovable_objects": list(objs),
            "movable_objects": [],
        }
    for obj, pos in positions.items():
        anchor = pos.get("anchor_object", "")
        room = anchor_to_room.get(anchor)
        if room and room in layout:
            layout[room]["movable_objects"].append(obj)
    return layout


def cleanup_trajectory_positions(trajectory_dir):
    pattern = os.path.join(trajectory_dir, "positions_day_*.json")
    removed = 0
    for f in glob.glob(pattern):
        os.remove(f)
        removed += 1
    if removed > 0:
        print(f"  [CLEAN] Removed {removed} intermediate position files from trajectory/")


def regenerate_all_states(persona_id, layout_name, base_dir=None, total_days=None):
    if total_days is None:
        total_days = DAYS_PER_TRAJECTORY

    layout_dir = get_layout_dir(persona_id, layout_name, base_dir)
    traj_dir = get_trajectory_dir(persona_id, layout_name, base_dir)
    states_dir = get_states_dir(persona_id, layout_name, base_dir)
    os.makedirs(states_dir, exist_ok=True)

    scene_path = os.path.join(SCENE_DIR, f"{layout_name}_summary.json")
    scene = json.load(open(scene_path, "r", encoding="utf-8"))
    anchor_to_room = {}
    anchor_set = set()
    for room, objs in scene.items():
        for obj in objs:
            anchor_to_room[obj] = room
            anchor_set.add(obj)

    positions_path = os.path.join(layout_dir, "initial_positions.json")
    positions = json.load(open(positions_path, "r", encoding="utf-8"))["initial_object_positions"]

    p_short = PERSONA_SHORT_ID[persona_id]
    l_short = LAYOUT_SHORT_ID[layout_name]

    day = 0
    for day in range(1, total_days + 1):
        traj_path = os.path.join(traj_dir, f"day_{day}.json")
        if not os.path.exists(traj_path):
            print(f"  [STOP] {p_short}/{l_short}: day_{day}.json not found, stopping at day {day-1}")
            break

        trajectory = json.load(open(traj_path, "r", encoding="utf-8"))
        positions = update_positions_from_trajectory(positions, trajectory, anchor_set)

        next_pos_path = os.path.join(states_dir, f"positions_day_{day + 1}.json")
        with open(next_pos_path, "w", encoding="utf-8") as f:
            json.dump({"initial_object_positions": positions}, f, ensure_ascii=False, indent=2)

        layout = rebuild_layout_from_positions(positions, anchor_to_room, scene)
        next_layout_path = os.path.join(states_dir, f"household_layout_day_{day + 1}.json")
        with open(next_layout_path, "w", encoding="utf-8") as f:
            json.dump(layout, f, ensure_ascii=False, indent=2)

    cleanup_trajectory_positions(traj_dir)

    print(f"[OK] {p_short}/{l_short}: regenerated states for {day} days -> daily_states/")


def regenerate_all(base_dir=None, total_days=None):
    for persona_id in PERSONAS:
        for layout_name in LAYOUTS:
            traj_dir = get_trajectory_dir(persona_id, layout_name, base_dir)
            if not os.path.exists(traj_dir):
                continue
            try:
                regenerate_all_states(persona_id, layout_name, base_dir, total_days)
            except Exception as e:
                p_short = PERSONA_SHORT_ID[persona_id]
                l_short = LAYOUT_SHORT_ID[layout_name]
                print(f"[FAIL] {p_short}/{l_short}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    parser.add_argument("--persona", default=None)
    parser.add_argument("--layout", default=None)
    parser.add_argument("--days", type=int, default=None)
    args = parser.parse_args()

    if args.persona and args.layout:
        regenerate_all_states(args.persona, args.layout, args.output, args.days)
    elif args.persona:
        for lname in LAYOUTS:
            traj_dir = get_trajectory_dir(args.persona, lname, args.output)
            if os.path.exists(traj_dir):
                regenerate_all_states(args.persona, lname, args.output, args.days)
    else:
        regenerate_all(args.output, args.days)
