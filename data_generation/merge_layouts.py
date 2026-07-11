import json
import os
import argparse
from config import PERSONAS, PERSONA_SHORT_ID, LAYOUTS, LAYOUT_SHORT_ID, OUTPUT_DIR, SCENE_DIR


def get_layout_dir(persona_id, layout_name, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    return os.path.join(base_dir, PERSONA_SHORT_ID[persona_id], "layouts", LAYOUT_SHORT_ID[layout_name])


def load_scene(layout_name):
    path = os.path.join(SCENE_DIR, f"{layout_name}_summary.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def merge_layout(persona_id, layout_name, base_dir=None):
    layout_dir = get_layout_dir(persona_id, layout_name, base_dir)
    movable_file = os.path.join(layout_dir, "movable_items.json")

    if not os.path.exists(movable_file):
        print(f"[SKIP] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: movable_items.json not found")
        return None

    scene = load_scene(layout_name)
    movable_data = json.load(open(movable_file, "r", encoding="utf-8"))
    movable = movable_data.get("room_movable_items", {})

    merged = {}
    for room, unmovable_objs in scene.items():
        merged[room] = {
            "unmovable_objects": list(unmovable_objs),
            "movable_objects": list(movable.get(room, [])),
        }
    for room in movable:
        if room not in merged:
            merged[room] = {
                "unmovable_objects": [],
                "movable_objects": list(movable[room]),
            }

    output_file = os.path.join(layout_dir, "household_layout.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    p_short = PERSONA_SHORT_ID[persona_id]
    l_short = LAYOUT_SHORT_ID[layout_name]
    total_movable = sum(len(v["movable_objects"]) for v in merged.values())
    total_unmovable = sum(len(v["unmovable_objects"]) for v in merged.values())
    print(f"[OK] {p_short}/{l_short} -> {output_file}  [{total_unmovable} anchors, {total_movable} movable]")
    return merged


def merge_all(base_dir=None):
    results = {}
    for persona_id in PERSONAS:
        for layout_name in LAYOUTS:
            key = f"{persona_id}_{layout_name}"
            try:
                results[key] = merge_layout(persona_id, layout_name, base_dir)
            except Exception as e:
                print(f"[FAIL] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: {e}")
                results[key] = None
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge scene anchors with generated movable items")
    parser.add_argument("--output", default=None)
    parser.add_argument("--persona", default=None)
    parser.add_argument("--layout", default=None)
    args = parser.parse_args()

    if args.persona and args.layout:
        merge_layout(args.persona, args.layout, args.output)
    elif args.persona:
        for lname in LAYOUTS:
            merge_layout(args.persona, lname, args.output)
    else:
        merge_all(args.output)
