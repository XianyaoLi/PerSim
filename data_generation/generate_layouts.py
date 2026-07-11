import json
import os
import argparse
from config import (PERSONAS, PERSONA_SHORT_ID, LAYOUTS, LAYOUT_SHORT_ID,
                    DEFAULT_MODEL, OUTPUT_DIR, SCENE_DIR, MOVABLE_ITEMS_PATH)
from api_client import call_llm_json, resolve_model
from prompt_templates import get_movable_items_prompt

MANDATORY_ITEMS = [
    "cell_phone", "mug", "plate", "key", "backpack",
    "charger", "laptop", "rag", "wallet", "blanket",
    "pillow", "toothbrush", "bottle_of_water", "notebook", "bottle_of_dish_soap",
]

MAX_RETRY_MANDATORY = 2


def get_layout_dir(persona_id, layout_name, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    return os.path.join(base_dir, PERSONA_SHORT_ID[persona_id], "layouts", LAYOUT_SHORT_ID[layout_name])


def is_layout_done(persona_id, layout_name, base_dir=None):
    layout_dir = get_layout_dir(persona_id, layout_name, base_dir)
    return (os.path.exists(os.path.join(layout_dir, "movable_items.json")) and
            os.path.exists(os.path.join(layout_dir, "initial_positions.json")))


def load_persona(persona_id, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    path = os.path.join(base_dir, PERSONA_SHORT_ID[persona_id], "persona.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_scene(layout_name):
    path = os.path.join(SCENE_DIR, f"{layout_name}_summary.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_movable_items():
    with open(MOVABLE_ITEMS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["movable_items"]


def compute_scene_stats(scene):
    num_rooms = len(scene)
    num_anchors = sum(len(anchors) for anchors in scene.values())
    return num_rooms, num_anchors


def compute_target_items(num_rooms):
    low = max(30, num_rooms * 6)
    high = num_rooms * 12
    return low, high


def format_movable_items_list(items):
    lines = []
    for item in items:
        lines.append(f"  {item}")
    return "\n".join(lines)


def check_mandatory(result):
    all_items = []
    for items in result.get("room_movable_items", {}).values():
        all_items.extend(items)
    bases = set()
    for item in all_items:
        parts = item.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            bases.add(parts[0])
        else:
            bases.add(item)
    return [m for m in MANDATORY_ITEMS if m not in bases]


def generate_layout(persona_id, layout_name, model_key=DEFAULT_MODEL, base_dir=None):
    persona = load_persona(persona_id, base_dir)
    scene = load_scene(layout_name)
    movable_items = load_movable_items()

    num_rooms, num_anchors = compute_scene_stats(scene)
    target_low, target_high = compute_target_items(num_rooms)

    prompt = get_movable_items_prompt().format(
        scene_layout=json.dumps(scene, indent=2),
        persona=json.dumps({
            "persona": persona["persona"],
            "behavioral_rules": persona["behavioral_rules"],
            "big_five": persona["big_five"],
        }, indent=2),
        movable_items_formatted=format_movable_items_list(movable_items),
        num_rooms=num_rooms,
        num_anchors=num_anchors,
        target_items_low=target_low,
        target_items_high=target_high,
    )

    result = None
    missing = MANDATORY_ITEMS[:]
    attempt = 0

    while attempt <= MAX_RETRY_MANDATORY and missing:
        if attempt > 0:
            print(f"  [RETRY {attempt}] Missing mandatory: {missing}")
        result = call_llm_json(prompt, model_key=model_key, temperature=0.7, max_tokens=16384)
        missing = check_mandatory(result)
        attempt += 1

    if missing:
        print(f"  [WARN] Still missing after {MAX_RETRY_MANDATORY} retries: {missing}")

    out_dir = get_layout_dir(persona_id, layout_name, base_dir)
    os.makedirs(out_dir, exist_ok=True)

    movable_path = os.path.join(out_dir, "movable_items.json")
    with open(movable_path, "w", encoding="utf-8") as f:
        json.dump({"room_movable_items": result["room_movable_items"]}, f, ensure_ascii=False, indent=2)

    positions_path = os.path.join(out_dir, "initial_positions.json")
    with open(positions_path, "w", encoding="utf-8") as f:
        json.dump({"initial_object_positions": result["initial_object_positions"]}, f, ensure_ascii=False, indent=2)

    total_items = sum(len(v) for v in result["room_movable_items"].values())
    meta = {
        "persona_id": persona_id,
        "persona_short": PERSONA_SHORT_ID[persona_id],
        "layout_name": layout_name,
        "layout_short": LAYOUT_SHORT_ID[layout_name],
        "model": resolve_model(model_key),
        "total_items": total_items,
        "rooms": list(result["room_movable_items"].keys()),
        "rooms_in_scene": num_rooms,
        "anchors_in_scene": num_anchors,
        "target_range": [target_low, target_high],
        "missing_mandatory": missing,
        "retries": attempt - 1,
    }
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    p_short = PERSONA_SHORT_ID[persona_id]
    l_short = LAYOUT_SHORT_ID[layout_name]
    in_range = "OK" if target_low <= total_items <= target_high else "OUT"
    retry_tag = f" retry={attempt-1}" if attempt > 1 else ""
    print(f"[{in_range}] {p_short}/{l_short} -> {total_items} items (target {target_low}-{target_high}){retry_tag}")
    return result


def generate_all_for_persona(persona_id, model_key=DEFAULT_MODEL, base_dir=None, skip_existing=False):
    results = {}
    for layout_name in LAYOUTS:
        if skip_existing and is_layout_done(persona_id, layout_name, base_dir):
            print(f"[SKIP] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: already exists")
            continue
        try:
            results[layout_name] = generate_layout(persona_id, layout_name, model_key, base_dir)
        except Exception as e:
            print(f"[FAIL] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: {e}")
            results[layout_name] = None
    return results


def generate_all(model_key=DEFAULT_MODEL, base_dir=None, skip_existing=False, resume_from=None):
    results = {}
    persona_list = list(PERSONAS.keys())
    layout_list = list(LAYOUTS)

    start_p_idx = 0
    start_l_idx = 0
    if resume_from:
        parts = resume_from.split("/")
        if len(parts) == 2:
            p_short, l_short = parts
            short_to_pid = {v: k for k, v in PERSONA_SHORT_ID.items()}
            short_to_lname = {v: k for k, v in LAYOUT_SHORT_ID.items()}
            if p_short in short_to_pid and l_short in short_to_lname:
                start_p_idx = persona_list.index(short_to_pid[p_short])
                start_l_idx = layout_list.index(short_to_lname[l_short])
                print(f"[RESUME] Starting from {p_short}/{l_short}")
            else:
                print(f"[ERROR] Invalid resume point: {resume_from}")
                print(f"  Format: p3/l4  (persona_short/layout_short)")
                exit(1)

    for p_idx, persona_id in enumerate(persona_list):
        for l_idx, layout_name in enumerate(layout_list):
            if p_idx < start_p_idx:
                continue
            if p_idx == start_p_idx and l_idx < start_l_idx:
                continue

            if skip_existing and is_layout_done(persona_id, layout_name, base_dir):
                print(f"[SKIP] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: already exists")
                continue

            try:
                key = f"{persona_id}_{layout_name}"
                results[key] = generate_layout(persona_id, layout_name, model_key, base_dir)
            except Exception as e:
                p_short = PERSONA_SHORT_ID[persona_id]
                l_short = LAYOUT_SHORT_ID[layout_name]
                print(f"[FAIL] {p_short}/{l_short}: {e}")
                print(f"  To resume: python generate_layouts.py --resume {p_short}/{l_short}")
                results[f"{persona_id}_{layout_name}"] = None

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PerSim layout instantiations")
    parser.add_argument("--model", default=None, help="Model name for your LLM endpoint (default: LLM_MODEL from .env)")
    parser.add_argument("--output", default=None)
    parser.add_argument("--persona", default=None)
    parser.add_argument("--layout", default=None)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    if args.list:
        print("Personas:")
        for pid, short in PERSONA_SHORT_ID.items():
            print(f"  {short:4s} -> {pid}")
        print("Layouts:")
        for name, short in LAYOUT_SHORT_ID.items():
            print(f"  {short:4s} -> {name}")
        print("Target items per layout:")
        for name in LAYOUTS:
            scene = load_scene(name)
            nr, na = compute_scene_stats(scene)
            lo, hi = compute_target_items(nr)
            print(f"  {name:25s}: {nr} rooms, {na} anchors -> {lo}-{hi} items")
        print(f"Mandatory items ({len(MANDATORY_ITEMS)}):")
        for item in MANDATORY_ITEMS:
            print(f"  {item}")
        exit(0)

    skip = args.skip_existing or (args.resume is not None)

    if args.persona and args.layout:
        generate_layout(args.persona, args.layout, args.model, args.output)
    elif args.persona:
        generate_all_for_persona(args.persona, args.model, args.output, skip_existing=skip)
    else:
        generate_all(args.model, args.output, skip_existing=skip, resume_from=args.resume)
