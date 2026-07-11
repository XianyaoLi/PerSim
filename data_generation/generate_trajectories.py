import json
import os
import argparse
from config import (PERSONAS, PERSONA_SHORT_ID, LAYOUTS, LAYOUT_SHORT_ID,
                    DEFAULT_MODEL, OUTPUT_DIR, SCENE_DIR, DAYS_PER_TRAJECTORY)
from api_client import call_llm_json
from prompt_templates import get_daily_activity_prompt

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def get_layout_dir(persona_id, layout_name, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    return os.path.join(base_dir, PERSONA_SHORT_ID[persona_id], "layouts", LAYOUT_SHORT_ID[layout_name])


def get_trajectory_dir(persona_id, layout_name, base_dir=None):
    return os.path.join(get_layout_dir(persona_id, layout_name, base_dir), "trajectory")


def compute_start_weekday(persona_id, layout_name):
    p_idx = list(PERSONAS.keys()).index(persona_id)
    l_idx = list(LAYOUTS).index(layout_name)
    return (p_idx * 3 + l_idx * 2) % 7


def day_of_week(day_number, offset=0):
    return WEEKDAYS[(offset + day_number - 1) % 7]


def weekend_note(day_number, offset=0):
    dow = day_of_week(day_number, offset)
    if dow in ("Saturday", "Sunday"):
        return "It is the weekend. The resident is likely to be home all day with a more relaxed schedule."
    return "It is a weekday. The resident may have work or school obligations during the day."


def find_last_completed_day(trajectory_dir):
    if not os.path.exists(trajectory_dir):
        return 0
    days = []
    for f in os.listdir(trajectory_dir):
        if f.startswith("day_") and f.endswith(".json"):
            try:
                days.append(int(f.replace("day_", "").replace(".json", "")))
            except ValueError:
                pass
    return max(days) if days else 0


def load_persona(persona_id, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    path = os.path.join(base_dir, PERSONA_SHORT_ID[persona_id], "persona.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_scene_anchors(layout_name):
    path = os.path.join(SCENE_DIR, f"{layout_name}_summary.json")
    scene = json.load(open(path, "r", encoding="utf-8"))
    anchors = []
    for room, objs in scene.items():
        anchors.extend(objs)
    return anchors


def load_positions(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["initial_object_positions"]


def save_positions(positions, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"initial_object_positions": positions}, f, ensure_ascii=False, indent=2)


VALID_RELATIONS = {"on", "in", "beside", "under", "hanging_on"}


def update_positions_from_trajectory(positions, trajectory, anchor_set):
    updated = dict(positions)
    for event in trajectory:
        for action in event.get("actions", []):
            obj = action.get("object")
            relation = action.get("relation")
            target = action.get("target_location")
            current = action.get("current_location")
            if not (obj and relation and target):
                continue
            if obj not in updated or target not in anchor_set:
                continue
            if current == target:
                continue
            if relation not in VALID_RELATIONS:
                relation = "on"
            updated[obj] = {"relation": relation, "anchor_object": target}
    return updated


def generate_single_day(persona_id, layout_name, day_number, total_days=None, model_key=DEFAULT_MODEL, base_dir=None):
    if total_days is None:
        total_days = DAYS_PER_TRAJECTORY
    layout_dir = get_layout_dir(persona_id, layout_name, base_dir)
    traj_dir = get_trajectory_dir(persona_id, layout_name, base_dir)
    os.makedirs(traj_dir, exist_ok=True)

    persona = load_persona(persona_id, base_dir)
    anchors = load_scene_anchors(layout_name)
    anchor_set = set(anchors)
    weekday_offset = compute_start_weekday(persona_id, layout_name)

    if day_number == 1:
        positions_path = os.path.join(layout_dir, "initial_positions.json")
    else:
        positions_path = os.path.join(traj_dir, f"positions_day_{day_number}.json")
        if not os.path.exists(positions_path):
            positions_path = os.path.join(layout_dir, "initial_positions.json")

    positions = load_positions(positions_path)
    movable_ids = list(positions.keys())

    prompt = get_daily_activity_prompt().format(
        allowed_movable_ids=json.dumps(movable_ids, indent=2),
        allowed_anchors=json.dumps(anchors, indent=2),
        initial_positions=json.dumps(positions, indent=2),
        persona=json.dumps({
            "persona": persona["persona"],
            "behavioral_rules": persona["behavioral_rules"],
            "big_five": persona.get("big_five", {}),
        }, indent=2),
        day_number=day_number,
        total_days=total_days,
        day_of_week=day_of_week(day_number, weekday_offset),
        weekend_note=weekend_note(day_number, weekday_offset),
    )

    result = call_llm_json(prompt, model_key=model_key, temperature=0.8, max_tokens=16384)

    traj_path = os.path.join(traj_dir, f"day_{day_number}.json")
    with open(traj_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    updated_positions = update_positions_from_trajectory(positions, result, anchor_set)
    next_positions_path = os.path.join(traj_dir, f"positions_day_{day_number + 1}.json")
    save_positions(updated_positions, next_positions_path)

    total_events = len(result)
    total_actions = sum(len(e.get("actions", [])) for e in result)
    unique_objects = set()
    for e in result:
        for a in e.get("actions", []):
            unique_objects.add(a.get("object", ""))

    p_short = PERSONA_SHORT_ID[persona_id]
    l_short = LAYOUT_SHORT_ID[layout_name]
    dow_short = day_of_week(day_number, weekday_offset)[:3]
    print(f"[OK] {p_short}/{l_short}/day_{day_number} ({dow_short}) -> {total_events} events, {total_actions} actions, {len(unique_objects)} objects moved")

    return result


def generate_trajectory(persona_id, layout_name, total_days=None, model_key=DEFAULT_MODEL, base_dir=None):
    if total_days is None:
        total_days = DAYS_PER_TRAJECTORY
    traj_dir = get_trajectory_dir(persona_id, layout_name, base_dir)
    last_day = find_last_completed_day(traj_dir)
    start_day = last_day + 1

    if last_day > 0:
        p_short = PERSONA_SHORT_ID[persona_id]
        l_short = LAYOUT_SHORT_ID[layout_name]
        print(f"[RESUME] {p_short}/{l_short}: last completed day={last_day}, starting from day {start_day}")

    weekday_offset = compute_start_weekday(persona_id, layout_name)
    if last_day == 0:
        p_short = PERSONA_SHORT_ID[persona_id]
        l_short = LAYOUT_SHORT_ID[layout_name]
        start_dow = day_of_week(1, weekday_offset)
        print(f"[START] {p_short}/{l_short}: {total_days} days, starts on {start_dow}")
        meta = {
            "persona_id": persona_id,
            "layout_name": layout_name,
            "total_days": total_days,
            "weekday_offset": weekday_offset,
            "start_day_of_week": start_dow,
        }
        os.makedirs(traj_dir, exist_ok=True)
        with open(os.path.join(traj_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    
    if start_day > total_days:
        print(f"[SKIP] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: all {total_days} days done")
        return

    failed_days = []
    for day in range(start_day, total_days + 1):
        try:
            generate_single_day(persona_id, layout_name, day, total_days, model_key, base_dir)
        except Exception as e:
            p_short = PERSONA_SHORT_ID[persona_id]
            l_short = LAYOUT_SHORT_ID[layout_name]
            print(f"[FAIL] {p_short}/{l_short}/day_{day}: {e}")
            failed_days.append(day)
    
    if failed_days:
        p_short = PERSONA_SHORT_ID[persona_id]
        l_short = LAYOUT_SHORT_ID[layout_name]
        print(f"[WARN] {p_short}/{l_short}: {len(failed_days)} failed days: {failed_days}")


def generate_all_for_persona(persona_id, total_days=None, model_key=DEFAULT_MODEL, base_dir=None):
    for layout_name in LAYOUTS:
        generate_trajectory(persona_id, layout_name, total_days, model_key, base_dir)


def generate_all(total_days=None, model_key=DEFAULT_MODEL, base_dir=None, resume_from=None):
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
                exit(1)

    for p_idx, persona_id in enumerate(persona_list):
        for l_idx, layout_name in enumerate(layout_list):
            if p_idx < start_p_idx:
                continue
            if p_idx == start_p_idx and l_idx < start_l_idx:
                continue
            generate_trajectory(persona_id, layout_name, total_days, model_key, base_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PerSim daily trajectories")
    parser.add_argument("--model", default=None, help="Model name for your LLM endpoint (default: LLM_MODEL from .env)")
    parser.add_argument("--output", default=None)
    parser.add_argument("--persona", default=None)
    parser.add_argument("--layout", default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    if args.persona and args.layout:
        generate_trajectory(args.persona, args.layout, args.days, args.model, args.output)
    elif args.persona:
        generate_all_for_persona(args.persona, args.days, args.model, args.output)
    else:
        generate_all(args.days, args.model, args.output, resume_from=args.resume)
