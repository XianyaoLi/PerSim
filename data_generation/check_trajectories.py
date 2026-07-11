import json
import os
import re
import argparse
from collections import defaultdict
from config import (PERSONAS, PERSONA_SHORT_ID, LAYOUTS, LAYOUT_SHORT_ID,
                    OUTPUT_DIR, SCENE_DIR, DAYS_PER_TRAJECTORY)

VALID_RELATIONS = {"on", "in", "beside", "under", "hanging_on"}

AMT_ITEMS = {
    "cell_phone", "mug", "plate", "key", "backpack",
    "charger", "laptop", "rag", "wallet", "blanket",
    "pillow", "toothbrush", "bottle_of_water", "notebook", "bottle_of_dish_soap",
}


def extract_base(name):
    parts = name.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return name


def get_layout_dir(persona_id, layout_name, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    return os.path.join(base_dir, PERSONA_SHORT_ID[persona_id], "layouts", LAYOUT_SHORT_ID[layout_name])


def get_trajectory_dir(persona_id, layout_name, base_dir=None):
    return os.path.join(get_layout_dir(persona_id, layout_name, base_dir), "trajectory")


def load_scene_anchors(layout_name):
    path = os.path.join(SCENE_DIR, f"{layout_name}_summary.json")
    scene = json.load(open(path, "r", encoding="utf-8"))
    anchor_to_room = {}
    all_anchors = set()
    for room, objs in scene.items():
        for obj in objs:
            anchor_to_room[obj] = room
            all_anchors.add(obj)
    return anchor_to_room, all_anchors


def load_initial_positions(persona_id, layout_name, base_dir=None):
    layout_dir = get_layout_dir(persona_id, layout_name, base_dir)
    path = os.path.join(layout_dir, "initial_positions.json")
    if not os.path.exists(path):
        return None
    data = json.load(open(path, "r", encoding="utf-8"))
    return data.get("initial_object_positions", {})


def load_movable_ids(persona_id, layout_name, base_dir=None):
    layout_dir = get_layout_dir(persona_id, layout_name, base_dir)
    path = os.path.join(layout_dir, "movable_items.json")
    if not os.path.exists(path):
        return set()
    data = json.load(open(path, "r", encoding="utf-8"))
    ids = set()
    for items in data.get("room_movable_items", {}).values():
        ids.update(items)
    return ids


def sanitize_anchor(value, valid_anchors, sorted_anchors=None):
    if value in valid_anchors:
        return value, False
    if sorted_anchors is None:
        sorted_anchors = sorted(valid_anchors, key=len, reverse=True)
    for anchor in sorted_anchors:
        if anchor in value:
            return anchor, True
    return value, False


def check_trajectory(persona_id, layout_name, base_dir=None, fix=True, verbose=True):
    traj_dir = get_trajectory_dir(persona_id, layout_name, base_dir)
    if not os.path.exists(traj_dir):
        if verbose:
            print(f"[SKIP] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: no trajectory dir")
        return None

    anchor_to_room, all_anchors = load_scene_anchors(layout_name)
    sorted_anchors = sorted(all_anchors, key=len, reverse=True)
    initial_positions = load_initial_positions(persona_id, layout_name, base_dir)
    movable_ids = load_movable_ids(persona_id, layout_name, base_dir)

    if initial_positions is None:
        if verbose:
            print(f"[SKIP] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: no initial_positions")
        return None

    day_files = sorted([f for f in os.listdir(traj_dir) if re.match(r"day_\d+\.json", f)],
                       key=lambda x: int(re.search(r"\d+", x).group()))

    stats = {
        "persona_id": persona_id,
        "layout_name": layout_name,
        "days_found": len(day_files),
        "total_events": 0,
        "total_actions_before": 0,
        "total_actions_after": 0,
        "errors": defaultdict(int),
        "sanitized_anchors": 0,
        "quarantined_actions": 0,
        "corrected_targets": 0,
        "unique_objects_moved": set(),
        "cross_room_moves": 0,
        "events_per_day": [],
        "actions_per_day": [],
        "objects_per_day": [],
        "time_violations": 0,
        "rooms_touched_per_day": [],
        "amt_moves": defaultdict(int),
        "amt_cross_room": defaultdict(int),
        "relation_counts": defaultdict(int),
        "hourly_actions": defaultdict(int),
    }

    live_positions = dict(initial_positions)

    for day_file in day_files:
        day_path = os.path.join(traj_dir, day_file)
        events = json.load(open(day_path, "r", encoding="utf-8"))

        if not isinstance(events, list):
            stats["errors"]["invalid_format"] += 1
            continue

        for event in events:
            for action in event.get("actions", []):
                for field in ["current_location", "target_location"]:
                    val = action.get(field, "")
                    if isinstance(val, str) and val not in all_anchors:
                        new_val, changed = sanitize_anchor(val, all_anchors, sorted_anchors)
                        if changed:
                            action[field] = new_val
                            stats["sanitized_anchors"] += 1

        day_actions_before = 0
        day_actions_after = 0
        day_objects = set()
        day_rooms = set()
        quarantined = set()
        last_time = ""

        for event in events:
            stats["total_events"] += 1
            event_time = event.get("time", "")
            if event_time and event_time <= last_time:
                stats["time_violations"] += 1
            if event_time:
                last_time = event_time

            original_actions = event.get("actions", [])
            filtered_actions = []

            for action in original_actions:
                day_actions_before += 1
                obj = action.get("object", "")
                current = action.get("current_location", "")
                target = action.get("target_location", "")
                relation = action.get("relation", "")

                if obj in quarantined:
                    stats["errors"]["quarantined_repeat"] += 1
                    continue

                if obj not in movable_ids:
                    stats["errors"]["invalid_object"] += 1
                    quarantined.add(obj)
                    continue

                if obj in live_positions and live_positions[obj]["anchor_object"] != current:
                    stats["errors"]["position_mismatch"] += 1
                    quarantined.add(obj)
                    continue

                if current not in all_anchors:
                    stats["errors"]["invalid_current"] += 1
                    quarantined.add(obj)
                    continue

                if target not in all_anchors:
                    if target in movable_ids and target in live_positions:
                        correct = live_positions[target]["anchor_object"]
                        action["target_location"] = correct
                        target = correct
                        if relation == "in":
                            action["relation"] = "beside"
                            relation = "beside"
                        stats["corrected_targets"] += 1
                    else:
                        stats["errors"]["invalid_target"] += 1
                        quarantined.add(obj)
                        continue

                current_room = anchor_to_room.get(current, "")
                target_room = anchor_to_room.get(target, "")

                # Filter: same-anchor no-ops (prompt: current != target)
                if current == target:
                    stats["errors"]["same_anchor"] += 1
                    continue

                # Validate relation is standard
                if relation not in VALID_RELATIONS:
                    stats["errors"]["non_standard_relation"] += 1
                    action["relation"] = "on"  # default fallback
                    relation = "on"

                action["current_room"] = current_room
                action["target_room"] = target_room
                if current_room and target_room and current_room != target_room:
                    stats["cross_room_moves"] += 1

                base = extract_base(obj)
                is_cross = current_room and target_room and current_room != target_room
                if base in AMT_ITEMS:
                    stats["amt_moves"][base] += 1
                    if is_cross:
                        stats["amt_cross_room"][base] += 1

                stats["relation_counts"][relation] += 1

                if event_time:
                    try:
                        hour = int(event_time.split(":")[0])
                        stats["hourly_actions"][hour] += 1
                    except ValueError:
                        pass

                live_positions[obj] = {"relation": relation, "anchor_object": target}
                day_objects.add(obj)
                day_rooms.add(current_room)
                day_rooms.add(target_room)
                filtered_actions.append(action)
                day_actions_after += 1

            event["actions"] = filtered_actions

        stats["quarantined_actions"] += len(quarantined)
        stats["total_actions_before"] += day_actions_before
        stats["total_actions_after"] += day_actions_after
        stats["unique_objects_moved"].update(day_objects)
        stats["events_per_day"].append(sum(1 for e in events if e.get("actions")))
        stats["actions_per_day"].append(day_actions_after)
        stats["objects_per_day"].append(len(day_objects))
        stats["rooms_touched_per_day"].append(len(day_rooms))

        if fix:
            with open(day_path, "w", encoding="utf-8") as f:
                json.dump(events, f, ensure_ascii=False, indent=2)

    stats["unique_objects_moved"] = len(stats["unique_objects_moved"])
    stats["action_pass_rate"] = (stats["total_actions_after"] / stats["total_actions_before"] * 100) if stats["total_actions_before"] > 0 else 0
    stats["object_coverage"] = (stats["unique_objects_moved"] / len(movable_ids) * 100) if movable_ids else 0
    stats["amt_moves"] = dict(stats["amt_moves"])
    stats["amt_cross_room"] = dict(stats["amt_cross_room"])
    stats["relation_counts"] = dict(stats["relation_counts"])
    stats["hourly_actions"] = dict(stats["hourly_actions"])

    p_short = PERSONA_SHORT_ID[persona_id]
    l_short = LAYOUT_SHORT_ID[layout_name]
    if verbose:
        has_issues = stats['total_actions_before'] != stats['total_actions_after']
        if not has_issues:
            label = "CLEAN"
        elif fix:
            label = "FIXED"
        else:
            label = "CHECK"
        print(f"[{label}] "
              f"{p_short}/{l_short}: {stats['days_found']} days, "
              f"{stats['total_actions_before']}->{stats['total_actions_after']} actions "
              f"(pass={stats['action_pass_rate']:.1f}%), "
              f"{stats['unique_objects_moved']} objects moved ({stats['object_coverage']:.0f}% coverage), "
              f"{stats['cross_room_moves']} cross-room")

    return stats


def check_all(base_dir=None, fix=True):
    all_stats = []
    for persona_id in PERSONAS:
        for layout_name in LAYOUTS:
            s = check_trajectory(persona_id, layout_name, base_dir, fix=fix)
            if s:
                all_stats.append(s)
    return all_stats


def safe_mean(lst):
    return sum(lst) / len(lst) if lst else 0


def safe_min(lst):
    return min(lst) if lst else 0


def safe_max(lst):
    return max(lst) if lst else 0


def print_validation_summary(all_stats):
    if not all_stats:
        print("No trajectories to summarize.")
        return

    print("\n" + "=" * 80)
    print("TRAJECTORY VALIDATION SUMMARY (for paper)")
    print("=" * 80)

    total_days = sum(s["days_found"] for s in all_stats)
    total_before = sum(s["total_actions_before"] for s in all_stats)
    total_after = sum(s["total_actions_after"] for s in all_stats)
    total_events = sum(s["total_events"] for s in all_stats)
    total_cross = sum(s["cross_room_moves"] for s in all_stats)
    total_sanitized = sum(s["sanitized_anchors"] for s in all_stats)
    total_corrected = sum(s["corrected_targets"] for s in all_stats)

    print(f"\n--- Overall ---")
    print(f"Trajectories checked:     {len(all_stats)}")
    print(f"Total days:               {total_days}")
    print(f"Total events:             {total_events}")
    print(f"Total actions (before):   {total_before}")
    print(f"Total actions (after):    {total_after}")
    print(f"Overall pass rate:        {total_after/total_before*100:.1f}%" if total_before else "N/A")
    print(f"Sanitized anchors:        {total_sanitized}")
    print(f"Corrected targets:        {total_corrected}")
    print(f"Cross-room moves:         {total_cross} ({total_cross/total_after*100:.1f}%)" if total_after else "")

    error_totals = defaultdict(int)
    for s in all_stats:
        for k, v in s["errors"].items():
            error_totals[k] += v
    if error_totals:
        print(f"\n--- Error Breakdown ---")
        for k, v in sorted(error_totals.items(), key=lambda x: -x[1]):
            print(f"  {k:25s}: {v}")

    all_epd = []
    all_apd = []
    all_opd = []
    all_rpd = []
    for s in all_stats:
        all_epd.extend(s["events_per_day"])
        all_apd.extend(s["actions_per_day"])
        all_opd.extend(s["objects_per_day"])
        all_rpd.extend(s["rooms_touched_per_day"])

    print(f"\n--- Per-Day Statistics ---")
    print(f"Events/day:   {safe_mean(all_epd):.1f} (range {safe_min(all_epd)}-{safe_max(all_epd)})")
    print(f"Actions/day:  {safe_mean(all_apd):.1f} (range {safe_min(all_apd)}-{safe_max(all_apd)})")
    print(f"Objects/day:  {safe_mean(all_opd):.1f} (range {safe_min(all_opd)}-{safe_max(all_opd)})")
    print(f"Rooms/day:    {safe_mean(all_rpd):.1f} (range {safe_min(all_rpd)}-{safe_max(all_rpd)})")

    print(f"\n--- AMT Item Movement Analysis (15 items) ---")
    global_amt = defaultdict(int)
    global_amt_xr = defaultdict(int)
    for s in all_stats:
        for item, c in s.get("amt_moves", {}).items():
            global_amt[item] += c
        for item, c in s.get("amt_cross_room", {}).items():
            global_amt_xr[item] += c
    print(f"  {'Item':25s} | {'Moves':>7s} | {'XRoom':>7s} | {'XRoom%':>7s}")
    print(f"  {'-'*25} | {'-'*7} | {'-'*7} | {'-'*7}")
    for item in sorted(global_amt.keys(), key=lambda x: -global_amt[x]):
        mv = global_amt[item]
        xr = global_amt_xr.get(item, 0)
        print(f"  {item:25s} | {mv:7d} | {xr:7d} | {xr/mv*100 if mv else 0:6.1f}%")
    amt_total = sum(global_amt.values())
    if total_after:
        print(f"  AMT items share of all actions: {amt_total}/{total_after} ({amt_total/total_after*100:.1f}%)")

    print(f"\n--- Relation Distribution ---")
    global_rels = defaultdict(int)
    for s in all_stats:
        for rel, c in s.get("relation_counts", {}).items():
            global_rels[rel] += c
    rel_total = sum(global_rels.values())
    for rel, c in sorted(global_rels.items(), key=lambda x: -x[1]):
        print(f"  {rel:15s}: {c:7d} ({c/rel_total*100:.1f}%)")

    time_violations = sum(s["time_violations"] for s in all_stats)
    print(f"\n--- Time Order Violations: {time_violations} ---")

    print(f"\n--- Per-Persona Summary ---")
    print(f"  {'Persona':6s} | {'Days':>5s} | {'Act/day':>8s} | {'Obj/day':>8s} | {'XRoom%':>7s} | {'Pass%':>7s} | {'ObjCov%':>8s}")
    print(f"  {'-'*6} | {'-'*5} | {'-'*8} | {'-'*8} | {'-'*7} | {'-'*7} | {'-'*8}")
    persona_groups = defaultdict(list)
    for s in all_stats:
        persona_groups[s["persona_id"]].append(s)
    for pid in PERSONAS:
        if pid not in persona_groups:
            continue
        group = persona_groups[pid]
        days = sum(s["days_found"] for s in group)
        apd = []
        opd = []
        for s in group:
            apd.extend(s["actions_per_day"])
            opd.extend(s["objects_per_day"])
        total_a = sum(s["total_actions_after"] for s in group)
        total_cr = sum(s["cross_room_moves"] for s in group)
        avg_pass = safe_mean([s["action_pass_rate"] for s in group])
        avg_cov = safe_mean([s["object_coverage"] for s in group])
        xr_pct = (total_cr / total_a * 100) if total_a else 0
        print(f"  {PERSONA_SHORT_ID[pid]:6s} | {days:5d} | {safe_mean(apd):8.1f} | {safe_mean(opd):8.1f} | {xr_pct:6.1f}% | {avg_pass:6.1f}% | {avg_cov:7.1f}%")

    print(f"\n--- Per-Layout Summary ---")
    print(f"  {'Layout':6s} | {'Days':>5s} | {'Act/day':>8s} | {'Obj/day':>8s} | {'XRoom%':>7s} | {'Pass%':>7s}")
    print(f"  {'-'*6} | {'-'*5} | {'-'*8} | {'-'*8} | {'-'*7} | {'-'*7}")
    layout_groups = defaultdict(list)
    for s in all_stats:
        layout_groups[s["layout_name"]].append(s)
    for lname in LAYOUTS:
        if lname not in layout_groups:
            continue
        group = layout_groups[lname]
        days = sum(s["days_found"] for s in group)
        apd = []
        opd = []
        for s in group:
            apd.extend(s["actions_per_day"])
            opd.extend(s["objects_per_day"])
        total_a = sum(s["total_actions_after"] for s in group)
        total_cr = sum(s["cross_room_moves"] for s in group)
        avg_pass = safe_mean([s["action_pass_rate"] for s in group])
        xr_pct = (total_cr / total_a * 100) if total_a else 0
        print(f"  {LAYOUT_SHORT_ID[lname]:6s} | {days:5d} | {safe_mean(apd):8.1f} | {safe_mean(opd):8.1f} | {xr_pct:6.1f}% | {avg_pass:6.1f}%")

    coverages = [s["object_coverage"] for s in all_stats]
    print(f"\n--- Object Coverage ---")
    print(f"Mean: {safe_mean(coverages):.1f}%, Min: {safe_min(coverages):.1f}%, Max: {safe_max(coverages):.1f}%")
    low_cov = [(s["persona_id"], s["layout_name"], s["object_coverage"]) for s in all_stats if s["object_coverage"] < 30]
    if low_cov:
        print(f"Low coverage (<30%):")
        for pid, ln, cov in sorted(low_cov, key=lambda x: x[2]):
            print(f"  {PERSONA_SHORT_ID[pid]}/{LAYOUT_SHORT_ID[ln]}: {cov:.1f}%")


def save_validation_stats(all_stats, base_dir=None, tag=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    if tag:
        filename = f"trajectory_validation_stats_{tag}.json"
    else:
        filename = "trajectory_validation_stats.json"
    path = os.path.join(base_dir, filename)
    serializable = []
    for s in all_stats:
        entry = dict(s)
        entry["errors"] = dict(entry["errors"])
        serializable.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"\nValidation stats saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate PerSim trajectory data")
    parser.add_argument("--output", default=None)
    parser.add_argument("--persona", default=None)
    parser.add_argument("--layout", default=None)
    parser.add_argument("--no-fix", action="store_true")
    parser.add_argument("--save-stats", action="store_true")
    args = parser.parse_args()

    fix = not args.no_fix

    if args.persona and args.layout:
        s = check_trajectory(args.persona, args.layout, args.output, fix=fix)
        if s:
            print_validation_summary([s])
            if args.save_stats:
                tag = f"{PERSONA_SHORT_ID[args.persona]}_{LAYOUT_SHORT_ID[args.layout]}"
                save_validation_stats([s], args.output, tag=tag)
    elif args.persona:
        stats = []
        for lname in LAYOUTS:
            s = check_trajectory(args.persona, lname, args.output, fix=fix)
            if s:
                stats.append(s)
        if stats:
            print_validation_summary(stats)
            if args.save_stats:
                save_validation_stats(stats, args.output, tag=PERSONA_SHORT_ID[args.persona])
    else:
        stats = check_all(args.output, fix=fix)
        print_validation_summary(stats)
        if args.save_stats:
            save_validation_stats(stats, args.output, tag="all")
