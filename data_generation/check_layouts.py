import json
import re
import difflib
import os
import argparse
from collections import defaultdict
from config import (PERSONAS, PERSONA_SHORT_ID, LAYOUTS, LAYOUT_SHORT_ID,
                    OUTPUT_DIR, SCENE_DIR, MOVABLE_ITEMS_PATH)

MANDATORY_ITEMS = [
    "cell_phone", "mug", "plate", "key", "backpack",
    "charger", "laptop", "rag", "wallet", "blanket",
    "pillow", "toothbrush", "bottle_of_water", "notebook", "bottle_of_dish_soap",
]

AMT_ITEMS = set(MANDATORY_ITEMS)


def get_layout_dir(persona_id, layout_name, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    return os.path.join(base_dir, PERSONA_SHORT_ID[persona_id], "layouts", LAYOUT_SHORT_ID[layout_name])


def extract_base_name(name):
    match = re.match(r"^(.*)_(\d+)$", name)
    if match:
        return match.group(1), int(match.group(2))
    return name, None


def load_scene_anchors(layout_name):
    path = os.path.join(SCENE_DIR, f"{layout_name}_summary.json")
    scene = json.load(open(path, "r", encoding="utf-8"))
    anchor_to_room = {}
    all_anchors = set()
    for room, anchors in scene.items():
        for a in anchors:
            anchor_to_room[a] = room
            all_anchors.add(a)
    return scene, anchor_to_room, all_anchors


def load_movable_ref():
    data = json.load(open(MOVABLE_ITEMS_PATH, "r", encoding="utf-8"))
    return set(data["movable_items"]), data["movable_items"]


def check_layout(persona_id, layout_name, base_dir=None, fix=True, verbose=True):
    layout_dir = get_layout_dir(persona_id, layout_name, base_dir)
    movable_file = os.path.join(layout_dir, "movable_items.json")
    positions_file = os.path.join(layout_dir, "initial_positions.json")

    if not os.path.exists(movable_file) or not os.path.exists(positions_file):
        if verbose:
            print(f"[SKIP] {PERSONA_SHORT_ID[persona_id]}/{LAYOUT_SHORT_ID[layout_name]}: files not found")
        return None

    movable_data = json.load(open(movable_file, "r", encoding="utf-8"))
    positions_data = json.load(open(positions_file, "r", encoding="utf-8"))
    movable_ref_set, movable_ref_list = load_movable_ref()
    scene, anchor_to_room, all_anchors = load_scene_anchors(layout_name)

    room_items = movable_data.get("room_movable_items", {})
    positions = positions_data.get("initial_object_positions", {})

    stats = {
        "persona_id": persona_id,
        "layout_name": layout_name,
        "total_items_before": sum(len(v) for v in room_items.values()),
        "rooms_used": len(room_items),
        "errors": defaultdict(int),
        "corrections": 0,
        "deletions": 0,
    }

    all_item_ids = set()
    for items in room_items.values():
        all_item_ids.update(items)

    items_to_delete = set()
    corrections = []

    for room, items in room_items.items():
        for item in items:
            base, number = extract_base_name(item)

            if base not in movable_ref_set:
                stats["errors"]["invalid_item"] += 1
                if verbose:
                    suggestions = difflib.get_close_matches(base, movable_ref_list, n=3, cutoff=0.6)
                    print(f"  [INVALID ITEM] '{item}' in '{room}'. Suggestions: {suggestions}")
                items_to_delete.add(item)
                continue

            if number is None:
                stats["errors"]["missing_suffix"] += 1
                items_to_delete.add(item)
                continue

            if item not in positions:
                stats["errors"]["missing_position"] += 1
                items_to_delete.add(item)
                continue

            pos = positions[item]
            anchor = pos.get("anchor_object", "")

            if anchor not in all_anchors:
                if anchor in all_item_ids:
                    movable_anchor_pos = positions.get(anchor, {})
                    correct_anchor = movable_anchor_pos.get("anchor_object", "")
                    if correct_anchor in all_anchors:
                        pos["anchor_object"] = correct_anchor
                        if pos.get("relation") == "in":
                            pos["relation"] = "beside"
                        stats["corrections"] += 1
                        corrections.append(f"'{item}': '{anchor}' -> '{correct_anchor}'")
                    else:
                        stats["errors"]["invalid_anchor"] += 1
                        items_to_delete.add(item)
                else:
                    stats["errors"]["invalid_anchor"] += 1
                    items_to_delete.add(item)
                continue

            anchor_room = anchor_to_room.get(anchor)
            if anchor_room and anchor_room != room:
                stats["errors"]["room_mismatch"] += 1
                items_to_delete.add(item)

    for item_key in positions:
        if item_key not in all_item_ids:
            stats["errors"]["orphan_position"] += 1

    stats["deletions"] = len(items_to_delete)

    if fix and (items_to_delete or corrections):
        for item in items_to_delete:
            positions.pop(item, None)
            for room, item_list in room_items.items():
                if item in item_list:
                    item_list.remove(item)
                    break

        with open(positions_file, "w", encoding="utf-8") as f:
            json.dump(positions_data, f, ensure_ascii=False, indent=2)
        with open(movable_file, "w", encoding="utf-8") as f:
            json.dump(movable_data, f, ensure_ascii=False, indent=2)

    stats["total_items_after"] = sum(len(v) for v in room_items.values())
    stats["unique_categories"] = len(set(extract_base_name(item)[0] for items in room_items.values() for item in items))
    stats["pass_rate"] = (stats["total_items_after"] / stats["total_items_before"] * 100) if stats["total_items_before"] > 0 else 0

    all_bases_after = set()
    for items in room_items.values():
        for item in items:
            base, _ = extract_base_name(item)
            all_bases_after.add(base)
    stats["missing_mandatory"] = [m for m in MANDATORY_ITEMS if m not in all_bases_after]

    amt_present = AMT_ITEMS & all_bases_after
    stats["amt_coverage"] = len(amt_present)
    stats["amt_total"] = len(AMT_ITEMS)
    stats["amt_missing"] = sorted(AMT_ITEMS - all_bases_after)

    amt_room_map = defaultdict(set)
    for room, items in room_items.items():
        for item in items:
            base, _ = extract_base_name(item)
            if base in AMT_ITEMS:
                room_type = room.rsplit("_", 1)[0] if room[-1].isdigit() else room
                amt_room_map[base].add(room_type)
    stats["amt_room_distribution"] = {k: sorted(v) for k, v in amt_room_map.items()}

    anchor_usage = defaultdict(int)
    for item_key, pos in positions.items():
        anchor = pos.get("anchor_object", "")
        if anchor:
            anchor_usage[anchor] += 1
    stats["max_items_per_anchor"] = max(anchor_usage.values()) if anchor_usage else 0
    stats["overloaded_anchors"] = sum(1 for v in anchor_usage.values() if v > 4)

    relation_counts = defaultdict(int)
    for pos in positions.values():
        rel = pos.get("relation", "unknown")
        relation_counts[rel] += 1
    stats["relation_distribution"] = dict(relation_counts)

    p_short = PERSONA_SHORT_ID[persona_id]
    l_short = LAYOUT_SHORT_ID[layout_name]
    status = "CLEAN" if not items_to_delete and not corrections else f"FIXED({stats['corrections']}corr,{stats['deletions']}del)"
    if verbose:
        print(f"[{status}] {p_short}/{l_short}: {stats['total_items_before']}->{stats['total_items_after']} items, "
              f"{stats['unique_categories']} categories, AMT={stats['amt_coverage']}/{stats['amt_total']}, "
              f"pass={stats['pass_rate']:.1f}%")

    return stats


def check_all(base_dir=None, fix=True):
    all_stats = []
    for persona_id in PERSONAS:
        for layout_name in LAYOUTS:
            s = check_layout(persona_id, layout_name, base_dir, fix=fix)
            if s:
                all_stats.append(s)
    return all_stats


def print_validation_summary(all_stats):
    if not all_stats:
        print("No layouts to summarize.")
        return

    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    total_before = sum(s["total_items_before"] for s in all_stats)
    total_after = sum(s["total_items_after"] for s in all_stats)
    total_corrections = sum(s["corrections"] for s in all_stats)
    total_deletions = sum(s["deletions"] for s in all_stats)
    total_layouts = len(all_stats)

    error_totals = defaultdict(int)
    for s in all_stats:
        for etype, count in s["errors"].items():
            error_totals[etype] += count

    items_after = [s["total_items_after"] for s in all_stats]
    cats = [s["unique_categories"] for s in all_stats]
    pass_rates = [s["pass_rate"] for s in all_stats]

    print(f"Layouts checked:        {total_layouts}")
    print(f"Total items (before):   {total_before}")
    print(f"Total items (after):    {total_after}")
    print(f"Auto-corrections:       {total_corrections}")
    print(f"Deletions:              {total_deletions}")
    print(f"Overall pass rate:      {total_after/total_before*100:.1f}%")
    print(f"Items per layout:       {min(items_after)}-{max(items_after)} (mean {sum(items_after)/len(items_after):.1f})")
    print(f"Categories per layout:  {min(cats)}-{max(cats)} (mean {sum(cats)/len(cats):.1f})")

    if error_totals:
        print(f"\nError breakdown:")
        for etype, count in sorted(error_totals.items(), key=lambda x: -x[1]):
            print(f"  {etype:20s}: {count}")

    print(f"\n{'='*70}")
    print("AMT ITEM COVERAGE (15 mandatory items)")
    print(f"{'='*70}")

    amt_full_coverage = sum(1 for s in all_stats if s.get("amt_coverage") == s.get("amt_total"))
    amt_coverages = [s.get("amt_coverage", 0) for s in all_stats]
    print(f"Layouts with all 15 AMT items: {amt_full_coverage}/{total_layouts} ({amt_full_coverage/total_layouts*100:.1f}%)")
    print(f"AMT items per layout:          {min(amt_coverages)}-{max(amt_coverages)} (mean {sum(amt_coverages)/len(amt_coverages):.1f})")

    amt_missing_freq = defaultdict(int)
    for s in all_stats:
        for m in s.get("amt_missing", []):
            amt_missing_freq[m] += 1
    if amt_missing_freq:
        print(f"Most frequently missing AMT items:")
        for item, count in sorted(amt_missing_freq.items(), key=lambda x: -x[1]):
            print(f"  {item:25s}: missing in {count}/{total_layouts} layouts ({count/total_layouts*100:.1f}%)")

    print(f"\nAMT item room placement patterns (across all layouts):")
    global_amt_rooms = defaultdict(lambda: defaultdict(int))
    for s in all_stats:
        for item, rooms in s.get("amt_room_distribution", {}).items():
            for room in rooms:
                global_amt_rooms[item][room] += 1
    for item in sorted(global_amt_rooms.keys()):
        rooms = global_amt_rooms[item]
        top_rooms = sorted(rooms.items(), key=lambda x: -x[1])[:3]
        room_str = ", ".join(f"{r}({c})" for r, c in top_rooms)
        print(f"  {item:25s}: {room_str}")

    print(f"\n{'='*70}")
    print("MANDATORY ITEMS CHECK")
    print(f"{'='*70}")

    mandatory_missing_count = sum(1 for s in all_stats if s.get("missing_mandatory"))
    print(f"Layouts with missing mandatory items: {mandatory_missing_count}/{total_layouts}")
    if mandatory_missing_count > 0:
        missing_freq = defaultdict(int)
        for s in all_stats:
            for m in s.get("missing_mandatory", []):
                missing_freq[m] += 1
        for item, count in sorted(missing_freq.items(), key=lambda x: -x[1]):
            print(f"  {item:25s}: missing in {count} layouts")

    print(f"\nRelation type distribution:")
    global_relations = defaultdict(int)
    for s in all_stats:
        for rel, count in s.get("relation_distribution", {}).items():
            global_relations[rel] += count
    total_rels = sum(global_relations.values())
    for rel, count in sorted(global_relations.items(), key=lambda x: -x[1]):
        print(f"  {rel:15s}: {count:6d} ({count/total_rels*100:.1f}%)")

    overloaded = sum(s.get("overloaded_anchors", 0) for s in all_stats)
    max_per_anchor = max(s.get("max_items_per_anchor", 0) for s in all_stats)
    print(f"\nAnchor saturation:")
    print(f"  Max items on single anchor: {max_per_anchor}")
    print(f"  Total overloaded anchors (>4 items): {overloaded}")

    print(f"\n{'='*70}")
    print("PER-PERSONA SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Persona':6s} | {'Items':>8s} | {'Cats':>6s} | {'AMT':>5s} | {'Pass%':>7s}")
    print(f"  {'-'*6} | {'-'*8} | {'-'*6} | {'-'*5} | {'-'*7}")
    persona_groups = defaultdict(list)
    for s in all_stats:
        persona_groups[s["persona_id"]].append(s)
    for pid in PERSONAS:
        if pid not in persona_groups:
            continue
        group = persona_groups[pid]
        avg_items = sum(s["total_items_after"] for s in group) / len(group)
        avg_cats = sum(s["unique_categories"] for s in group) / len(group)
        avg_amt = sum(s["amt_coverage"] for s in group) / len(group)
        avg_pass = sum(s["pass_rate"] for s in group) / len(group)
        print(f"  {PERSONA_SHORT_ID[pid]:6s} | {avg_items:8.1f} | {avg_cats:6.1f} | {avg_amt:5.1f} | {avg_pass:6.1f}%")

    print(f"\n{'='*70}")
    print("PER-LAYOUT SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Layout':6s} | {'Items':>8s} | {'Cats':>6s} | {'AMT':>5s} | {'Pass%':>7s}")
    print(f"  {'-'*6} | {'-'*8} | {'-'*6} | {'-'*5} | {'-'*7}")
    layout_groups = defaultdict(list)
    for s in all_stats:
        layout_groups[s["layout_name"]].append(s)
    for lname in LAYOUTS:
        if lname not in layout_groups:
            continue
        group = layout_groups[lname]
        avg_items = sum(s["total_items_after"] for s in group) / len(group)
        avg_cats = sum(s["unique_categories"] for s in group) / len(group)
        avg_amt = sum(s["amt_coverage"] for s in group) / len(group)
        avg_pass = sum(s["pass_rate"] for s in group) / len(group)
        print(f"  {LAYOUT_SHORT_ID[lname]:6s} | {avg_items:8.1f} | {avg_cats:6.1f} | {avg_amt:5.1f} | {avg_pass:6.1f}%")


def save_validation_stats(all_stats, base_dir=None):
    if base_dir is None:
        base_dir = OUTPUT_DIR
    path = os.path.join(base_dir, "layout_validation_stats.json")
    serializable = []
    for s in all_stats:
        entry = dict(s)
        entry["errors"] = dict(entry["errors"])
        serializable.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"Validation stats saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate PerSim layout instantiations")
    parser.add_argument("--output", default=None)
    parser.add_argument("--persona", default=None)
    parser.add_argument("--layout", default=None)
    parser.add_argument("--no-fix", action="store_true")
    parser.add_argument("--save-stats", action="store_true")
    args = parser.parse_args()

    fix = not args.no_fix

    if args.persona and args.layout:
        check_layout(args.persona, args.layout, args.output, fix=fix)
    elif args.persona:
        stats = []
        for lname in LAYOUTS:
            s = check_layout(args.persona, lname, args.output, fix=fix)
            if s:
                stats.append(s)
        if stats:
            print_validation_summary(stats)
    else:
        stats = check_all(args.output, fix=fix)
        print_validation_summary(stats)
        if args.save_stats:
            save_validation_stats(stats, args.output)
