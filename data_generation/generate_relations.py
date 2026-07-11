import os
import re
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
import traceback


LAYOUT_MAP = {
    "l1": "Rs_int",
    "l2": "Ihlen_1_int",
    "l3": "Merom_1_int",
    "l4": "Wainscott_0_int",
    "l5": "house_single_floor",
}

DISTANCE_BINS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

ROOM_NORMALIZE = {
    "kitchen": "kitchen",
    "living_room": "living_room",
    "bedroom": "bedroom",
    "childs_room": "bedroom",
    "bathroom": "bathroom",
    "dining_room": "dining_room",
    "entryway": "entryway",
    "corridor": "corridor",
    "closet": "utility",
    "empty_room": "utility",
    "utility_room": "utility",
    "storage_room": "utility",
    "sauna": "other",
    "garage": "other",
}

PERSONAS = {
    "P1":  {"O": 0.552, "C": 0.513, "E": 0.331, "A": 0.520, "N": 0.599},
    "P2":  {"O": 0.552, "C": 0.513, "E": 0.331, "A": 0.890, "N": 0.125},
    "P3":  {"O": 0.552, "C": 0.513, "E": 0.815, "A": 0.520, "N": 0.125},
    "P4":  {"O": 0.552, "C": 0.513, "E": 0.815, "A": 0.890, "N": 0.599},
    "P5":  {"O": 0.552, "C": 0.953, "E": 0.331, "A": 0.520, "N": 0.125},
    "P6":  {"O": 0.552, "C": 0.953, "E": 0.331, "A": 0.890, "N": 0.599},
    "P7":  {"O": 0.552, "C": 0.953, "E": 0.815, "A": 0.520, "N": 0.599},
    "P8":  {"O": 0.552, "C": 0.953, "E": 0.815, "A": 0.890, "N": 0.125},
    "P9":  {"O": 0.908, "C": 0.513, "E": 0.331, "A": 0.520, "N": 0.125},
    "P10": {"O": 0.908, "C": 0.513, "E": 0.331, "A": 0.890, "N": 0.599},
    "P11": {"O": 0.908, "C": 0.513, "E": 0.815, "A": 0.520, "N": 0.599},
    "P12": {"O": 0.908, "C": 0.513, "E": 0.815, "A": 0.890, "N": 0.125},
    "P13": {"O": 0.908, "C": 0.953, "E": 0.331, "A": 0.520, "N": 0.599},
    "P14": {"O": 0.908, "C": 0.953, "E": 0.331, "A": 0.890, "N": 0.125},
    "P15": {"O": 0.908, "C": 0.953, "E": 0.815, "A": 0.520, "N": 0.125},
    "P16": {"O": 0.908, "C": 0.953, "E": 0.815, "A": 0.890, "N": 0.599},
}

PERSONA_VECTOR_MAP = {}
for _pid, _traits in PERSONAS.items():
    PERSONA_VECTOR_MAP[_pid.lower()] = [_traits["O"], _traits["C"], _traits["E"], _traits["A"], _traits["N"]]

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def normalize_room(raw_room):
    base = re.sub(r"_\d+$", "", raw_room)
    return ROOM_NORMALIZE.get(base, "other")


def bin_distance(dist):
    for b in DISTANCE_BINS:
        if dist <= b:
            return b
    return DISTANCE_BINS[-1]


def calculate_distance(p1, p2):
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def extract_anchor_category(anchor_name):
    return re.sub(r"_[a-z]{6}_\d+$", "", anchor_name)


def extract_movable_category(obj_name):
    return re.sub(r"_\d+$", "", obj_name)


def compute_start_weekday(persona_id, layout_id):
    p_idx = int(re.search(r"\d+", persona_id).group()) - 1
    l_idx = int(re.search(r"\d+", layout_id).group()) - 1
    return (p_idx * 3 + l_idx * 2) % 7


def get_day_of_week(day_number, offset=0):
    return WEEKDAYS[(offset + day_number - 1) % 7]


def parse_time_hour(time_str):
    if not time_str:
        return -1
    try:
        return int(time_str.split(":")[0])
    except (ValueError, IndexError):
        return -1


def resolve_movable_position(obj_name, anchor_name, anchor_positions, anchor_extents,
                              same_anchor_objects, relation_type="on", noise_scale=0.15):
    if anchor_name not in anchor_positions:
        return None

    base = np.array(anchor_positions[anchor_name])
    extent = np.array(anchor_extents.get(anchor_name, [0.5, 0.5, 0.5]))
    half = np.clip(np.abs(extent) / 2, 0.05, 1.5)

    obj_list = sorted(same_anchor_objects)
    n = max(len(obj_list), 1)
    idx = obj_list.index(obj_name) if obj_name in obj_list else 0

    if n > 1:
        angle = 2 * np.pi * idx / n
        spread = min(half[0], half[1]) * 0.6
        offset_xy = np.array([spread * np.cos(angle), spread * np.sin(angle)])
    else:
        offset_xy = np.zeros(2)

    noise_xy = np.random.uniform(-noise_scale * half[:2], noise_scale * half[:2])

    pos = base.copy()
    pos[0] += offset_xy[0] + noise_xy[0]
    pos[1] += offset_xy[1] + noise_xy[1]

    if relation_type == "on":
        pos[2] = base[2] + abs(extent[2]) / 2 + 0.03
    elif relation_type == "in":
        pos[2] = base[2] + np.random.uniform(-0.1, 0.1)
    elif relation_type == "under":
        pos[2] = base[2] - abs(extent[2]) / 2 - 0.05
    elif relation_type == "beside":
        side = 1 if idx % 2 == 0 else -1
        pos[0] += side * (half[0] + 0.15)
        pos[2] = base[2]
    elif relation_type == "hanging_on":
        pos[2] = base[2] + abs(extent[2]) / 2 * 0.7

    return pos.tolist()


def load_scene_data(scene_info_dir, scene_name):
    pos_path = scene_info_dir / f"{scene_name}_pos_info.json"
    if not pos_path.exists():
        raise FileNotFoundError(f"{pos_path}")

    with open(pos_path) as f:
        all_objects = json.load(f)

    positions = {}
    extents = {}
    rooms = {}

    for name, data in all_objects.items():
        positions[name] = data["position"]
        extents[name] = data.get("aabb_extent", [0.5, 0.5, 0.5])
        if data.get("rooms_normalized"):
            rooms[name] = data["rooms_normalized"][0]
        elif data.get("rooms"):
            rooms[name] = normalize_room(data["rooms"][0])

    return positions, extents, rooms


def build_anchor_set_from_layout(layout_data):
    anchors = set()
    for room_name, room_info in layout_data.items():
        for a in room_info.get("unmovable_objects", []):
            anchors.add(a)
    return anchors


def build_initial_state(initial_positions_data, layout_data, anchor_set,
                         scene_positions, scene_extents, scene_rooms):
    movable_positions = {}
    movable_anchors = {}
    movable_rooms = {}
    movable_relations = {}
    anchor_to_objects = defaultdict(set)

    obj_room_map = {}
    for room_name, room_info in layout_data.items():
        for obj_name in room_info.get("movable_objects", []):
            obj_room_map[obj_name] = room_name

    init_items = initial_positions_data.get("initial_object_positions", initial_positions_data)

    for obj_name, info in init_items.items():
        anchor = info.get("anchor_object", "")
        rel = info.get("relation", "on")
        movable_anchors[obj_name] = anchor
        movable_relations[obj_name] = rel
        raw_room = obj_room_map.get(obj_name, scene_rooms.get(anchor, "unknown"))
        movable_rooms[obj_name] = normalize_room(raw_room) if raw_room != "unknown" else "unknown"
        if anchor:
            anchor_to_objects[anchor].add(obj_name)

    for anchor, objects in anchor_to_objects.items():
        for obj_name in objects:
            rel = init_items.get(obj_name, {}).get("relation", "on")
            pos = resolve_movable_position(
                obj_name, anchor, scene_positions, scene_extents, objects, rel
            )
            if pos is not None:
                movable_positions[obj_name] = pos

    return movable_positions, movable_anchors, movable_rooms, movable_relations, anchor_to_objects


def extract_relations(center_anchor, obj_name, all_positions, all_meta,
                       scene_positions, max_radius):
    if center_anchor not in scene_positions:
        return []

    center_pos = scene_positions[center_anchor]
    relations = []

    for name, pos in all_positions.items():
        if name == obj_name or pos is None:
            continue
        dist = calculate_distance(center_pos, pos)
        if dist > max_radius:
            continue
        meta = all_meta.get(name, {})
        entry = {
            "name": name,
            "category": meta.get("category", ""),
            "type": meta.get("type", "unknown"),
            "distance": round(dist, 4),
            "distance_bin": bin_distance(dist),
            "room": meta.get("room", "unknown"),
        }
        if meta.get("type") == "movable":
            entry["anchor"] = meta.get("anchor", "")
            entry["anchor_category"] = extract_anchor_category(meta.get("anchor", ""))
            entry["relation"] = meta.get("relation", "on")
        if meta.get("type") == "anchor":
            entry["anchor_category"] = meta.get("category", "")
        relations.append(entry)

    relations.sort(key=lambda x: x["distance"])
    return relations


def build_snapshot(movable_positions, movable_anchors, movable_rooms, movable_relations,
                    anchor_set, scene_positions, scene_rooms):
    all_positions = {}
    all_meta = {}

    for name in anchor_set:
        if name in scene_positions:
            all_positions[name] = scene_positions[name]
            cat = extract_anchor_category(name)
            all_meta[name] = {
                "type": "anchor",
                "category": cat,
                "room": scene_rooms.get(name, "unknown"),
            }

    for name, pos in movable_positions.items():
        if pos is None:
            continue
        all_positions[name] = pos
        cat = extract_movable_category(name)
        all_meta[name] = {
            "type": "movable",
            "category": cat,
            "room": movable_rooms.get(name, "unknown"),
            "anchor": movable_anchors.get(name, ""),
            "relation": movable_relations.get(name, "on"),
        }

    return all_positions, all_meta


def process_combo(persona_dir, layout_id, scene_name, scene_positions,
                   scene_extents, scene_rooms, max_radius):

    base = persona_dir / "layouts" / layout_id
    if not base.exists():
        return 0

    layout_file = base / "household_layout.json"
    init_file = base / "initial_positions.json"
    traj_dir = base / "trajectory"

    if not layout_file.exists() or not init_file.exists() or not traj_dir.exists():
        missing = []
        if not layout_file.exists(): missing.append("household_layout.json")
        if not init_file.exists(): missing.append("initial_positions.json")
        if not traj_dir.exists(): missing.append("trajectory/")
        print(f"  SKIP: missing {', '.join(missing)}")
        return 0

    with open(layout_file) as f:
        layout_data = json.load(f)
    with open(init_file) as f:
        init_data = json.load(f)

    anchor_set = build_anchor_set_from_layout(layout_data)

    movable_positions, movable_anchors, movable_rooms, movable_relations, anchor_to_objects = \
        build_initial_state(init_data, layout_data, anchor_set,
                           scene_positions, scene_extents, scene_rooms)

    traj_files = sorted(
        [f for f in traj_dir.iterdir()
         if f.suffix == ".json" and re.match(r"^day_\d+\.json$", f.name)],
        key=lambda f: int(re.search(r"(\d+)", f.stem).group(1))
    )

    output_dir = base / "relations"
    output_dir.mkdir(parents=True, exist_ok=True)

    files_generated = 0

    for traj_file in traj_files:
        try:
            with open(traj_file) as f:
                daily_traj = json.load(f)

            all_positions, all_meta = build_snapshot(
                movable_positions, movable_anchors, movable_rooms, movable_relations,
                anchor_set, scene_positions, scene_rooms,
            )

            new_daily = []
            action_idx = 0

            for event in daily_traj:
                new_event = {
                    "event": event.get("event", ""),
                    "time": event.get("time", ""),
                    "actions": [],
                }

                for action in event.get("actions", []):
                    obj_name = action.get("object")
                    cur_anchor = action.get("current_location")
                    tgt_anchor = action.get("target_location")
                    rel_type = action.get("relation", "on")
                    cur_room = action.get("current_room", "")
                    tgt_room = action.get("target_room", "")

                    raw_cur_room = cur_room or movable_rooms.get(obj_name, "unknown")
                    raw_tgt_room = tgt_room or scene_rooms.get(tgt_anchor, "unknown")

                    new_action = {
                        "action_idx": action_idx,
                        "object": obj_name,
                        "object_category": extract_movable_category(obj_name) if obj_name else "",
                        "current_anchor": cur_anchor,
                        "current_anchor_category": extract_anchor_category(cur_anchor) if cur_anchor else "",
                        "target_anchor": tgt_anchor,
                        "target_anchor_category": extract_anchor_category(tgt_anchor) if tgt_anchor else "",
                        "relation": rel_type,
                        "current_room": normalize_room(raw_cur_room) if raw_cur_room != "unknown" else "unknown",
                        "target_room": normalize_room(raw_tgt_room) if raw_tgt_room != "unknown" else "unknown",
                    }

                    if cur_anchor and cur_anchor in scene_positions:
                        new_action["current_anchor_pos"] = scene_positions[cur_anchor]
                        new_action["current_relations"] = extract_relations(
                            cur_anchor, obj_name, all_positions, all_meta,
                            scene_positions, max_radius,
                        )

                    if obj_name and tgt_anchor and tgt_anchor in scene_positions:
                        old_anchor = movable_anchors.get(obj_name)
                        if old_anchor and old_anchor in anchor_to_objects:
                            anchor_to_objects[old_anchor].discard(obj_name)

                        movable_anchors[obj_name] = tgt_anchor
                        movable_relations[obj_name] = rel_type
                        anchor_to_objects[tgt_anchor].add(obj_name)
                        raw_tgt_room = tgt_room or scene_rooms.get(tgt_anchor, "unknown")
                        movable_rooms[obj_name] = normalize_room(raw_tgt_room) if raw_tgt_room != "unknown" else "unknown"

                        pos = resolve_movable_position(
                            obj_name, tgt_anchor, scene_positions, scene_extents,
                            anchor_to_objects[tgt_anchor], rel_type,
                        )
                        if pos is not None:
                            movable_positions[obj_name] = pos

                        all_positions, all_meta = build_snapshot(
                            movable_positions, movable_anchors, movable_rooms, movable_relations,
                            anchor_set, scene_positions, scene_rooms,
                        )

                        new_action["target_anchor_pos"] = scene_positions[tgt_anchor]
                        new_action["target_relations"] = extract_relations(
                            tgt_anchor, obj_name, all_positions, all_meta,
                            scene_positions, max_radius,
                        )

                    new_event["actions"].append(new_action)
                    action_idx += 1

                new_daily.append(new_event)

            out_path = output_dir / traj_file.name
            with open(out_path, "w") as f:
                json.dump(new_daily, f, indent=2)
            files_generated += 1

        except Exception as e:
            print(f"  ERROR {traj_file.name}: {e}")
            traceback.print_exc()

    return files_generated


def generate_graph_dataset(data_dir, max_nodes_list=None):
    if max_nodes_list is None:
        max_nodes_list = [15, 20, 25, 30]

    all_samples = []
    all_anchor_categories = set()
    all_movable_categories = set()
    all_rooms = set()
    all_relations_set = set()

    for pid_dir in sorted(data_dir.iterdir()):
        if not pid_dir.is_dir() or not re.match(r"^p\d+$", pid_dir.name):
            continue
        layouts_dir = pid_dir / "layouts"
        if not layouts_dir.exists():
            continue

        persona_vec = PERSONA_VECTOR_MAP.get(pid_dir.name)

        for lid_dir in sorted(layouts_dir.iterdir()):
            if not lid_dir.is_dir() or not re.match(r"^l\d+$", lid_dir.name):
                continue

            rel_dir = lid_dir / "relations"
            if not rel_dir.exists():
                continue

            weekday_offset = compute_start_weekday(pid_dir.name, lid_dir.name)

            init_file = lid_dir / "initial_positions.json"
            initial_positions = {}
            if init_file.exists():
                with open(init_file) as f:
                    ip_data = json.load(f)
                initial_positions = ip_data.get("initial_object_positions", ip_data)

            rel_files = sorted(
                [f for f in rel_dir.glob("day_*.json")],
                key=lambda f: int(re.search(r"(\d+)", f.stem).group(1))
                if re.search(r"(\d+)", f.stem) else 0
            )

            for rel_file in rel_files:
                with open(rel_file) as f:
                    daily = json.load(f)

                day_num = int(re.search(r"(\d+)", rel_file.stem).group(1)) \
                    if re.search(r"(\d+)", rel_file.stem) else 0

                dow = get_day_of_week(day_num, weekday_offset)
                is_weekend = 1 if dow in ("Saturday", "Sunday") else 0

                event_index_in_day = 0
                for event in daily:
                    for action in event.get("actions", []):
                        if not action.get("target_relations"):
                            continue

                        raw_tgt_room = action.get("target_room", "")
                        raw_src_room = action.get("current_room", "")
                        tgt_room = normalize_room(raw_tgt_room) if raw_tgt_room and raw_tgt_room != "unknown" else raw_tgt_room
                        src_room = normalize_room(raw_src_room) if raw_src_room and raw_src_room != "unknown" else raw_src_room

                        obj_cat = action.get("object_category", "")
                        tgt_anchor_cat = action.get("target_anchor_category", "")
                        src_anchor_cat = action.get("current_anchor_category", "")
                        rel = action.get("relation", "on")
                        time_str = event.get("time", "")

                        obj_name = action.get("object", "")
                        init_anchor = initial_positions.get(obj_name, {}).get("anchor_object", "")

                        neighbors = []
                        for nb in action["target_relations"]:
                            nb_room = normalize_room(nb["room"]) if nb.get("room") and nb["room"] != "unknown" else nb.get("room", "unknown")
                            entry = {
                                "name": nb["name"],
                                "category": nb["category"],
                                "type": nb["type"],
                                "distance": nb["distance"],
                                "distance_bin": nb["distance_bin"],
                                "room": nb_room,
                            }
                            if nb["type"] == "movable":
                                entry["anchor"] = nb.get("anchor", "")
                                entry["anchor_category"] = nb.get("anchor_category", "")
                                entry["relation"] = nb.get("relation", "on")
                            if nb["type"] == "anchor":
                                entry["anchor_category"] = nb.get("anchor_category", nb.get("category", ""))
                            neighbors.append(entry)

                            if nb["type"] == "anchor":
                                all_anchor_categories.add(nb["category"])
                            else:
                                all_movable_categories.add(nb["category"])
                                all_anchor_categories.add(nb.get("anchor_category", ""))
                            all_rooms.add(nb_room)

                        all_movable_categories.add(obj_cat)
                        all_anchor_categories.add(tgt_anchor_cat)
                        all_anchor_categories.add(src_anchor_cat)
                        all_rooms.add(tgt_room)
                        all_rooms.add(src_room)
                        all_relations_set.add(rel)

                        sample = {
                            "persona": pid_dir.name,
                            "persona_vector": persona_vec,
                            "layout": lid_dir.name,
                            "day": day_num,
                            "day_of_week": dow,
                            "is_weekend": is_weekend,
                            "time": time_str,
                            "time_hour": parse_time_hour(time_str),
                            "event_index": event_index_in_day,
                            "action_idx": action.get("action_idx", 0),
                            "event": event.get("event", ""),
                            "object": obj_name,
                            "object_category": obj_cat,
                            "source_room": src_room,
                            "source_anchor": action.get("current_anchor", ""),
                            "source_anchor_category": src_anchor_cat,
                            "target_room": tgt_room,
                            "target_anchor": action.get("target_anchor", ""),
                            "target_anchor_category": tgt_anchor_cat,
                            "relation": rel,
                            "is_cross_room": 1 if (src_room and tgt_room and src_room != "unknown" and tgt_room != "unknown" and src_room != tgt_room) else 0,
                            "is_return_to_init": 1 if (action.get("target_anchor", "") == init_anchor and init_anchor) else 0,
                            "neighbors": neighbors,
                        }
                        all_samples.append(sample)
                    event_index_in_day += 1

    print(f"Total training samples: {len(all_samples)}")

    graph_dir = data_dir / "graph_data"
    graph_dir.mkdir(parents=True, exist_ok=True)

    with open(graph_dir / "all_samples.json", "w") as f:
        json.dump(all_samples, f)
    print(f"Saved: {graph_dir / 'all_samples.json'}")

    clean = lambda s: sorted(s - {"", "unknown", None})

    vocab = {
        "movable_categories": clean(all_movable_categories),
        "anchor_categories": clean(all_anchor_categories),
        "rooms": clean(all_rooms),
        "relations": sorted(all_relations_set - {""}),
        "distance_bins": DISTANCE_BINS,
        "personas": sorted(
            set(s["persona"] for s in all_samples),
            key=lambda x: int(re.search(r"\d+", x).group())
        ),
        "layouts": sorted(
            set(s["layout"] for s in all_samples),
            key=lambda x: int(re.search(r"\d+", x).group())
        ),
        "persona_vectors": PERSONA_VECTOR_MAP,
    }
    with open(graph_dir / "vocab.json", "w") as f:
        json.dump(vocab, f, indent=2)
    print(f"Saved vocab: {len(vocab['movable_categories'])} movable cats, "
          f"{len(vocab['anchor_categories'])} anchor cats, "
          f"{len(vocab['rooms'])} rooms, "
          f"{len(vocab['relations'])} relations")

    for max_n in max_nodes_list:
        subset = []
        for s in all_samples:
            ns = s.copy()
            ns["neighbors"] = s["neighbors"][:max_n]
            subset.append(ns)
        path = graph_dir / f"samples_top{max_n}.json"
        with open(path, "w") as f:
            json.dump(subset, f)
        print(f"Saved: {path}")

    stats = defaultdict(lambda: defaultdict(int))
    for s in all_samples:
        stats[s["persona"]][s["layout"]] += 1
    with open(graph_dir / "sample_stats.json", "w") as f:
        json.dump({p: dict(l) for p, l in stats.items()}, f, indent=2)

    return len(all_samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="output")
    parser.add_argument("--scene_info_dir", type=str, default="output/scene_info")
    parser.add_argument("--max_radius", type=float, default=4.0)
    parser.add_argument("--skip_graph", action="store_true")
    parser.add_argument("--personas", type=str, default=None)
    parser.add_argument("--layouts", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    scene_info_dir = Path(args.scene_info_dir).resolve()

    filter_personas = set(args.personas.split(",")) if args.personas else None
    filter_layouts = set(args.layouts.split(",")) if args.layouts else None

    print("=" * 60)
    print("PerSim Relation Extraction")
    print("=" * 60)
    print(f"Data dir:       {data_dir}")
    print(f"Scene info dir: {scene_info_dir}")
    print(f"Max radius:     {args.max_radius}m")
    print(f"Distance bins:  {DISTANCE_BINS}")
    print("=" * 60)

    scene_cache = {}
    total = 0

    persona_dirs = sorted([d for d in data_dir.iterdir()
                           if d.is_dir() and re.match(r"^p\d+$", d.name)])

    for persona_dir in persona_dirs:
        if filter_personas and persona_dir.name not in filter_personas:
            continue

        layouts_base = persona_dir / "layouts"
        if not layouts_base.exists():
            print(f"SKIP {persona_dir.name}: no layouts/ directory")
            continue

        layout_dirs = sorted([d for d in layouts_base.iterdir()
                              if d.is_dir() and re.match(r"^l\d+$", d.name)])

        for layout_dir in layout_dirs:
            lid = layout_dir.name
            if filter_layouts and lid not in filter_layouts:
                continue

            scene_name = LAYOUT_MAP.get(lid)
            if not scene_name:
                print(f"  SKIP {persona_dir.name}/{lid}: unknown layout")
                continue

            print(f"\n{persona_dir.name}/{lid} -> {scene_name}")

            if scene_name not in scene_cache:
                try:
                    positions, extents, rooms = load_scene_data(scene_info_dir, scene_name)
                    scene_cache[scene_name] = (positions, extents, rooms)
                    print(f"  Loaded scene: {len(positions)} objects")
                except FileNotFoundError as e:
                    print(f"  SKIP: {e}")
                    continue

            positions, extents, rooms = scene_cache[scene_name]

            n = process_combo(
                persona_dir, lid, scene_name,
                positions, extents, rooms, args.max_radius,
            )
            total += n
            print(f"  -> {n} relation files")

    print(f"\n{'=' * 60}")
    print(f"Total: {total} relation files")
    print(f"{'=' * 60}")

    if not args.skip_graph and total > 0:
        print("\nBuilding graph dataset...")
        n = generate_graph_dataset(data_dir)
        print(f"Graph dataset: {n} samples")


if __name__ == "__main__":
    main()
