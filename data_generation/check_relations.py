import os
import json
import re
from pathlib import Path
from collections import defaultdict
import argparse


LAYOUT_MAP = {
    "l1": "Rs_int",
    "l2": "Ihlen_1_int",
    "l3": "Merom_1_int",
    "l4": "Wainscott_0_int",
    "l5": "house_single_floor",
}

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

AMT_ITEMS = {
    "cell_phone", "mug", "plate", "key", "backpack",
    "charger", "laptop", "rag", "wallet", "blanket",
    "pillow", "toothbrush", "bottle_of_water", "notebook", "bottle_of_dish_soap",
}

HIGH_C = {"p5", "p6", "p7", "p8", "p13", "p14", "p15", "p16"}
LOW_C  = {"p1", "p2", "p3", "p4", "p9", "p10", "p11", "p12"}
HIGH_E = {"p3", "p4", "p7", "p8", "p11", "p12", "p15", "p16"}
LOW_E  = {"p1", "p2", "p5", "p6", "p9", "p10", "p13", "p14"}
HIGH_O = {"p9", "p10", "p11", "p12", "p13", "p14", "p15", "p16"}
LOW_O  = {"p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"}
HIGH_N = {"p1", "p4", "p6", "p7", "p10", "p11", "p13", "p16"}
LOW_N  = {"p2", "p3", "p5", "p8", "p9", "p12", "p14", "p15"}

EXPECTED_PERSONAS = [f"p{i}" for i in range(1, 17)]
EXPECTED_LAYOUTS = [f"l{i}" for i in range(1, 6)]
EXPECTED_DAYS = 14


def check_scene_info(scene_info_dir):
    print("=" * 70)
    print("1. SCENE INFO CHECK")
    print("=" * 70)

    results = {}
    issues = []

    for layout_id, scene_name in LAYOUT_MAP.items():
        pos_path = scene_info_dir / f"{scene_name}_pos_info.json"
        entry = {"scene": scene_name, "layout_id": layout_id}

        if not pos_path.exists():
            entry["status"] = "MISSING"
            issues.append(f"[CRITICAL] {scene_name}: {pos_path.name} not found")
            results[layout_id] = entry
            continue

        with open(pos_path) as f:
            pos_data = json.load(f)

        n_total = len(pos_data)
        has_aabb = sum(1 for d in pos_data.values()
                       if d.get("aabb_extent") and d["aabb_extent"] != [0, 0, 0])
        has_rooms = sum(1 for d in pos_data.values() if d.get("rooms"))
        null_pos = sum(1 for d in pos_data.values()
                       if d.get("position") is None or d["position"] == [0, 0, 0])

        entry.update({
            "status": "OK",
            "total_objects": n_total,
            "has_aabb": has_aabb,
            "has_rooms": has_rooms,
            "null_positions": null_pos,
        })

        if null_pos > 0:
            issues.append(f"{scene_name}: {null_pos} objects with null/zero positions")
        if has_aabb < n_total * 0.5:
            issues.append(f"{scene_name}: only {has_aabb}/{n_total} have aabb_extent")

        results[layout_id] = entry

    for lid in sorted(results):
        e = results[lid]
        if e["status"] != "OK":
            print(f"  [{lid}] {e['scene']}: {e['status']}")
        else:
            print(f"  [{lid}] {e['scene']}: {e['total_objects']} obj, "
                  f"{e['has_aabb']} w/aabb, {e['has_rooms']} w/rooms, "
                  f"{e['null_positions']} null_pos")

    ok = sum(1 for r in results.values() if r.get("status") == "OK")
    print(f"\n  Result: {ok}/{len(LAYOUT_MAP)} scenes OK")
    for iss in issues:
        print(f"    ! {iss}")

    return results, issues


def check_relation_files(data_dir):
    print("\n" + "=" * 70)
    print("2. RELATION FILES CHECK")
    print("=" * 70)

    grid = {}
    issues = []
    sample_details = []

    for pid in EXPECTED_PERSONAS:
        for lid in EXPECTED_LAYOUTS:
            key = f"{pid}_{lid}"
            rel_dir = data_dir / pid / "layouts" / lid / "relations"

            if not rel_dir.exists():
                grid[key] = {"files": 0, "has_eod": False}
                continue

            rel_files = [f for f in rel_dir.glob("*.json")
                         if f.name != "end_of_day_positions.json"]
            eod = rel_dir / "end_of_day_positions.json"

            grid[key] = {
                "files": len(rel_files),
                "has_eod": eod.exists(),
            }

            if len(rel_files) == 0:
                issues.append(f"{key}: relation dir exists but 0 files")
                continue

            if len(rel_files) != EXPECTED_DAYS:
                issues.append(f"{key}: {len(rel_files)} files (expected {EXPECTED_DAYS})")

            sample_file = sorted(rel_files)[0]
            try:
                with open(sample_file) as f:
                    sample = json.load(f)

                n_events = len(sample)
                n_actions = sum(len(e.get("actions", [])) for e in sample)
                n_with_tgt = 0
                n_with_cur = 0
                has_bin = False
                has_type = False
                has_anchor_cat = False
                has_nb_relation = False
                neighbor_counts = []
                cats = set()
                rooms = set()

                for event in sample:
                    for action in event.get("actions", []):
                        tr = action.get("target_relations", [])
                        cr = action.get("current_relations", [])
                        if tr:
                            n_with_tgt += 1
                            neighbor_counts.append(len(tr))
                            for nb in tr:
                                if "distance_bin" in nb:
                                    has_bin = True
                                if "type" in nb:
                                    has_type = True
                                if "anchor_category" in nb:
                                    has_anchor_cat = True
                                if nb.get("type") == "movable" and "relation" in nb:
                                    has_nb_relation = True
                                cats.add(nb.get("category", ""))
                                rooms.add(nb.get("room", ""))
                        if cr:
                            n_with_cur += 1

                detail = {
                    "key": key,
                    "events": n_events,
                    "actions": n_actions,
                    "w_tgt": n_with_tgt,
                    "w_cur": n_with_cur,
                    "has_bin": has_bin,
                    "has_type": has_type,
                    "has_anchor_cat": has_anchor_cat,
                    "has_nb_rel": has_nb_relation,
                    "avg_nb": round(sum(neighbor_counts) / max(len(neighbor_counts), 1), 1),
                    "max_nb": max(neighbor_counts) if neighbor_counts else 0,
                    "cats": len(cats - {"", "unknown"}),
                    "rooms": len(rooms - {"", "unknown"}),
                }
                sample_details.append(detail)

                if n_with_tgt == 0:
                    issues.append(f"{key}: 0 actions with target_relations")
                if not has_bin:
                    issues.append(f"{key}: missing distance_bin")
                if not has_type:
                    issues.append(f"{key}: missing neighbor type field")
                if not has_anchor_cat:
                    issues.append(f"{key}: missing anchor_category in neighbors")

            except Exception as e:
                issues.append(f"{key}: read error: {e}")

    print("\n  Coverage grid (relation files per combo):")
    header = "        " + "  ".join(f"{lid:>5}" for lid in EXPECTED_LAYOUTS)
    print(header)
    for pid in EXPECTED_PERSONAS:
        row = f"  {pid:>4}  "
        for lid in EXPECTED_LAYOUTS:
            n = grid.get(f"{pid}_{lid}", {}).get("files", 0)
            if n == EXPECTED_DAYS:
                row += f"  {n:>3} +"
            elif n > 0:
                row += f"  {n:>3} !"
            else:
                row += "    - "
        print(row)

    total_expected = len(EXPECTED_PERSONAS) * len(EXPECTED_LAYOUTS) * EXPECTED_DAYS
    total_actual = sum(g.get("files", 0) for g in grid.values())
    combos_ok = sum(1 for g in grid.values() if g.get("files") == EXPECTED_DAYS)
    combos_total = len(EXPECTED_PERSONAS) * len(EXPECTED_LAYOUTS)

    print(f"\n  Combos complete: {combos_ok}/{combos_total}")
    print(f"  Total relation files: {total_actual}/{total_expected}")

    if sample_details:
        print(f"\n  Sample structure (first day per combo, first 12 shown):")
        print(f"  {'combo':<8} {'ev':>3} {'act':>4} {'tgt':>4} {'avg_nb':>6} {'max_nb':>6} {'cats':>4} {'rm':>3} {'bin':>3} {'typ':>3} {'anc':>3} {'nrl':>3}")
        for d in sample_details[:12]:
            print(f"  {d['key']:<8} {d['events']:>3} {d['actions']:>4} {d['w_tgt']:>4} "
                  f"{d['avg_nb']:>6} {d['max_nb']:>6} {d['cats']:>4} {d['rooms']:>3} "
                  f"{'  +' if d['has_bin'] else '  -':>3} {'  +' if d['has_type'] else '  -':>3} "
                  f"{'  +' if d['has_anchor_cat'] else '  -':>3} {'  +' if d['has_nb_rel'] else '  -':>3}")
        if len(sample_details) > 12:
            print(f"  ... +{len(sample_details)-12} more")

    print(f"\n  Issues: {len(issues)}")
    for iss in issues[:20]:
        print(f"    ! {iss}")
    if len(issues) > 20:
        print(f"    ... +{len(issues)-20} more")

    return grid, sample_details, issues


def check_graph_dataset(data_dir):
    print("\n" + "=" * 70)
    print("3. GRAPH DATASET CHECK")
    print("=" * 70)

    graph_dir = data_dir / "graph_data"
    issues = []
    results = {}

    if not graph_dir.exists():
        print("  graph_data/ not found (run without --skip_graph)")
        return {}, ["graph_data/ missing"]

    all_path = graph_dir / "all_samples.json"
    if not all_path.exists():
        issues.append("all_samples.json missing")
        print(f"  ! all_samples.json missing")
        return results, issues

    with open(all_path) as f:
        samples = json.load(f)

    results["total_samples"] = len(samples)

    per_p = defaultdict(int)
    per_l = defaultdict(int)
    per_room = defaultdict(int)
    per_cat = defaultdict(int)
    per_rel = defaultdict(int)
    nb_counts = []

    has_persona_vec = False
    has_source_room = False
    has_time_hour = False
    has_day_of_week = False
    has_is_cross_room = False
    has_is_return = False

    for s in samples:
        per_p[s["persona"]] += 1
        per_l[s["layout"]] += 1
        per_room[s.get("target_room", "?")] += 1
        per_cat[s.get("object_category", "?")] += 1
        per_rel[s.get("relation", "?")] += 1
        nb_counts.append(len(s.get("neighbors", [])))
        if s.get("persona_vector"):
            has_persona_vec = True
        if s.get("source_room"):
            has_source_room = True
        if s.get("time_hour") is not None and s["time_hour"] != -1:
            has_time_hour = True
        if s.get("day_of_week"):
            has_day_of_week = True
        if "is_cross_room" in s:
            has_is_cross_room = True
        if "is_return_to_init" in s:
            has_is_return = True

    print(f"  Total samples: {len(samples)}")
    print(f"  Categories: {len(per_cat)}")
    print(f"  Rooms: {len(per_room)}")
    print(f"  Avg neighbors: {sum(nb_counts)/max(len(nb_counts),1):.1f}")
    print(f"  Relations: {dict(per_rel)}")

    print(f"\n  Field coverage:")
    print(f"    persona_vector:   {'YES' if has_persona_vec else 'NO'}")
    print(f"    source_room:      {'YES' if has_source_room else 'NO'}")
    print(f"    time_hour:        {'YES' if has_time_hour else 'NO'}")
    print(f"    day_of_week:      {'YES' if has_day_of_week else 'NO'}")
    print(f"    is_cross_room:    {'YES' if has_is_cross_room else 'NO'}")
    print(f"    is_return_to_init:{'YES' if has_is_return else 'NO'}")

    if not has_persona_vec:
        issues.append("MISSING: persona_vector field")
    if not has_source_room:
        issues.append("MISSING: source_room field")
    if not has_time_hour:
        issues.append("MISSING: time_hour field")

    print(f"\n  Per-persona:")
    for p in sorted(per_p):
        print(f"    {p}: {per_p[p]}")

    print(f"\n  Per-layout:")
    for l in sorted(per_l):
        print(f"    {l}: {per_l[l]}")

    top_cats = sorted(per_cat.items(), key=lambda x: -x[1])[:10]
    print(f"\n  Top 10 categories: {top_cats}")

    vocab_path = graph_dir / "vocab.json"
    if vocab_path.exists():
        with open(vocab_path) as f:
            vocab = json.load(f)
        print(f"\n  Vocab:")
        print(f"    movable_categories: {len(vocab.get('movable_categories', vocab.get('categories', [])))}")
        print(f"    anchor_categories:  {len(vocab.get('anchor_categories', []))}")
        print(f"    rooms:              {len(vocab.get('rooms', []))}")
        print(f"    relations:          {len(vocab.get('relations', []))}")
        print(f"    personas:           {len(vocab.get('personas', []))}")
        print(f"    layouts:            {len(vocab.get('layouts', []))}")
        print(f"    persona_vectors:    {'YES' if vocab.get('persona_vectors') else 'NO'}")
        if not vocab.get("anchor_categories"):
            issues.append("vocab missing anchor_categories")
        if not vocab.get("relations"):
            issues.append("vocab missing relations")
        if not vocab.get("persona_vectors"):
            issues.append("vocab missing persona_vectors")
    else:
        issues.append("vocab.json missing")

    for n in [15, 20, 25, 30]:
        p = graph_dir / f"samples_top{n}.json"
        if p.exists():
            sz = p.stat().st_size / 1024 / 1024
            print(f"  samples_top{n}.json: {sz:.1f}MB")
        else:
            issues.append(f"samples_top{n}.json missing")

    if min(per_p.values()) < 50:
        issues.append(f"Low sample count: min persona has {min(per_p.values())}")

    unnormalized = [r for r in per_room if re.search(r"_\d+$", r) and r not in {"", "unknown"}]
    if unnormalized:
        issues.append(f"Unnormalized rooms found: {unnormalized[:5]}")
        print(f"\n  WARNING: {len(unnormalized)} unnormalized room names (e.g. {unnormalized[:3]})")
    else:
        print(f"\n  Room normalization: OK (all rooms normalized)")

    expected_rooms = {"kitchen", "living_room", "bedroom", "bathroom", "dining_room", "entryway", "corridor", "utility", "other"}
    actual_rooms = set(per_room.keys()) - {"", "unknown"}
    extra = actual_rooms - expected_rooms
    if extra:
        print(f"  Extra room types: {extra}")

    amt_samples = sum(1 for s in samples if s.get("object_category", "") in AMT_ITEMS)
    print(f"\n  AMT items in graph samples: {amt_samples}/{len(samples)} ({amt_samples/len(samples)*100:.1f}%)" if samples else "")

    print(f"\n  Issues: {len(issues)}")
    for iss in issues:
        print(f"    ! {iss}")

    results.update({
        "per_persona": dict(per_p),
        "per_layout": dict(per_l),
        "categories": len(per_cat),
        "rooms": len(per_room),
        "avg_neighbors": round(sum(nb_counts)/max(len(nb_counts),1), 1),
    })

    return results, issues


def check_integrity(data_dir, scene_info_dir):
    print("\n" + "=" * 70)
    print("4. CROSS-CHECK: LAYOUT ANCHORS vs SCENE_INFO")
    print("=" * 70)

    issues = []
    checked = 0

    for pid in EXPECTED_PERSONAS:
        for lid in EXPECTED_LAYOUTS:
            base = data_dir / pid / "layouts" / lid
            layout_file = base / "household_layout.json"
            scene_name = LAYOUT_MAP.get(lid)
            pos_file = scene_info_dir / f"{scene_name}_pos_info.json"

            if not layout_file.exists() or not pos_file.exists():
                continue

            with open(layout_file) as f:
                layout = json.load(f)
            with open(pos_file) as f:
                pos_data = json.load(f)

            pos_names = set(pos_data.keys())
            anchors = set()
            for room_info in layout.values():
                for a in room_info.get("unmovable_objects", []):
                    anchors.add(a)

            missing = anchors - pos_names
            if missing:
                issues.append(f"{pid}/{lid}: {len(missing)} anchors not in scene_info ({list(missing)[:3]}...)")

            checked += 1

    print(f"  Checked: {checked} combos")
    print(f"  Issues: {len(issues)}")
    for iss in issues[:15]:
        print(f"    ! {iss}")
    if len(issues) > 15:
        print(f"    ... +{len(issues)-15} more")

    return issues


def paper_analysis(data_dir):
    print("\n" + "=" * 70)
    print("5. PAPER-LEVEL ANALYSIS")
    print("=" * 70)

    graph_dir = data_dir / "graph_data"
    all_path = graph_dir / "all_samples.json"
    if not all_path.exists():
        print("  all_samples.json not found, skipping")
        return {}

    with open(all_path) as f:
        samples = json.load(f)

    report = {}

    print(f"\n--- 5.1 Room Transition Matrix (High-C vs Low-C) ---")
    hc_trans = defaultdict(lambda: defaultdict(int))
    lc_trans = defaultdict(lambda: defaultdict(int))
    hc_same = 0
    hc_total = 0
    lc_same = 0
    lc_total = 0
    for s in samples:
        src = s.get("source_room", "")
        tgt = s.get("target_room", "")
        if not src or not tgt or src == "unknown" or tgt == "unknown":
            continue
        pid = s["persona"]
        if pid in HIGH_C:
            hc_trans[src][tgt] += 1
            hc_total += 1
            if src == tgt:
                hc_same += 1
        else:
            lc_trans[src][tgt] += 1
            lc_total += 1
            if src == tgt:
                lc_same += 1

    if hc_total and lc_total:
        hc_same_pct = hc_same / hc_total * 100
        lc_same_pct = lc_same / lc_total * 100
        print(f"  High-C same-room rate: {hc_same_pct:.1f}% ({hc_same}/{hc_total})")
        print(f"  Low-C  same-room rate: {lc_same_pct:.1f}% ({lc_same}/{lc_total})")
        print(f"  Delta: {hc_same_pct - lc_same_pct:+.1f}pp (expect High-C > Low-C)")
        report["same_room_rate"] = {"high_c": round(hc_same_pct, 1), "low_c": round(lc_same_pct, 1)}

    all_rooms_sorted = sorted(set(
        list(hc_trans.keys()) + list(lc_trans.keys()) +
        [r for d in hc_trans.values() for r in d] +
        [r for d in lc_trans.values() for r in d]
    ))
    if all_rooms_sorted:
        print(f"\n  High-C transition matrix (top rooms):")
        top_rooms = all_rooms_sorted[:7]
        header = "          " + "".join(f"{r[:8]:>9}" for r in top_rooms)
        print(header)
        for src in top_rooms:
            row = f"  {src[:8]:>8}"
            for tgt in top_rooms:
                v = hc_trans[src][tgt]
                row += f"{v:>9}" if v > 0 else "        ."
            print(row)

    print(f"\n--- 5.2 Placement Relation by Conscientiousness ---")
    hc_rels = defaultdict(int)
    lc_rels = defaultdict(int)
    for s in samples:
        pid = s["persona"]
        rel = s.get("relation", "?")
        if pid in HIGH_C:
            hc_rels[rel] += 1
        else:
            lc_rels[rel] += 1
    hc_sum = sum(hc_rels.values())
    lc_sum = sum(lc_rels.values())
    if hc_sum and lc_sum:
        print(f"  {'Relation':<12} {'High-C':>10} {'%':>7} {'Low-C':>10} {'%':>7}")
        for rel in sorted(set(list(hc_rels.keys()) + list(lc_rels.keys()))):
            hv = hc_rels[rel]
            lv = lc_rels[rel]
            print(f"  {rel:<12} {hv:>10} {hv/hc_sum*100:>6.1f}% {lv:>10} {lv/lc_sum*100:>6.1f}%")
        report["relation_by_c"] = {
            "high_c_in_pct": round(hc_rels.get("in", 0) / hc_sum * 100, 1),
            "low_c_in_pct": round(lc_rels.get("in", 0) / lc_sum * 100, 1),
        }

    print(f"\n--- 5.3 Return-to-Initial-Position Rate ---")
    persona_return = defaultdict(lambda: {"returns": 0, "total": 0})
    for s in samples:
        pid = s["persona"]
        persona_return[pid]["total"] += 1
        if s.get("is_return_to_init", 0):
            persona_return[pid]["returns"] += 1
    hc_ret = sum(persona_return[p]["returns"] for p in HIGH_C if persona_return[p]["total"])
    hc_tot = sum(persona_return[p]["total"] for p in HIGH_C if persona_return[p]["total"])
    lc_ret = sum(persona_return[p]["returns"] for p in LOW_C if persona_return[p]["total"])
    lc_tot = sum(persona_return[p]["total"] for p in LOW_C if persona_return[p]["total"])
    if hc_tot and lc_tot:
        print(f"  High-C return rate: {hc_ret/hc_tot*100:.1f}% ({hc_ret}/{hc_tot})")
        print(f"  Low-C  return rate: {lc_ret/lc_tot*100:.1f}% ({lc_ret}/{lc_tot})")
        report["return_rate"] = {"high_c": round(hc_ret/hc_tot*100, 1), "low_c": round(lc_ret/lc_tot*100, 1)}

    print(f"\n--- 5.4 Cross-Room Move Rate by Extraversion ---")
    he_cross = 0
    he_total = 0
    le_cross = 0
    le_total = 0
    for s in samples:
        pid = s["persona"]
        if pid in HIGH_E:
            he_total += 1
            if s.get("is_cross_room", 0):
                he_cross += 1
        else:
            le_total += 1
            if s.get("is_cross_room", 0):
                le_cross += 1
    if he_total and le_total:
        print(f"  High-E cross-room: {he_cross/he_total*100:.1f}% ({he_cross}/{he_total})")
        print(f"  Low-E  cross-room: {le_cross/le_total*100:.1f}% ({le_cross}/{le_total})")
        report["cross_room_by_e"] = {"high_e": round(he_cross/he_total*100, 1), "low_e": round(le_cross/le_total*100, 1)}

    print(f"\n--- 5.5 Object Category Diversity by Openness ---")
    ho_cats = defaultdict(set)
    lo_cats = defaultdict(set)
    for s in samples:
        pid = s["persona"]
        cat = s.get("object_category", "")
        if not cat:
            continue
        if pid in HIGH_O:
            ho_cats[pid].add(cat)
        else:
            lo_cats[pid].add(cat)
    if ho_cats and lo_cats:
        ho_avg = sum(len(v) for v in ho_cats.values()) / len(ho_cats)
        lo_avg = sum(len(v) for v in lo_cats.values()) / len(lo_cats)
        print(f"  High-O unique categories per persona: {ho_avg:.1f}")
        print(f"  Low-O  unique categories per persona: {lo_avg:.1f}")
        report["diversity_by_o"] = {"high_o": round(ho_avg, 1), "low_o": round(lo_avg, 1)}

    print(f"\n--- 5.6 Movable Co-occurrence Matrix (top 15) ---")
    cooccur = defaultdict(lambda: defaultdict(int))
    for s in samples:
        obj_cat = s.get("object_category", "")
        if not obj_cat:
            continue
        movable_nbs = [nb["category"] for nb in s.get("neighbors", []) if nb.get("type") == "movable"]
        for nb_cat in movable_nbs:
            if nb_cat and nb_cat != obj_cat:
                pair = tuple(sorted([obj_cat, nb_cat]))
                cooccur[pair[0]][pair[1]] += 1

    flat_pairs = []
    for a, inner in cooccur.items():
        for b, cnt in inner.items():
            flat_pairs.append((a, b, cnt))
    flat_pairs.sort(key=lambda x: -x[2])

    if flat_pairs:
        print(f"  Top 20 co-occurring movable pairs:")
        print(f"  {'Item A':<25} {'Item B':<25} {'Count':>7}")
        for a, b, c in flat_pairs[:20]:
            print(f"  {a:<25} {b:<25} {c:>7}")

    print(f"\n--- 5.7 AMT Items Room Distribution by Persona Group ---")
    amt_room_by_trait = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for s in samples:
        cat = s.get("object_category", "")
        if cat not in AMT_ITEMS:
            continue
        tgt = s.get("target_room", "")
        if not tgt or tgt == "unknown":
            continue
        pid = s["persona"]
        c_level = "high_c" if pid in HIGH_C else "low_c"
        amt_room_by_trait[cat][c_level][tgt] += 1

    for item in sorted(amt_room_by_trait.keys()):
        print(f"\n  {item}:")
        for level in ["high_c", "low_c"]:
            rooms = amt_room_by_trait[item][level]
            total = sum(rooms.values())
            if total == 0:
                continue
            top3 = sorted(rooms.items(), key=lambda x: -x[1])[:3]
            room_str = ", ".join(f"{r}({c/total*100:.0f}%)" for r, c in top3)
            print(f"    {level}: {room_str}  (n={total})")

    print(f"\n--- 5.8 Hourly Activity Distribution ---")
    hourly = defaultdict(int)
    hourly_weekend = defaultdict(int)
    hourly_weekday = defaultdict(int)
    for s in samples:
        h = s.get("time_hour", -1)
        if h < 0:
            continue
        hourly[h] += 1
        if s.get("is_weekend", 0):
            hourly_weekend[h] += 1
        else:
            hourly_weekday[h] += 1

    if hourly:
        print(f"  {'Hour':>4} {'Total':>7} {'Weekday':>8} {'Weekend':>8}")
        for h in range(24):
            t = hourly.get(h, 0)
            wd = hourly_weekday.get(h, 0)
            we = hourly_weekend.get(h, 0)
            if t > 0:
                bar = "#" * max(1, t // max(1, max(hourly.values()) // 40))
                print(f"  {h:>4} {t:>7} {wd:>8} {we:>8}  {bar}")

    print(f"\n--- 5.9 Per-Persona Summary ---")
    print(f"  {'Pid':>4} {'Samples':>8} {'XRoom%':>7} {'Return%':>8} {'InRel%':>7} {'Cats':>5}")
    for pid in sorted(per_p for per_p in EXPECTED_PERSONAS):
        p_samples = [s for s in samples if s["persona"] == pid]
        if not p_samples:
            continue
        n = len(p_samples)
        xr = sum(1 for s in p_samples if s.get("is_cross_room", 0))
        ret = sum(1 for s in p_samples if s.get("is_return_to_init", 0))
        in_rel = sum(1 for s in p_samples if s.get("relation") == "in")
        cats = len(set(s.get("object_category", "") for s in p_samples))
        print(f"  {pid:>4} {n:>8} {xr/n*100:>6.1f}% {ret/n*100:>7.1f}% {in_rel/n*100:>6.1f}% {cats:>5}")

    report_path = data_dir / "graph_data" / "paper_analysis.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Analysis saved: {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="output")
    parser.add_argument("--scene_info_dir", type=str, default="output/scene_info")
    parser.add_argument("--skip_paper", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    scene_info_dir = Path(args.scene_info_dir).resolve()

    print("=" * 70)
    print("PERSIM PIPELINE DIAGNOSTIC REPORT")
    print("=" * 70)
    print(f"Data dir:       {data_dir}")
    print(f"Scene info dir: {scene_info_dir}")
    print(f"Expected:       {len(EXPECTED_PERSONAS)} personas x "
          f"{len(EXPECTED_LAYOUTS)} layouts x {EXPECTED_DAYS} days")
    print()

    all_issues = []

    s_res, s_iss = check_scene_info(scene_info_dir)
    all_issues.extend(s_iss)

    g_grid, g_samples, g_iss = check_relation_files(data_dir)
    all_issues.extend(g_iss)

    gr_res, gr_iss = check_graph_dataset(data_dir)
    all_issues.extend(gr_iss)

    int_iss = check_integrity(data_dir, scene_info_dir)
    all_issues.extend(int_iss)

    if not args.skip_paper:
        paper_report = paper_analysis(data_dir)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    scenes_ok = sum(1 for r in s_res.values() if r.get("status") == "OK")
    total_files = sum(g.get("files", 0) for g in g_grid.values())
    total_expected = len(EXPECTED_PERSONAS) * len(EXPECTED_LAYOUTS) * EXPECTED_DAYS
    combos_ok = sum(1 for g in g_grid.values() if g.get("files") == EXPECTED_DAYS)

    print(f"  Scenes:    {scenes_ok}/{len(LAYOUT_MAP)}")
    print(f"  Relations: {total_files}/{total_expected} files "
          f"({combos_ok}/{len(EXPECTED_PERSONAS)*len(EXPECTED_LAYOUTS)} combos)")
    if gr_res.get("total_samples"):
        print(f"  Graph:     {gr_res['total_samples']} samples")
    print(f"  Issues:    {len(all_issues)} total")

    critical = [i for i in all_issues if "CRITICAL" in i or "MISSING" in i]
    if not all_issues:
        print("\n  +++ ALL CHECKS PASSED +++")
    elif not critical:
        print(f"\n  OK with {len(all_issues)} warnings")
    else:
        print(f"\n  !!! {len(critical)} CRITICAL, {len(all_issues)-len(critical)} warnings")

    report = {
        "scene_info": s_res,
        "relation_grid": g_grid,
        "relation_samples": g_samples,
        "graph_dataset": gr_res,
        "all_issues": all_issues,
        "summary": {
            "scenes_ok": scenes_ok,
            "relation_files": total_files,
            "relation_expected": total_expected,
            "combos_ok": combos_ok,
            "graph_samples": gr_res.get("total_samples", 0),
            "total_issues": len(all_issues),
        },
    }

    report_path = data_dir / "pipeline_diagnostic_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report saved: {report_path}")


if __name__ == "__main__":
    main()
