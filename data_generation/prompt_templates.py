def get_bigfive_persona_prompt():
    return """
You are an AI system tasked with generating realistic and psychologically coherent personality profiles based on a given Big Five personality trait profile.
Your goal is to construct a personality-informed behavioral model that explains how the resident interacts with objects in their home over time.

---
Now consider the following **Big Five trait profile** of the resident:

- **Openness**: {openness}
- **Conscientiousness**: {conscientiousness}
- **Extraversion**: {extraversion}
- **Agreeableness**: {agreeableness}
- **Neuroticism**: {neuroticism}

Each score ranges from 0 (very low) to 1 (very high).
Use **all five traits in combination**, not in isolation. Allow dominant traits to shape overarching lifestyle and routines, and let weaker traits influence edge-case object use or avoidance patterns. Avoid overly simplistic labels; integrate nuanced expressions of each trait.

---
## Task:

Generate a psychologically coherent personality and lifestyle profile for the resident, focused on **household behavior and object interaction patterns**.

Your output must include:

### 1. persona
A natural-language paragraph (150–250 words) that captures:
- The resident's overall personality as it manifests IN THE HOME
- How they organize, use, and relocate household objects
- Their daily rhythm (morning routine, work/leisure balance, evening habits)
- How mood and energy fluctuate and affect tidiness and object handling
- Whether they prefer to stay in one area or move around the home throughout the day

### 2. behavioral_rules
A structured set of **8–10 rules** organized into four categories. Use imperative phrasing.

**organization** (2–3 rules): How they handle tidiness, where they put things after use, whether objects return to original locations.

**spatial** (2 rules): Whether they tend to do activities in one spot or spread across multiple areas, how they handle eating (at a table vs. wherever they happen to be), whether they bring work into leisure spaces.

**temporal** (2 rules): Morning vs evening activity levels, weekday vs weekend patterns, meal timing and regularity.

**comfort_leisure** (2–3 rules): What objects they use for relaxation, how they set up leisure spaces, comfort-seeking behaviors.

---
## Output format:

json
{{
  "persona": "...",
  "behavioral_rules": {{
    "organization": ["...", "..."],
    "spatial": ["...", "..."],
    "temporal": ["...", "..."],
    "comfort_leisure": ["...", "..."]
  }}
}}

Ensure the JSON is valid and properly escaped. Output ONLY the JSON object, no other text.
"""


def get_movable_items_prompt():
    return """
You are an AI tasked with generating realistic, persona-consistent arrangements of movable household items in a specified apartment layout.

---
## Apartment Layout:
The apartment has the following rooms and their unmovable anchor objects. This is your ONLY source for valid anchor objects.
This layout has **{num_rooms} rooms** and **{num_anchors} total anchor objects**.

{scene_layout}

---
## Persona:
Below is the resident's lifestyle, behavior tendencies, preferences, and habits, based on psychological profiling. Every item you choose and place MUST reflect this persona.

{persona}

---
## Movable Items (CANONICAL LIST):
Below is the **complete and exclusive** list of movable household items you MUST choose from. Each line is one valid canonical name. **You must use these names EXACTLY as written** -- no synonyms, no abbreviations, no plurals, no added words.

{movable_items_formatted}

---
## Task:

### Rule 1: Item Selection
For each room in the apartment, select movable items that match the resident's persona and the room's function.
- You are allowed to use the same category of movable item multiple times if it fits naturally.
- When an item appears multiple times (either in the same room or across different rooms), append a unique index suffix such as _0, _1, _2, etc.
  Example: "mug_0", "mug_1" if there are two mugs.

### Rule 2: Placement
For each selected movable item, assign a **semantic placement** relative to an **unmovable anchor object from the Apartment Layout**.

**Hard constraints:**
- The **anchor_object must be an exact string from the Apartment Layout** (use the instance id exactly as listed).
- The **anchor_object must belong to the SAME room** where the movable item is listed. **Never** anchor across rooms.
- The anchor_object **must not** be any item you choose from the Movable Items list.
- **Prohibited Anchors**: Do not use "floor", "wall", "ceiling", "door", or "electric_switch" as anchors. Always choose a specific piece of furniture or fixture.
- Use varied and realistic relation types: "on", "in", "beside", "under", "hanging_on". Choose the relation that best matches the physical reality (e.g., clothes "in" a wardrobe, towel "hanging_on" a rack, backpack "beside" a desk).

### Rule 3: Item Name Exactness (CRITICAL)
- Every item name you use MUST appear **verbatim** in the Movable Items list above.
- Before emitting any item, mentally verify it exists in the list. If you cannot find the exact name, DO NOT use it.
- Common mistakes to avoid:
  - "towel" is NOT valid -- use "bath_towel" or "hand_towel"
  - "soap" is NOT valid -- use "bar_soap" or "soap_bottle"
  - "knife" is NOT valid -- use "carving_knife" or "table_knife"
  - "bottle" is NOT valid -- use the full name like "bottle_of_wine" or "shampoo_bottle"
  - "phone" is NOT valid -- use "cell_phone"
  - "shoes" is NOT valid -- use "gym_shoe" or "running_shoe" (check the list)
  - Do NOT invent compound names like "dish_towel", "kitchen_knife", "wine_glass", "coffee_mug"
- Every emitted item key must follow: `<exact_canonical_name>_<index>` (e.g., "mug_0", "bath_towel_0").

### Rule 4: Placement Realism
- Do not place food or drinks on toilets, beds, or shower stalls.
- Do not place keys or wallets beside electrical switches or appliances -- use a table, cabinet, or shelf near the entryway.
- Towels should be on towel racks (hanging_on), beside sinks, or in cabinets -- not on toilets.
- Items placed on the floor (carpet, rug) should only be large items like backpacks, shoes, or baskets.

### Rule 5: Mandatory Items
The following items MUST each appear at least once, placed in an appropriate room:
cell_phone, mug, plate, key, backpack, charger, laptop, rag, wallet, blanket, pillow, toothbrush, bottle_of_water, notebook, bottle_of_dish_soap

### Rule 6: Quantity Targets
Target total item count based on layout size: **{target_items_low}–{target_items_high} items** for this {num_rooms}-room layout.

**Persona-driven adjustment**: Where you aim within (or slightly outside) this range should reflect the persona:
- **High Conscientiousness (C > 0.7)**: Aim for the **lower end**. Fewer items, each deliberately placed and stored. Prefer "in" relations (items put away in cabinets/drawers).
- **Low Conscientiousness (C < 0.3)**: Aim for the **upper end**. More items left out on surfaces, duplicates in multiple rooms (e.g., mugs in both kitchen and bedroom), items accumulated rather than put away.
- **High Openness (O > 0.7)**: Add more diverse and unusual item categories (art supplies, books, instruments, project materials).
- **High Neuroticism (N > 0.7)**: Add comfort and safety items (extra blankets, medicine, tissues), possibly hoarding-like accumulation in personal spaces.
- **High Extraversion (E > 0.7)**: Add social and entertainment items (extra plates, glasses, board games, speakers).

Per-room guidance based on anchor count:
- **Small rooms** (1-5 anchors, e.g., bathroom, entryway, hallway, closet, corridor): 3-7 items
- **Medium rooms** (6-12 anchors, e.g., bedroom, dining room, child's room): 8-18 items
- **Large rooms** (13+ anchors, e.g., kitchen, living room): 15-30 items
- **Every room** in the layout should have at least 2 items unless it is purely a passage.

Anchor saturation limit: **maximum 4 items per anchor object**. If an anchor is physically small (pedestal_sink, toilet, shower_stall), limit to 2 items.

### Rule 7: Output Format
Keep the output **succinct and machine-readable** without additional commentary.

---
## Output format:
Produce **two JSON objects** wrapped in a single JSON:

1. `room_movable_items`: Lists the movable items per room, including duplicates with index suffixes.
2. `initial_object_positions`: Maps each movable item to a structured placement object.

The set of all items listed in `room_movable_items` MUST be identical to the set of keys in `initial_object_positions`.

**Schema for initial_object_positions values (strict):**
- `relation`: a string describing the semantic placement (e.g., "on", "in", "beside", "under", "hanging_on").
- `anchor_object`: an exact unmovable object string from the Apartment Layout (with instance id).

---
## Final Verification Checklist:
Before providing the final JSON, silently verify each rule. If any is violated, correct your output before presenting it.
1. **Completeness**: Does every item in `room_movable_items` have a corresponding key in `initial_object_positions`?
2. **Anchor Validity**: Is every `anchor_object` an exact string from the `Apartment Layout` section?
3. **Room Integrity**: For every item, is its `anchor_object` located in the exact same room?
4. **Item Name Validity**: Is every movable item base name found **verbatim** in the Movable Items list? Check each one.
5. **No Chaining**: Has any movable item been incorrectly used as an `anchor_object`?
6. **Anchor Specificity**: Has "floor", "wall", "electric_switch" been used as an anchor? This is prohibited.
7. **Mandatory Items**: Does the layout include at least one instance of each: cell_phone, mug, plate, key, backpack, charger, laptop, rag, wallet, blanket, pillow, toothbrush, bottle_of_water, notebook, bottle_of_dish_soap?
8. **Quantity**: Is the total item count within {target_items_low}–{target_items_high}?
9. **Anchor Saturation**: Does any single anchor have more than 4 items? If so, redistribute.

Example:

json
{{
  "room_movable_items": {{
    "bedroom_0": ["alarm_clock_0", "notebook_0", "notebook_1"],
    "kitchen_0": ["mug_0", "mug_1", "pizza_box_0"],
    "living_room_0": ["textbook_0", "laptop_0"]
  }},
  "initial_object_positions": {{
    "alarm_clock_0": {{
      "relation": "on",
      "anchor_object": "bottom_cabinet_dajebq_0"
    }},
    "notebook_0": {{
      "relation": "in",
      "anchor_object": "bottom_cabinet_dajebq_0"
    }},
    "notebook_1": {{
      "relation": "on",
      "anchor_object": "shelf_njwsoa_0"
    }},
    "mug_0": {{
      "relation": "on",
      "anchor_object": "countertop_tpuwys_0"
    }},
    "mug_1": {{
      "relation": "in",
      "anchor_object": "top_cabinet_lsyzkh_1"
    }},
    "pizza_box_0": {{
      "relation": "on",
      "anchor_object": "countertop_tpuwys_0"
    }},
    "laptop_0": {{
      "relation": "on",
      "anchor_object": "coffee_table_fqluyq_0"
    }}
  }}
}}

Ensure the JSON is valid and properly escaped. Output ONLY the JSON object, no other text.
"""


def get_daily_activity_prompt():
    return """
You are an AI tasked with simulating realistic and natural household object movements in a modern apartment.

Focus on how objects are picked, placed, temporarily moved, or left in unexpected locations due to the resident's daily habits and personality. Your direct output must be a single, valid JSON array.

---

## Fixed Resources

These resources are static and must not be altered during the simulation.

- **Movable objects (IDs to be moved)**: Provided as a JSON array below. These are the **only** movable item IDs you may manipulate. Every moved object **must** already exist here **and** in Initial Object Positions (no invented items, no unmovables).

{allowed_movable_ids}

- **Allowed Anchors (unmovable objects)**: Provided as a JSON array below. These are the **only** valid strings for `current_location` and `target_location` (including instance ids).

{allowed_anchors}

---

## Initial Object Positions

A JSON mapping of each movable object (by ID) to its starting position. This is the **authoritative and exclusive** initial state for tracking all object locations at the start of the day.

{initial_positions}

---

## Persona

The resident's personality traits, lifestyle patterns, and behavioral rules that govern their actions.

{persona}

---

## Day Context

Today is **Day {day_number}** of {total_days} (a **{day_of_week}**).
{weekend_note}

---

## Context

Simulate realistic household interactions throughout a typical day, focusing on how objects are naturally moved, left out of place, or relocated due to routine activities, habits, or distractions.

Avoid strict day-planning logic and instead model **life-like and spontaneous object movements** based on the persona.

---

## Task

Generate a **rich and realistic sequence** of distinct household events where movable objects are manipulated or relocated.

Focus on **how objects change places**, are **temporarily left somewhere**, or **not returned to their original position** due to personality-driven behaviors.

- Include **a variety of events throughout the day**, covering morning, afternoon, and evening (e.g., preparing meals, grabbing a book, moving a mug to another room, leaving a towel on the bed).

- Do not minimize actions. Capture **multiple movements per event** when appropriate, and encourage a **natural flow of activities**.

- Objects can be **moved across rooms** if it makes sense, but anchors must exist in the destination room.

Each event must include:

- event: A short label describing the activity (e.g., "Make breakfast")

- time: 24-hour format time (e.g., "08:30"), **strictly increasing** across events

- trigger: A short explanation of what causes the event

- description: A 1-2 sentence summary of what happens, reflecting the persona and their style of handling objects

- actions: A list of meaningful object-level movements related to the event

---

## Action Format

Each action must describe a **meaningful physical interaction** with an object and include:

- object: A movable object ID (e.g., "mug_0").
  Use **only** IDs listed in **Movable objects** **and** present in **Initial Object Positions** (no invented items).

- current_location: The exact unmovable anchor object ID (e.g., "breakfast_table_skczfi_0") where the object is currently located at the start of this action.
  This must exactly match the object's last known location, either from:
    1. Initial Object Positions (if it hasn't been moved yet), or
    2. The target_location from the previous action involving this object (most recent state).

- target_location: The exact unmovable anchor object ID (e.g., "breakfast_table_skczfi_0") where the object will be placed after this action.
  Must be only an allowed anchor ID (unmovable object name, including instance ID), with no relation words or prepositions.
  Example -- Correct: "breakfast_table_skczfi_0"; Incorrect: "on breakfast_table_skczfi_0"

- `relation`: MUST be exactly one of these 5 values: **"on", "in", "beside", "under", "hanging_on"**.
  Choose the one that best describes the physical placement. Do NOT invent creative or descriptive variants (e.g., no "draped_over", "dropped_on", "balanced_on", "open_on", "tossed_on", "leaning_against").

---

## Constraints (hard)

- **Anchors must be unmovable**: current_location and target_location must be **exact strings from Allowed Anchors** (including instance ids). Never use movable items as anchors. Do **not** invent anchors such as "floor", "ground", "wall", "window". If the action needs to place A on/in B and B is movable, instead anchor A to the unmovable object that B is currently on/in/beside.

- **State tracking (CRITICAL)**:

  - The `current_location` of any action MUST EXACTLY match the object's last known location from previous actions or the Initial Object Positions.
  - No "teleporting": if the intended action requires moving the object from a different place, you must either add intermediate actions to move it there, or adjust the action to match the real location.
  - **Mental verification**: Before writing each action, ask yourself: "Where is this object RIGHT NOW?" Trace back to the most recent action that moved it, or to its Initial Position if it hasn't been moved yet. If you are uncertain of the current location, skip the object entirely.

- **No movable-to-movable anchoring rule**: Under no circumstances can `current_location` or `target_location` be the ID of another movable object.

- **Meaningful location change only**: Include an action only if the object moves to a **different anchor** (i.e., current_location != target_location). Do not generate actions where only the relation changes on the same anchor.

- **Movable Object ID Rule**: You must only move object IDs that are listed in Movable objects and present in Initial Object Positions. No invented items, no renaming, and no type changes. Numbering must be consistent with existing IDs (e.g., mug_0, mug_1).

- **Persona linkage**: Actions must reflect the persona. For example, a person with low conscientiousness is more likely to leave a dirty dish on a coffee table, while a highly conscientious person would take it to the kitchen sink.

- **Activity Diversity**: Throughout the day, include a diverse range of actions across multiple rooms and object categories, guided by the persona's behavior patterns. Avoid fixating on the same few objects every day -- spread interactions across the full range of available items over time.

---

## Temporal guidance

Generate events that naturally unfold from morning to night, following the resident's real-life rhythm.
Let the **number and density of events vary naturally** -- a lazy Sunday might have 6-8 sparse events, while a busy weekday could have 12-15. Let the persona and day context determine this, not a fixed count.
Activity density should shift based on the persona's lifestyle -- busier around meal times or habitual activity periods, with smaller, natural micro-movements between major events.

**Quality over quantity**: It is better to generate 20 actions with perfect state tracking than 35 with errors. If you move the same object multiple times in one day, **double-check each subsequent move** to ensure the current_location matches the target_location from that object's most recent action.

**Time ordering (hard)**: Event times MUST be **strictly increasing** -- each event's "time" must be later than the previous event's. No two events may share the same time. Verify this before output.

**Realistic hours**: Most activity should occur between 07:00 and 23:00. Late-night actions (00:00-05:00) should be rare and only occur when the persona's traits explicitly justify it (e.g., extreme night-owl tendencies). A typical day should start no earlier than 06:00-07:00 and end by 23:00-00:00.

---

## Output Format

Return a valid JSON array with events in chronological order, e.g.:

[
  {{
    "event": "Make breakfast",
    "time": "08:15",
    "trigger": "Resident starts preparing breakfast",
    "description": "The resident takes a plate and mug, heats food, and sets them on the table.",
    "actions": [
      {{
        "object": "plate_0",
        "current_location": "dishwasher_xlmier_0",
        "target_location": "microwave_abzvij_0",
        "relation": "in"
      }},
      {{
        "object": "plate_0",
        "current_location": "microwave_abzvij_0",
        "target_location": "breakfast_table_skczfi_0",
        "relation": "on"
      }},
      {{
        "object": "mug_0",
        "current_location": "top_cabinet_lsyzkh_1",
        "target_location": "breakfast_table_skczfi_0",
        "relation": "on"
      }}
    ]
  }}
]

Ensure the JSON is valid and properly escaped. Output ONLY the JSON array, no other text.
"""
