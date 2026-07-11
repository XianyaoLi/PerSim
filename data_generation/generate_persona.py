import json
import os
import argparse
from config import PERSONAS, PERSONA_SHORT_ID, DEFAULT_MODEL, OUTPUT_DIR
from api_client import call_llm_json, resolve_model
from prompt_templates import get_bigfive_persona_prompt


def get_persona_dir(persona_id, base_dir=None):
    """Get output directory for a persona: output/p1/, output/p2/, etc."""
    if base_dir is None:
        base_dir = OUTPUT_DIR
    short_id = PERSONA_SHORT_ID[persona_id]
    return os.path.join(base_dir, short_id)


def generate_persona(profile, persona_id, model_key=DEFAULT_MODEL, base_dir=None):
    persona_dir = get_persona_dir(persona_id, base_dir)
    os.makedirs(persona_dir, exist_ok=True)

    prompt = get_bigfive_persona_prompt().format(
        openness=profile["O"],
        conscientiousness=profile["C"],
        extraversion=profile["E"],
        agreeableness=profile["A"],
        neuroticism=profile["N"],
    )

    persona_json = call_llm_json(prompt, model_key=model_key, temperature=0.7)

    persona_json["persona_id"] = persona_id
    persona_json["short_id"] = PERSONA_SHORT_ID[persona_id]
    persona_json["big_five"] = profile
    persona_json["model"] = resolve_model(model_key)

    path = os.path.join(persona_dir, "persona.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(persona_json, f, ensure_ascii=False, indent=2)

    print(f"[OK] {persona_id} ({PERSONA_SHORT_ID[persona_id]}) -> {path}")
    return persona_json


def generate_all(model_key=DEFAULT_MODEL, base_dir=None):
    results = {}
    for pid, profile in PERSONAS.items():
        try:
            results[pid] = generate_persona(profile, pid, model_key, base_dir)
        except Exception as e:
            print(f"[FAIL] {pid}: {e}")
            results[pid] = None
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PerSim persona profiles")
    parser.add_argument("--model", default=None, help="Model name for your LLM endpoint (default: LLM_MODEL from .env)")
    parser.add_argument("--output", default=None, help="Base output directory (default: output/)")
    parser.add_argument("--persona", default=None, help="Generate single persona by ID")
    parser.add_argument("--list", action="store_true", help="List all persona IDs and exit")
    args = parser.parse_args()

    if args.list:
        print("Available personas:")
        for pid, short in PERSONA_SHORT_ID.items():
            traits = PERSONAS[pid]
            print(f"  {short:4s} -> {pid:35s}  O={traits['O']:.1f} C={traits['C']:.1f} E={traits['E']:.1f} A={traits['A']:.1f} N={traits['N']:.1f}")
        exit(0)

    if args.persona:
        if args.persona not in PERSONAS:
            print(f"Unknown persona: {args.persona}")
            print(f"Available: {list(PERSONAS.keys())}")
            exit(1)
        generate_persona(PERSONAS[args.persona], args.persona, args.model, args.output)
    else:
        generate_all(args.model, args.output)
