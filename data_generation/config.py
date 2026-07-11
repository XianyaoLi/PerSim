import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM endpoint (any OpenAI-compatible API) ---
# Configure via .env (see .env.example). Examples:
#   Local vLLM / Ollama:  LLM_BASE_URL=http://localhost:8000/v1   LLM_API_KEY=EMPTY
#   OpenRouter:           LLM_BASE_URL=https://openrouter.ai/api/v1
#   OpenAI:               LLM_BASE_URL=https://api.openai.com/v1
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "EMPTY")

# Model name as understood by your endpoint, e.g. a Hugging Face repo id for
# vLLM or a provider model id for hosted APIs. Validated at call time in
# api_client.py, so offline scripts (check_*.py, generate_relations.py) run
# without any LLM configuration.
DEFAULT_MODEL = os.getenv("LLM_MODEL", "")

# --- L16(2^5) Orthogonal Persona Design ---
# TIPI norms (Gosling et al., 2003, N=1813): Mean ± 1.0 SD
# Low = Mean - 1.0 SD, High = Mean + 1.0 SD
TRAIT_LEVELS = {
    "O": {"low": 0.552, "high": 0.908},
    "C": {"low": 0.513, "high": 0.953},
    "E": {"low": 0.331, "high": 0.815},
    "A": {"low": 0.520, "high": 0.890},
    "N": {"low": 0.125, "high": 0.599},
}

# L16(2^5) half-fraction design, generator: E5 = E1·E2·E3·E4
# Resolution V: all main effects + all pairwise interactions estimable
_L = {t: TRAIT_LEVELS[t]["low"] for t in "OCEAN"}
_H = {t: TRAIT_LEVELS[t]["high"] for t in "OCEAN"}

PERSONAS = {
    "P1": {"O": _L["O"], "C": _L["C"], "E": _L["E"], "A": _L["A"], "N": _H["N"]},
    "P2": {"O": _L["O"], "C": _L["C"], "E": _L["E"], "A": _H["A"], "N": _L["N"]},
    "P3": {"O": _L["O"], "C": _L["C"], "E": _H["E"], "A": _L["A"], "N": _L["N"]},
    "P4": {"O": _L["O"], "C": _L["C"], "E": _H["E"], "A": _H["A"], "N": _H["N"]},
    "P5": {"O": _L["O"], "C": _H["C"], "E": _L["E"], "A": _L["A"], "N": _L["N"]},
    "P6": {"O": _L["O"], "C": _H["C"], "E": _L["E"], "A": _H["A"], "N": _H["N"]},
    "P7": {"O": _L["O"], "C": _H["C"], "E": _H["E"], "A": _L["A"], "N": _H["N"]},
    "P8": {"O": _L["O"], "C": _H["C"], "E": _H["E"], "A": _H["A"], "N": _L["N"]},
    "P9": {"O": _H["O"], "C": _L["C"], "E": _L["E"], "A": _L["A"], "N": _L["N"]},
    "P10": {"O": _H["O"], "C": _L["C"], "E": _L["E"], "A": _H["A"], "N": _H["N"]},
    "P11": {"O": _H["O"], "C": _L["C"], "E": _H["E"], "A": _L["A"], "N": _H["N"]},
    "P12": {"O": _H["O"], "C": _L["C"], "E": _H["E"], "A": _H["A"], "N": _L["N"]},
    "P13": {"O": _H["O"], "C": _H["C"], "E": _L["E"], "A": _L["A"], "N": _H["N"]},
    "P14": {"O": _H["O"], "C": _H["C"], "E": _L["E"], "A": _H["A"], "N": _L["N"]},
    "P15": {"O": _H["O"], "C": _H["C"], "E": _H["E"], "A": _L["A"], "N": _L["N"]},
    "P16": {"O": _H["O"], "C": _H["C"], "E": _H["E"], "A": _H["A"], "N": _H["N"]},
}

PERSONA_SHORT_ID = {pid: pid.lower() for pid in PERSONAS.keys()}  # t01, t02, ...

# --- Layouts ---
LAYOUTS = [
    "Rs_int",
    "Ihlen_1_int",
    "Merom_1_int",
    "Wainscott_0_int",
    "house_single_floor",
]
LAYOUT_SHORT_ID = {name: f"l{i+1}" for i, name in enumerate(LAYOUTS)}

# --- Generation ---
DAYS_PER_TRAJECTORY = 14 

# --- Paths ---
SCENE_DIR = "scenes"
MOVABLE_ITEMS_PATH = "all_movable_items.json"
OUTPUT_DIR = "output"
