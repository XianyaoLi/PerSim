import re
import json
import time
from openai import OpenAI
from config import LLM_BASE_URL, LLM_API_KEY, DEFAULT_MODEL

MAX_RETRIES = 3
RETRY_DELAY = 2


def get_client():
    return OpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
    )


def resolve_model(model_key=None):
    model = model_key or DEFAULT_MODEL
    if not model:
        raise ValueError(
            "No model configured. Set LLM_MODEL in .env (see .env.example) "
            "or pass --model on the command line."
        )
    return model


def extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    match = re.search(r'[\{\[].*[\}\]]', text, re.DOTALL)
    if match:
        return match.group(0)
    return text


def repair_json(text):
    text = re.sub(r',\s*([}\]])', r'\1', text)
    text = re.sub(r'(["\d\w])\s*\n\s*(")', r'\1,\n\2', text)
    text = re.sub(r'(\})\s*\n\s*(\{)', r'\1,\n\2', text)
    return text


def call_llm(prompt, model_key=None, temperature=0.7, max_tokens=4096):
    client = get_client()
    model = resolve_model(model_key)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


def call_llm_json(prompt, model_key=None, temperature=0.7, max_tokens=4096):
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            raw = call_llm(prompt, model_key, temperature, max_tokens)
            clean = extract_json(raw)
            try:
                return json.loads(clean)
            except json.JSONDecodeError:
                repaired = repair_json(clean)
                return json.loads(repaired)
        except json.JSONDecodeError as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                print(f"  [JSON retry {attempt+1}/{MAX_RETRIES}] {e}")
                time.sleep(RETRY_DELAY)
        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                print(f"  [API retry {attempt+1}/{MAX_RETRIES}] {e}")
                time.sleep(RETRY_DELAY * (attempt + 1))
    raise last_error
