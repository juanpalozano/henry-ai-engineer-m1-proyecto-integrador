"""
Multitasking Text Utility — Customer Support Assistant
Entry point: receive a question, return structured JSON, log metrics.

Prompting technique: Few-shot + Chain-of-Thought (see prompts/main_prompt.txt)
Primary model:  gpt-4o-mini  (OpenAI)
Fallback model: Ollama local  (configurable via OLLAMA_MODEL env var)
"""
import os
import sys
import json
import time
import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, AuthenticationError

load_dotenv()

# OpenAI
OPENAI_MODEL = "gpt-4o-mini"
COST_PER_PROMPT_TOKEN = 0.150 / 1_000_000       # $0.150 per 1M input tokens
COST_PER_COMPLETION_TOKEN = 0.600 / 1_000_000    # $0.600 per 1M output tokens

# Ollama fallback
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3")

PROMPT_PATH = ROOT / "prompts" / "main_prompt.txt"
METRICS_PATH = ROOT / "metrics" / "metrics.json"

REQUIRED_FIELDS = {"answer", "confidence", "actions"}


def load_system_prompt() -> str:
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def build_messages(question: str, system_prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]


def _call_provider(messages: list[dict], base_url: str, api_key: str, model: str) -> tuple:
    client = OpenAI(base_url=base_url, api_key=api_key)
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=512,
        response_format={"type": "json_object"},
    )
    latency_ms = round((time.perf_counter() - t0) * 1000)
    return response, latency_ms


def call_api(messages: list[dict]) -> tuple:
    """
    Tries OpenAI first. Falls back to Ollama on quota/auth errors.
    Returns (response, latency_ms, provider_name).
    """
    api_key = os.environ.get("OPENAI_API_KEY")

    if api_key:
        try:
            response, latency_ms = _call_provider(
                messages, "https://api.openai.com/v1", api_key, OPENAI_MODEL
            )
            return response, latency_ms, "openai"
        except (RateLimitError, AuthenticationError) as exc:
            print(f"[fallback] OpenAI no disponible ({exc.code}) — usando Ollama local", file=sys.stderr)

    # Ollama fallback — API key no requerida, se usa "ollama" como placeholder
    print(f"[fallback] Modelo: {OLLAMA_MODEL} en {OLLAMA_BASE_URL}", file=sys.stderr)
    response, latency_ms = _call_provider(
        messages, OLLAMA_BASE_URL, "ollama", OLLAMA_MODEL
    )
    return response, latency_ms, "ollama"


def parse_json_response(response) -> dict:
    raw = response.choices[0].message.content
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model returned invalid JSON: {exc}\nRaw content: {raw}")


def validate_schema(data: dict) -> None:
    missing = REQUIRED_FIELDS - data.keys()
    if missing:
        raise ValueError(f"Response missing required fields: {missing}")
    if not isinstance(data["confidence"], (int, float)):
        raise ValueError("'confidence' must be a number")
    if not isinstance(data["actions"], list):
        raise ValueError("'actions' must be a list")


def compute_metrics(response, latency_ms: int, provider: str) -> dict:
    usage = response.usage
    if provider == "openai" and usage:
        cost = (
            usage.prompt_tokens * COST_PER_PROMPT_TOKEN
            + usage.completion_tokens * COST_PER_COMPLETION_TOKEN
        )
    else:
        cost = 0.0  # Ollama corre localmente — costo monetario = $0

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "provider": provider,
        "tokens_prompt": usage.prompt_tokens if usage else None,
        "tokens_completion": usage.completion_tokens if usage else None,
        "total_tokens": usage.total_tokens if usage else None,
        "latency_ms": latency_ms,
        "estimated_cost_usd": round(cost, 8),
    }


def save_metrics(metrics: dict) -> None:
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    records: list = []
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            try:
                records = json.load(f)
            except json.JSONDecodeError:
                records = []
    records.append(metrics)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def run_query(question: str) -> dict:
    from src.safety import check_safety

    safety = check_safety(question)
    if safety["action"] == "block":
        return {
            "answer": "Esta solicitud no puede procesarse por políticas de seguridad.",
            "confidence": 0.0,
            "actions": ["escalate_to_human"],
            "safety_blocked": True,
            "safety_reasons": safety["reasons"],
        }

    system_prompt = load_system_prompt()
    messages = build_messages(question, system_prompt)
    response, latency_ms, provider = call_api(messages)
    result = parse_json_response(response)
    validate_schema(result)
    metrics = compute_metrics(response, latency_ms, provider)
    save_metrics(metrics)

    result["_metrics"] = metrics
    return result


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Question: ").strip()
    output = run_query(question)
    print(json.dumps(output, indent=2, ensure_ascii=False))
