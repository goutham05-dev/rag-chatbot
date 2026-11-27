import json
import os
import time
from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("Missing GROQ_API_KEY. Add it to your .env file.")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-20b"

MAX_HISTORY = 10             
VALID_CONFIDENCE = {"high", "medium", "low"}

SYSTEM_PROMPT = """You are a helpful study assistant for a BCA student.
Always reply with ONLY a JSON object, no extra text, in this exact format:
{"answer": "<clear answer in under 100 words>",
 "confidence": "high" | "medium" | "low",
 "key_terms": ["<term>", "<term>"]}

Rules:
- Use "low" confidence if you are not sure or the question needs facts you cannot know.
- key_terms has 1 to 4 short terms.

Example:
User: What is a tuple in Python?
Reply: {"answer": "A tuple is an ordered, immutable collection of items.", "confidence": "high", "key_terms": ["tuple", "immutable"]}
"""


def parse_reply(text: str) -> dict:
    """Turn the model's text into a validated dict, or raise ValueError."""
    data = json.loads(text)  
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    missing = {"answer", "confidence", "key_terms"} - data.keys()
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    if data["confidence"] not in VALID_CONFIDENCE:
        raise ValueError("confidence must be high, medium or low")
    if not isinstance(data["key_terms"], list):
        raise ValueError("key_terms must be a list")
    return data


def call_model(messages: list, retries: int = 3):
    """Return the model's raw text, or None if every attempt failed."""
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content
        except RateLimitError:
            wait = 2 ** (attempt + 1)
            print(f"(Rate limited, retrying in {wait}s...)")
            time.sleep(wait)
        except Exception as e:
            print(f"Error calling the model: {e}")
            return None
    return None


def ask(history: list, question: str, max_attempts: int = 2):
    """Ask a question using past messages as memory. Returns a dict or None."""
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history[-MAX_HISTORY:]
        + [{"role": "user", "content": question}]
    )
    for _ in range(max_attempts):
        raw = call_model(messages)
        if raw is None:
            return None
        try:
            data = parse_reply(raw)
        except ValueError as e:
    
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Your reply was invalid ({e}). Return ONLY valid JSON in the required format.",
            })
            continue
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": raw})
        return data
    return None


if __name__ == "__main__":
    history = []
    print("Structured study bot. Type 'reset' to clear memory, 'quit' to exit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if q.lower() == "reset":
            history.clear()
            print("Memory cleared.")
            continue
        if not q:
            continue
        result = ask(history, q)
        if result is None:
            print("Bot: Sorry, I could not get a valid answer. Try again.")
            continue
        print(f"\nBot: {result['answer']}")
        print(f"Confidence: {result['confidence']} | Key terms: {', '.join(result['key_terms'])}")
