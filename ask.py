import os
import time
from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("Missing GROQ_API_KEY. Copy .env.example to .env and add your key.")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = (
    "You are a helpful study assistant for a BCA student. "
    "Answer clearly in under 120 words. If you are not sure, say so."
)


def ask(question: str, retries: int = 3) -> str:
    """Send one question to the model. Waits and retries if rate-limited."""
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
            )
            return response.choices[0].message.content
        except RateLimitError:
            wait = 2 ** (attempt + 1)  # 2s, 4s, 8s
            print(f"(Rate limited, retrying in {wait}s...)")
            time.sleep(wait)
        except Exception as e:
            return f"Error calling the model: {e}"
    return "Still rate limited. Try again in a minute."


if __name__ == "__main__":
    print("Ask me anything (type 'quit' to exit).")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            print("\nBot:", ask(q))
