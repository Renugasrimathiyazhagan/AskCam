"""Natural-language questions over the event memory. The answer may only use retrieved events."""
import os
import re
import time
from datetime import datetime

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

UNITS = {"minute": 60, "minutes": 60, "min": 60, "mins": 60, "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600}


def parse_time_window(question, now):
    """Deterministic time filter. Returns (since, until) as epoch seconds, either may be None."""
    q = question.lower()
    m = re.search(r"last (\d+)\s*(minutes?|mins?|hours?|hrs?)", q)
    if m:
        return now - int(m.group(1)) * UNITS[m.group(2)], now
    if "last hour" in q:
        return now - 3600, now
    start_today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    if "yesterday" in q:
        return start_today - 86400, start_today
    if "today" in q or "this morning" in q:
        return start_today, now
    return None, None


def fmt(ts):
    return datetime.fromtimestamp(ts).strftime("%a %H:%M:%S")


def answer_offline(question, events):
    if not events:
        return "No recorded events match that question."
    return "Matching events:\n" + "\n".join(f"- {fmt(e['ts'])}: {e['caption']}" for e in events)


PROMPT = """Answer the question using ONLY the camera events below. Mention the time of each relevant event.
If the events do not contain the answer, say you have no recorded evidence. Never guess.

Events:
{events}

Question: {question}"""


def _gemini(prompt):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return client.models.generate_content(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                                          contents=prompt).text


def _ollama(prompt):
    import ollama
    r = ollama.chat(model=os.getenv("LOCAL_TEXT_MODEL", "llama3.2:1b"),
                    messages=[{"role": "user", "content": prompt}], options={"temperature": 0})
    return r["message"]["content"]


def ask(store, question, provider="none", now=None, llm=None):
    now = now or time.time()
    since, until = parse_time_window(question, now)
    events = store.search(question, since, until)
    if not events:
        return "No recorded events match that question.", events
    if provider == "none" and llm is None:
        return answer_offline(question, events), events
    listing = "\n".join(f"- {fmt(e['ts'])}: {e['caption']}" for e in events)
    prompt = PROMPT.format(events=listing, question=question)
    try:
        fn = llm or (_gemini if provider == "gemini" else _ollama)
        return fn(prompt).strip(), events
    except Exception:
        return answer_offline(question, events), events