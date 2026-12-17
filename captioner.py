"""Turn a keyframe into a short factual caption + tags. Providers: gemini, ollama, mock."""
import json
import os
import re

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROMPT = ("Describe what is happening in this camera frame in one or two factual sentences. "
          "Mention people, objects and actions; do not guess identities or intentions. "
          'Reply with ONLY JSON: {"caption":"...","tags":["short","keywords"]}')


def parse(raw):
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    try:
        d = json.loads(raw)
        caption = str(d["caption"]).strip()[:400]
        tags = [str(t).lower().strip() for t in d.get("tags", []) if str(t).strip()][:8]
        if caption:
            return caption, tags
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        pass
    text = (raw or "").strip()[:400]
    return (text or "unreadable model output"), []


def _gemini(jpeg):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    r = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
    return r.text


def _ollama(jpeg):
    import ollama
    r = ollama.chat(model=os.getenv("LOCAL_VISION_MODEL", "moondream"),
                    messages=[{"role": "user", "content": PROMPT, "images": [jpeg]}])
    return r["message"]["content"]


def caption(jpeg, provider="mock", score=0.0):
    if provider == "mock":
        return f"Motion detected ({score:.0%} of the frame changed).", ["motion"]
    try:
        return parse(_gemini(jpeg) if provider == "gemini" else _ollama(jpeg))
    except Exception as e:
        return f"Motion detected but captioning failed ({type(e).__name__}).", ["motion", "uncaptioned"]