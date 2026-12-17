# AskCam: ask your camera questions in plain English

AskCam watches a camera, notices when something changes, describes **only those moments** with a vision model, and stores them as searchable memory. Later you ask: *"When did someone leave a bag today?"* and get an answer that cites the exact events.

```
camera --> motion gate (cheap, local) --> keyframe --> vision model (Gemini or local Ollama)
       --> SQLite + FTS5 memory --> question --> time filter + keyword search --> grounded answer
```

## Why it is interesting

- **Cost-aware vision.** A frame-difference gate means the vision model sees only the frames where something changed. `askcam.py stats` prints the percentage of frames skipped (99%+ on a quiet room).
- **Local or cloud.** `--captioner ollama` (moondream) keeps video on your machine; `--captioner gemini` gives richer captions.
- **Grounded answers.** The answering LLM receives only retrieved events and is told never to guess; with no matching evidence it says so. If the LLM is down, the app falls back to listing the matching events.
- **Deterministic retrieval.** Time windows ("last 30 minutes", "today", "yesterday") are parsed in code, not left to the LLM; search uses SQLite FTS5 with a LIKE fallback.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # add GEMINI_API_KEY for gemini
ollama pull moondream             # optional, for local captions
```

## Usage

```bash
python askcam.py watch --source 0 --captioner gemini     # webcam
python askcam.py watch --source clip.mp4 --captioner ollama
python askcam.py ask "was there a delivery in the last hour?" --llm gemini
python askcam.py ask "who came in today?"                 # no LLM: lists matching events
python askcam.py stats
pytest -q
```

## Results

After a run, paste the line from `watch` here, for example: "N frames seen, M sent to the vision model (X% skipped)". Add 2-3 example questions and answers.

## Limitations and next steps

- Frame differencing triggers on lighting changes; a background model or person detector would reduce false events.
- Captions are only as good as the vision model; no identity recognition is attempted on purpose.
- Next: embeddings for semantic search, and a small web UI that shows the evidence frames.