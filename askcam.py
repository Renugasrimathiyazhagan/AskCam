"""AskCam CLI.
  python askcam.py watch --source 0 --captioner gemini
  python askcam.py ask "when did someone leave a bag today?" --llm gemini
  python askcam.py stats
"""
import argparse
import os
import time

import cv2

import ask as ask_mod
import captioner
from motion import MotionGate
from store import Store


def watch(a):
    source = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {a.source}")
    is_file = isinstance(source, str)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    base = time.time() - (cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if is_file else 0)
    store, gate = Store(a.db), MotionGate(a.min_area, cooldown_s=a.cooldown)
    os.makedirs("events", exist_ok=True)
    frames = kept = 0
    print("Watching... press Ctrl+C to stop.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            ts = base + frames / fps if is_file else time.time()
            hit, score = gate.update(frame, ts)
            if hit:
                path = os.path.join("events", f"{int(ts)}.jpg")
                cv2.imwrite(path, frame)
                jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
                text, tags = captioner.caption(jpeg, a.captioner, score)
                store.add_event(ts, path, text, tags, score)
                kept += 1
                print(f"[{ask_mod.fmt(ts)}] {text}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        store.add_counts(frames, kept)
        saved = 100 * (1 - kept / frames) if frames else 0
        print(f"\n{frames} frames seen, {kept} sent to the vision model ({saved:.2f}% skipped by the motion gate)")


def main():
    p = argparse.ArgumentParser(description="AskCam: ask your camera questions")
    p.add_argument("--db", default="askcam.db")
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--source", default="0", help="webcam index or video file")
    w.add_argument("--captioner", choices=["mock", "gemini", "ollama"], default="mock")
    w.add_argument("--min-area", type=float, default=0.01)
    w.add_argument("--cooldown", type=float, default=10.0)
    q = sub.add_parser("ask")
    q.add_argument("question")
    q.add_argument("--llm", choices=["none", "gemini", "ollama"], default="none")
    sub.add_parser("stats")
    a = p.parse_args()

    if a.cmd == "watch":
        watch(a)
    elif a.cmd == "ask":
        text, events = ask_mod.ask(Store(a.db), a.question, a.llm)
        print(text)
        for e in events:
            print(f"   evidence: {e['image_path']}")
    else:
        s = Store(a.db).stats()
        seen, kept = s.get("frames_seen", 0), s.get("events_kept", 0)
        print(f"frames seen: {int(seen)}, events kept: {int(kept)}, skipped: {100 * (1 - kept / seen) if seen else 0:.2f}%")


if __name__ == "__main__":
    main()