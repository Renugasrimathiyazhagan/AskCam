import time
from datetime import datetime

import numpy as np

import ask
import captioner
from motion import MotionGate
from store import Store


def frame(box=None):
    f = np.zeros((120, 160, 3), np.uint8) + 40
    if box:
        x, y = box
        f[y:y + 50, x:x + 50] = 255
    return f


def test_motion_gate_ignores_static_and_fires_on_change_with_cooldown():
    g = MotionGate(min_area=0.01, cooldown_s=10)
    assert g.update(frame(), 0)[0] is False
    assert all(g.update(frame(), t)[0] is False for t in range(1, 5))
    assert g.update(frame((10, 10)), 5)[0] is True
    assert g.update(frame((70, 40)), 6)[0] is False      # inside cooldown
    assert g.update(frame((10, 60)), 20)[0] is True      # after cooldown


def test_store_search_finds_relevant_events():
    s = Store(":memory:")
    s.add_event(100, "a.jpg", "A person leaves a black backpack by the door.", ["person", "backpack"], 0.2)
    s.add_event(200, "b.jpg", "A cat walks across the room.", ["cat"], 0.1)
    hits = s.search("when did someone leave a bag or backpack?")
    assert [h["image_path"] for h in hits] == ["a.jpg"]
    assert s.search("cat")[0]["image_path"] == "b.jpg"


def test_store_time_filter():
    s = Store(":memory:")
    s.add_event(100, "a.jpg", "person enters", ["person"], 0.2)
    s.add_event(900, "b.jpg", "person leaves", ["person"], 0.2)
    assert len(s.search("person", since=500)) == 1


def test_parse_time_window():
    now = datetime(2026, 12, 17, 15, 0).timestamp()
    assert ask.parse_time_window("anything in the last 30 minutes", now) == (now - 1800, now)
    since, until = ask.parse_time_window("what happened today", now)
    assert since == datetime(2026, 12, 17).timestamp() and until == now
    assert ask.parse_time_window("hello", now) == (None, None)


def test_ask_is_grounded_and_handles_no_evidence():
    s = Store(":memory:")
    text, ev = ask.ask(s, "did anyone arrive?", provider="gemini", llm=lambda p: 1 / 0)
    assert "No recorded events" in text and ev == []
    s.add_event(time.time(), "a.jpg", "A courier drops a parcel at the door.", ["courier", "parcel"], 0.3)
    text, ev = ask.ask(s, "was a parcel delivered?", llm=lambda p: "Yes, a parcel was delivered.")
    assert text.startswith("Yes") and len(ev) == 1
    text, _ = ask.ask(s, "was a parcel delivered?", provider="gemini", llm=lambda p: 1 / 0)  # LLM down
    assert "Matching events" in text


def test_caption_parsing_and_fallbacks():
    assert captioner.parse('{"caption":"A dog runs.","tags":["Dog"," run "]}') == ("A dog runs.", ["dog", "run"])
    assert captioner.parse("plain text answer")[0] == "plain text answer"
    assert captioner.caption(b"x", "mock", 0.05)[1] == ["motion"]