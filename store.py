"""SQLite event memory with full-text search (FTS5) and a LIKE fallback."""
import re
import sqlite3

STOP = set("a an the of to in on at and or is was were did do does when what where who which "
           "show me find any there someone anyone anything last today yesterday hour hours minute "
           "minutes ago happen happened been it i my was this that for with from".split())


class Store:
    def __init__(self, path="askcam.db"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY, ts REAL, image_path TEXT, caption TEXT, tags TEXT, motion_score REAL)""")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value REAL)")
        try:
            self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(caption, tags)")
            self.fts = True
        except sqlite3.OperationalError:
            self.fts = False
        self.db.commit()

    def add_event(self, ts, image_path, caption, tags, score):
        cur = self.db.execute("INSERT INTO events(ts,image_path,caption,tags,motion_score) VALUES(?,?,?,?,?)",
                              (ts, image_path, caption, " ".join(tags), score))
        if self.fts:
            self.db.execute("INSERT INTO events_fts(rowid,caption,tags) VALUES(?,?,?)",
                            (cur.lastrowid, caption, " ".join(tags)))
        self.db.commit()
        return cur.lastrowid

    def add_counts(self, frames, events):
        for k, v in (("frames_seen", frames), ("events_kept", events)):
            self.db.execute("INSERT INTO meta(key,value) VALUES(?,?) "
                            "ON CONFLICT(key) DO UPDATE SET value=value+excluded.value", (k, v))
        self.db.commit()

    def stats(self):
        return {r["key"]: r["value"] for r in self.db.execute("SELECT key,value FROM meta")}

    @staticmethod
    def keywords(question):
        words = re.findall(r"[a-z0-9]+", question.lower())
        return [w for w in words if w not in STOP and len(w) > 1]

    def search(self, question, since=None, until=None, limit=8):
        kws = self.keywords(question)
        time_sql, params = "", []
        if since is not None:
            time_sql += " AND e.ts >= ?"
            params.append(since)
        if until is not None:
            time_sql += " AND e.ts <= ?"
            params.append(until)
        if not kws:  # nothing to match on: return the most recent events in the window
            rows = self.db.execute(f"SELECT e.* FROM events e WHERE 1=1{time_sql} ORDER BY e.ts DESC LIMIT ?",
                                   params + [limit])
            return [dict(r) for r in rows]
        if self.fts:
            match = " OR ".join(f'"{w}"*' for w in kws)
            rows = self.db.execute(
                f"SELECT e.* FROM events_fts f JOIN events e ON e.id=f.rowid "
                f"WHERE events_fts MATCH ?{time_sql} ORDER BY bm25(events_fts) LIMIT ?",
                [match] + params + [limit])
        else:
            cond = " OR ".join("(e.caption LIKE ? OR e.tags LIKE ?)" for _ in kws)
            like = [x for w in kws for x in (f"%{w}%", f"%{w}%")]
            rows = self.db.execute(f"SELECT e.* FROM events e WHERE ({cond}){time_sql} ORDER BY e.ts DESC LIMIT ?",
                                   like + params + [limit])
        return sorted((dict(r) for r in rows), key=lambda r: r["ts"])