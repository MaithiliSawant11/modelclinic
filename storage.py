"""Atomic audit snapshots with full-text search and per-chunk model outputs."""

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created TEXT NOT NULL, notebook TEXT NOT NULL, dataset TEXT NOT NULL,
    report TEXT NOT NULL, model_version TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    question TEXT NOT NULL, reply TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS messages_by_run ON messages(run);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY,
    run INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    cell INTEGER NOT NULL, line INTEGER NOT NULL, source TEXT NOT NULL,
    vector BLOB, scores BLOB);
CREATE INDEX IF NOT EXISTS chunks_by_run ON chunks(run);
CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(source, content='chunks', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS insert_terms AFTER INSERT ON chunks BEGIN
    INSERT INTO terms(rowid, source) VALUES (new.id, new.source);
END;
CREATE TRIGGER IF NOT EXISTS remove_terms AFTER DELETE ON chunks BEGIN
    INSERT INTO terms(terms, rowid, source) VALUES ('delete', old.id, old.source);
END;
"""


class History:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=12)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def save(self, notebook, dataset, report, chunks, version):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.connection() as db:
            run = db.execute(
                "INSERT INTO runs(created,notebook,dataset,report,model_version) VALUES(?,?,?,?,?)",
                (now, notebook, dataset, json.dumps(report), version),
            ).lastrowid
            db.executemany(
                "INSERT INTO chunks(run,cell,line,source,vector,scores) VALUES(?,?,?,?,?,?)",
                ((run, item["cell"], item["line"], item["source"], item.get("vector"),
                  item.get("scores")) for item in chunks),
            )
        return run

    def list_runs(self):
        with self.connection() as db:
            return [dict(r) for r in db.execute("SELECT id,created,notebook,dataset,model_version FROM runs ORDER BY id DESC")]

    def load(self, run):
        with self.connection() as db:
            row = db.execute("SELECT report FROM runs WHERE id=?", (run,)).fetchone()
        if row is None:
            raise ValueError("This audit was removed. Choose another report.")
        return json.loads(row[0])

    def delete(self, run):
        with self.connection() as db:
            db.execute("DELETE FROM runs WHERE id=?", (run,))

    def read_chunks(self, run):
        with self.connection() as db:
            rows = db.execute("SELECT * FROM chunks WHERE run=? ORDER BY id", (run,))
            chunks = [dict(row) for row in rows]
        for chunk in chunks:
            for field in ("vector", "scores"):
                if chunk[field] is not None:
                    chunk[field] = np.frombuffer(chunk[field], dtype=np.float32)
        return chunks

    def keywords(self, run, query):
        words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower())))[:24]
        if not words:
            return {}
        expression = " OR ".join(f'"{word}"' for word in words)
        with self.connection() as db:
            rows = db.execute("""
                SELECT c.id, -bm25(terms) AS relevance FROM terms
                JOIN chunks c ON c.id=terms.rowid
                WHERE terms MATCH ? AND c.run=? ORDER BY relevance DESC, c.id
                """, (expression, run))
            return {row["id"]: row["relevance"] for row in rows}

    def add_message(self, run, question, reply):
        with self.connection() as db:
            db.execute("INSERT INTO messages(run,question,reply) VALUES(?,?,?)",
                       (run, question, json.dumps(reply)))

    def messages(self, run):
        with self.connection() as db:
            rows = db.execute("SELECT question,reply FROM messages WHERE run=? ORDER BY id", (run,))
            return [(row["question"], json.loads(row["reply"])) for row in rows]

    def clear_messages(self, run):
        with self.connection() as db:
            db.execute("DELETE FROM messages WHERE run=?", (run,))
