"""Local password accounts; each account owns a separate audit database."""
import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from pathlib import Path
from contextlib import contextmanager

STYLES = ("Beginner friendly", "Balanced", "Technical")
DEPTHS = ("Concise", "Detailed")
ITERATIONS = 600_000

class Accounts:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.root / "accounts.sqlite3"
        with self.db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS users(
                id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
                salt BLOB NOT NULL, password BLOB NOT NULL, style TEXT NOT NULL,
                depth TEXT NOT NULL, failed INTEGER DEFAULT 0, locked_until REAL DEFAULT 0)""")

    @contextmanager
    def db(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def derive(password, salt):
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)

    def create(self, name, email, password):
        name, email = name.strip(), email.strip().casefold()
        if not name or len(name) > 80:
            raise ValueError("Enter your name (up to 80 characters).")
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email) or len(email) > 254:
            raise ValueError("Enter a valid email address.")
        if not 10 <= len(password) <= 256:
            raise ValueError("Use a password of 10–256 characters.")
        uid, salt = secrets.token_hex(16), secrets.token_bytes(32)
        try:
            with self.db() as db:
                db.execute("INSERT INTO users(id,email,name,salt,password,style,depth) VALUES(?,?,?,?,?,?,?)",
                           (uid, email, name, salt, self.derive(password,salt), STYLES[0], DEPTHS[0]))
        except sqlite3.IntegrityError:
            raise ValueError("Could not create that account. Try signing in.") from None
        return uid

    def login(self, email, password):
        if len(email) > 254 or len(password) > 256:
            return None
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM users WHERE email=?", (email.strip().casefold(),)).fetchone()
            salt = row["salt"] if row else bytes(32)
            actual = self.derive(password, salt)
            if not row or row["locked_until"] > time.time():
                return None
            if not hmac.compare_digest(actual, row["password"]):
                failures = row["failed"] + 1
                db.execute("UPDATE users SET failed=?,locked_until=? WHERE id=?",
                           (0 if failures >= 5 else failures, time.time()+60 if failures >= 5 else 0, row["id"]))
                return None
            db.execute("UPDATE users SET failed=0, locked_until=0 WHERE id=?", (row["id"],))
            return row["id"]

    def profile(self, uid):
        with self.db() as db:
            row = db.execute("SELECT id,name,email,style,depth FROM users WHERE id=?", (uid,)).fetchone()
        return dict(row) if row else None

    def preferences(self, uid, style, depth):
        if style not in STYLES or depth not in DEPTHS:
            raise ValueError("Invalid preferences.")
        with self.db() as db:
            db.execute("UPDATE users SET style=?,depth=? WHERE id=?", (style,depth,uid))

    def history_path(self, uid):
        if not self.profile(uid) or not re.fullmatch(r"[a-f0-9]{32}", uid):
            raise ValueError("Sign in first.")
        return self.root / "users" / uid / "history.sqlite3"
