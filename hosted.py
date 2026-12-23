"""Supabase user sessions and audit storage. Never use a service-role credential."""
import base64
import re
import sqlite3
import time
from contextlib import closing

import numpy as np
import requests

from accounts import DEPTHS, STYLES


class SessionExpired(ValueError):
    pass


class CloudAccounts:
    """One instance per Streamlit session. Supabase enforces ownership with auth.uid()."""

    def __init__(self, url, client_key):
        if not re.fullmatch(r"https://[a-z0-9]+\.supabase\.co", url) or not client_key.startswith("sb_publishable_"):
            raise ValueError("Check the public Supabase settings.")
        self.url, self.key = url, client_key
        self.session = None

    def _send(self, method, path, *, data=None, params=None, private=True, returning=False):
        headers = {"apikey": self.key}
        if returning:
            headers["Prefer"] = "return=representation"
        if private:
            self._refresh()
            headers["Authorization"] = "Bearer " + self.session["access_token"]
        try:
            response = requests.request(method, self.url + path, headers=headers, json=data,
                                        params=params, timeout=(5, 25), allow_redirects=False)
            if response.status_code == 429:
                raise ValueError("Too many requests. Please wait a few minutes and try again.")
            if response.status_code == 401 and private:
                raise SessionExpired("Please sign in again.")
            if not 200 <= response.status_code < 300:
                if path == "/auth/v1/token":
                    raise SessionExpired("Check your email and password and confirm your email before signing in.")
                if path == "/auth/v1/signup":
                    raise ValueError("Signup failed. Check your details or contact the app owner about email delivery.")
                raise ValueError("Unable to access the private workspace. Try again later.")
            return response.json() if response.content else None
        except requests.RequestException:
            raise ValueError("Could not reach the private workspace. Please try again.") from None

    def _set_session(self, value):
        self.session = {k: value[k] for k in ("access_token", "refresh_token", "user")}
        self.session["expiry"] = time.time() + value["expires_in"]

    def _refresh(self):
        if not self.session:
            raise SessionExpired("Sign in first.")
        if self.session["expiry"] <= time.time() + 60:
            self._set_session(self._send("POST", "/auth/v1/token", private=False,
                params={"grant_type":"refresh_token"}, data={"refresh_token":self.session["refresh_token"]}))

    def create(self, name, email, password):
        if not name.strip() or not 10 <= len(password) <= 256:
            raise ValueError("Enter your name and a password of at least 10 characters.")
        result = self._send("POST", "/auth/v1/signup", private=False,
                            data={"email":email.strip(), "password":password, "data":{"name":name.strip()}})
        if result.get("access_token"):
            self._set_session(result)
            return result["user"]["id"]
        return None

    def login(self, email, password):
        self._set_session(self._send("POST", "/auth/v1/token", private=False,
                          params={"grant_type":"password"}, data={"email":email.strip(), "password":password}))
        return self.session["user"]["id"]

    def sign_out(self):
        try:
            if self.session:
                self._send("POST", "/auth/v1/logout", params={"scope":"local"})
        except ValueError:
            pass
        finally:
            self.session = None

    def profile(self, uid):
        if not self.session or not uid:
            return None
        self._refresh()
        user = self.session["user"]
        if uid != user["id"]:
            raise SessionExpired("Sign in again.")
        meta = user.get("user_metadata") or {}
        return {"id":uid, "email":user["email"], "name":str(meta.get("name") or "there")[:80],
                "style":meta.get("style") if meta.get("style") in STYLES else STYLES[0],
                "depth":meta.get("depth") if meta.get("depth") in DEPTHS else DEPTHS[0]}

    def preferences(self, uid, style, depth):
        if not self.profile(uid) or style not in STYLES or depth not in DEPTHS:
            raise ValueError("Invalid preferences.")
        self.session["user"] = self._send("PUT", "/auth/v1/user", data={"data":{"style":style, "depth":depth}})


class CloudHistory:
    def __init__(self, account, uid):
        if not account.profile(uid):
            raise SessionExpired("Sign in first.")
        self.account, self.uid = account, uid

    def _request(self, table, method="GET", data=None, **filters):
        if not self.account.profile(self.uid):
            raise SessionExpired("Sign in again.")
        if method != "POST":
            filters["owner_id"] = "eq." + self.uid
        return self.account._send(method, "/rest/v1/mc_" + table, data=data, params=filters,
                                  returning=method == "POST" and table == "audits")

    def ai_quota(self, *, consume=False):
        """Remaining questions, -1 on denial, or None when usage cannot be verified."""
        if not self.account.profile(self.uid):
            raise SessionExpired("Sign in first.")
        try:
            remaining = self.account._send("POST", "/rest/v1/rpc/mc_ai_quota",
                                           data={"consume": consume})
        except SessionExpired:
            raise
        except ValueError:
            return None
        if type(remaining) is int and (-1 if consume else 0) <= remaining <= 10:
            return remaining
        return None

    def save(self, notebook, dataset, report, chunks, version):
        stored = []
        for i, chunk in enumerate(chunks, 1):
            item = dict(chunk, id=i)
            for key in ("vector", "scores"):
                item[key] = base64.b64encode(chunk[key]).decode("ascii")
            stored.append(item)
        result = self._request("audits", "POST", {"notebook":notebook, "dataset":dataset,
            "model_version":version, "report":report, "chunks":stored}, select="id")
        return result[0]["id"]

    def list_runs(self):
        return self._request("audits", select="id,created,notebook,dataset,model_version", order="id.desc")

    def _field(self, run, field):
        rows = self._request("audits", id=f"eq.{int(run)}", select=field)
        if not rows:
            raise ValueError("This audit is no longer available.")
        return rows[0][field]

    def load(self, run):
        return self._field(run, "report")

    def delete(self, run):
        self._request("audits", "DELETE", id=f"eq.{int(run)}")

    def read_chunks(self, run):
        chunks = [dict(c) for c in self._field(run, "chunks")]
        for item in chunks:
            for key in ("vector", "scores"):
                item[key] = np.frombuffer(base64.b64decode(item[key], validate=True), dtype=np.float32)
        return chunks

    def keywords(self, run, query):
        words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower())))[:24]
        if not words:
            return {}
        # Keep the same FTS5 ranking without writing any private data to the host's disk.
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("create virtual table terms using fts5(source)")
            db.executemany("insert into terms(rowid,source) values (?,?)",
                           ((c["id"], c["source"]) for c in self.read_chunks(run)))
            expression = " OR ".join('"' + w + '"' for w in words)
            return dict(db.execute("select rowid, -bm25(terms) from terms where terms match ?", (expression,)))

    def add_message(self, run, question, reply):
        self._request("messages", "POST", {"run":int(run), "question":question, "reply":reply})

    def messages(self, run):
        rows = self._request("messages", run=f"eq.{int(run)}", select="question,reply", order="id.asc")
        return [(item["question"], item["reply"]) for item in rows]

    def clear_messages(self, run):
        self._request("messages", "DELETE", run=f"eq.{int(run)}")
