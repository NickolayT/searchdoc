"""Хранилище (SQLite): диалоги, журнал запросов (аналитика), обращения в службу качества, почта, база разъяснений."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from . import config

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, user TEXT, ts REAL, state TEXT DEFAULT '{}');
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, text TEXT, ts REAL, meta TEXT DEFAULT '{}');
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, session_id TEXT, user TEXT, question TEXT, standalone TEXT,
  status TEXT, units TEXT, sources TEXT, latency REAL, prompt_tokens INT, completion_tokens INT,
  llm_seconds REAL, cost_rub REAL, feedback INT DEFAULT 0, ticket_id INT, reason TEXT, trace TEXT);
CREATE TABLE IF NOT EXISTS tickets(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, session_id TEXT, user TEXT, user_email TEXT, question TEXT,
  standalone TEXT, reason TEXT, context TEXT, status TEXT DEFAULT 'open', subject TEXT, answer TEXT,
  answered_by TEXT, answered_ts REAL, faq_id INT, query_id INT, notified INT DEFAULT 0, units TEXT);
CREATE TABLE IF NOT EXISTS mails(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, direction TEXT, sender TEXT, recipients TEXT, cc TEXT,
  subject TEXT, body TEXT, ticket_id INT, processed INT DEFAULT 0, delivered TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS faq(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, question TEXT, answer TEXT, unit TEXT, ticket_id INT,
  author TEXT, docs_fp TEXT, status TEXT DEFAULT 'active', emb BLOB, uses INT DEFAULT 0, note TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS notifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, user TEXT, session_id TEXT, text TEXT, ticket_id INT, read INT DEFAULT 0);
CREATE TABLE IF NOT EXISTS ticket_watchers(ticket_id INT, user TEXT, session_id TEXT, ts REAL);
CREATE INDEX IF NOT EXISTS ix_msg_sess ON messages(session_id);
CREATE INDEX IF NOT EXISTS ix_q_ts ON queries(ts);
"""


def conn() -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            _conn = sqlite3.connect(str(config.DB_PATH), check_same_thread=False)
            _conn.row_factory = sqlite3.Row
            _conn.executescript(SCHEMA)
            _conn.commit()
        return _conn


def execute(sql: str, args: tuple = ()) -> int:
    with _lock:
        c = conn()
        cur = c.execute(sql, args)
        c.commit()
        return cur.lastrowid


def query(sql: str, args: tuple = ()) -> list[dict]:
    with _lock:
        return [dict(r) for r in conn().execute(sql, args).fetchall()]


def one(sql: str, args: tuple = ()) -> dict | None:
    r = query(sql, args)
    return r[0] if r else None


# ---------- сессии ----------
def get_session(sid: str, user: str) -> dict:
    s = one("SELECT * FROM sessions WHERE id=?", (sid,))
    if not s:
        execute("INSERT INTO sessions(id,user,ts) VALUES(?,?,?)", (sid, user, time.time()))
        s = one("SELECT * FROM sessions WHERE id=?", (sid,))
    s["state"] = json.loads(s["state"] or "{}")
    return s


def save_state(sid: str, state: dict) -> None:
    execute("UPDATE sessions SET state=? WHERE id=?", (json.dumps(state, ensure_ascii=False), sid))


def add_message(sid: str, role: str, text: str, meta: dict | None = None) -> int:
    return execute("INSERT INTO messages(session_id,role,text,ts,meta) VALUES(?,?,?,?,?)",
                   (sid, role, text, time.time(), json.dumps(meta or {}, ensure_ascii=False)))


def history(sid: str, limit: int = 40) -> list[dict]:
    rows = query("SELECT * FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?", (sid, limit))
    rows.reverse()
    for r in rows:
        r["meta"] = json.loads(r["meta"] or "{}")
    return rows


# ---------- FAQ ----------
def faq_all(active_only: bool = False) -> list[dict]:
    rows = query("SELECT * FROM faq" + (" WHERE status IN ('active','needs_review')" if active_only else "") + " ORDER BY id")
    for r in rows:
        r["emb"] = np.frombuffer(r["emb"], dtype=np.float32) if r.get("emb") else None
        r["docs_fp"] = json.loads(r["docs_fp"] or "{}")
    return rows


def pack_emb(v) -> bytes | None:
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()
