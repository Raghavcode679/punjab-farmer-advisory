"""
Chat persistence store — SQLite backend for cross-browser chat saving.
Stores chat sessions with messages, supports CRUD operations.
"""
import os
import json
import sqlite3
import time
from typing import List, Dict, Optional
from pathlib import Path


class ChatStore:
    """SQLite-backed chat history store for cross-browser persistence."""

    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "chats.db")
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS chats (
                chat_id TEXT PRIMARY KEY,
                user_id TEXT DEFAULT 'default',
                title TEXT DEFAULT '',
                created_at REAL,
                updated_at REAL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                has_image INTEGER DEFAULT 0,
                created_at REAL,
                FOREIGN KEY (chat_id) REFERENCES chats(chat_id) ON DELETE CASCADE
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id)")
        conn.commit()
        conn.close()

    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def save_chat(self, chat_id: str, messages: List[Dict], title: str = "", user_id: str = "default") -> bool:
        """Save or update a full chat session (replaces all messages)."""
        now = time.time()
        conn = self._conn()
        try:
            c = conn.cursor()
            # Upsert chat
            c.execute("""
                INSERT INTO chats (chat_id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET title=excluded.title, updated_at=excluded.updated_at
            """, (chat_id, user_id, title, now, now))
            # Replace messages
            c.execute("DELETE FROM messages WHERE chat_id=?", (chat_id,))
            for msg in messages:
                c.execute("""
                    INSERT INTO messages (chat_id, role, content, has_image, created_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (chat_id, msg.get("role", "user"), msg.get("text", ""), 1 if msg.get("has_image") else 0, now))
            conn.commit()
            return True
        except Exception as e:
            conn.rollback()
            print(f"[ChatStore] save error: {e}")
            return False
        finally:
            conn.close()

    def get_chat(self, chat_id: str) -> Optional[Dict]:
        """Get a single chat with all messages."""
        conn = self._conn()
        try:
            c = conn.cursor()
            c.execute("SELECT * FROM chats WHERE chat_id=?", (chat_id,))
            row = c.fetchone()
            if not row:
                return None
            c.execute("SELECT role, content, has_image FROM messages WHERE chat_id=? ORDER BY id", (chat_id,))
            msgs = [{"role": r["role"], "text": r["content"], "has_image": bool(r["has_image"])} for r in c.fetchall()]
            return {
                "id": row["chat_id"],
                "title": row["title"],
                "time": row["updated_at"],
                "messages": msgs,
            }
        finally:
            conn.close()

    def list_chats(self, user_id: str = "default", limit: int = 50) -> List[Dict]:
        """List all chats for a user, most recent first."""
        conn = self._conn()
        try:
            c = conn.cursor()
            c.execute("""
                SELECT chat_id, title, updated_at,
                       (SELECT content FROM messages WHERE chat_id=c.chat_id AND role='user' LIMIT 1) as first_msg,
                       (SELECT COUNT(*) FROM messages WHERE chat_id=c.chat_id) as msg_count
                FROM chats c WHERE user_id=?
                ORDER BY updated_at DESC LIMIT ?
            """, (user_id, limit))
            results = []
            for row in c.fetchall():
                results.append({
                    "id": row["chat_id"],
                    "title": row["title"] or (row["first_msg"][:40] if row["first_msg"] else "New chat"),
                    "time": row["updated_at"],
                    "msg_count": row["msg_count"],
                })
            return results
        finally:
            conn.close()

    def delete_chat(self, chat_id: str) -> bool:
        conn = self._conn()
        try:
            c = conn.cursor()
            c.execute("DELETE FROM messages WHERE chat_id=?", (chat_id,))
            c.execute("DELETE FROM chats WHERE chat_id=?", (chat_id,))
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            return False
        finally:
            conn.close()

    def delete_all(self, user_id: str = "default") -> bool:
        conn = self._conn()
        try:
            c = conn.cursor()
            c.execute("DELETE FROM messages WHERE chat_id IN (SELECT chat_id FROM chats WHERE user_id=?)", (user_id,))
            c.execute("DELETE FROM chats WHERE user_id=?", (user_id,))
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            return False
        finally:
            conn.close()
