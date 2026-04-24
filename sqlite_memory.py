import sqlite3
from datetime import datetime


class SQLiteSessionMemory:
    def __init__(self, db_path="chat_memory.db", session_id="default", max_turns=6):
        self.db_path = db_path
        self.session_id = session_id
        self.max_turns = max_turns
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """)

            conn.execute("""
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """)
            conn.commit()

    def add_message(self, role, content):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    self.session_id,
                    role,
                    content,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
            conn.commit()

    def add_user_message(self, text):
        self.add_message("user", text)

    def add_ai_message(self, text):
        self.add_message("assistant", text)

    def get_messages(self):
        limit = self.max_turns * 2

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (self.session_id, limit),
            ).fetchall()

        rows = list(reversed(rows))

        return [
            {"role": r, "content": c, "created_at": t}
            for r, c, t in rows
        ]

    def get_history_text(self):
        msgs = self.get_messages()

        if not msgs:
            return "目前沒有歷史對話。"

        lines = []
        for msg in msgs:
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")

        return "\n".join(lines)

    def get_summary(self):
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT summary
                FROM summaries
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (self.session_id,),
            ).fetchone()

        return row[0] if row else "目前沒有摘要記憶。"

    def save_summary(self, summary):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO summaries (session_id, summary, created_at)
                VALUES (?, ?, ?)
                """,
                (
                    self.session_id,
                    summary,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
            conn.commit()

    def clear(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (self.session_id,))
            conn.execute("DELETE FROM summaries WHERE session_id = ?", (self.session_id,))
            conn.commit()