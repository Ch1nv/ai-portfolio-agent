import sqlite3
from datetime import datetime


class SQLiteRAGStore:
    def __init__(self, db_path="rag_store.db"):
        self.db_path = db_path
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            )
            """)

            conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            )
            """)

            conn.commit()

    def add_document(self, source):
        now = datetime.now().isoformat(timespec="seconds")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO documents (source, created_at)
                VALUES (?, ?)
                """,
                (source, now),
            )

            row = conn.execute(
                """
                SELECT id FROM documents WHERE source = ?
                """,
                (source,),
            ).fetchone()

            conn.commit()

        return row[0]

    def add_chunk(self, source, chunk_index, text):
        document_id = self.add_document(source)
        now = datetime.now().isoformat(timespec="seconds")

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO chunks (document_id, chunk_index, text, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (document_id, chunk_index, text, now),
            )
            conn.commit()

        return cursor.lastrowid

    def get_chunk_by_id(self, chunk_id):
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 
                    chunks.id,
                    documents.source,
                    chunks.chunk_index,
                    chunks.text
                FROM chunks
                JOIN documents ON chunks.document_id = documents.id
                WHERE chunks.id = ?
                """,
                (chunk_id,),
            ).fetchone()

        if not row:
            return None

        return {
            "id": row[0],
            "source": row[1],
            "chunk_id": row[2],
            "text": row[3],
        }

    def get_chunks_by_ids(self, chunk_ids):
        return [
            chunk
            for chunk_id in chunk_ids
            if (chunk := self.get_chunk_by_id(chunk_id)) is not None
        ]

    def clear(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            conn.commit()