import os
import sqlite3
from contextlib import contextmanager
from typing import List, Dict, Optional


DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "app.db")


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # migration: add name column if missing
        try:
            conn.execute("ALTER TABLE documents ADD COLUMN name TEXT")
        except Exception:
            pass
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sentences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                page INTEGER,
                text TEXT,
                label TEXT,
                trimester INTEGER,
                for_trying INTEGER,
                strength INTEGER,
                FOREIGN KEY(doc_id) REFERENCES documents(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interaction_sentences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                page INTEGER,
                text TEXT,
                weak_label TEXT,
                pred_label TEXT,
                source TEXT,
                FOREIGN KEY(doc_id) REFERENCES documents(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingredients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                canonical_name TEXT UNIQUE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_ingredients (
                doc_id TEXT NOT NULL,
                ingredient_id INTEGER NOT NULL,
                PRIMARY KEY (doc_id, ingredient_id),
                FOREIGN KEY(doc_id) REFERENCES documents(id),
                FOREIGN KEY(ingredient_id) REFERENCES ingredients(id)
            )
            """
        )
        conn.commit()


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
    finally:
        conn.close()


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    try:
        cur = conn.execute(f"PRAGMA table_info({table})")
        cols = [r[1] for r in cur.fetchall()]
        return column in cols
    except Exception:
        return False


def upsert_document(doc_id: str, filename: str, name: str = None):
    with _conn() as conn:
        # Always insert id+filename
        conn.execute(
            "INSERT OR REPLACE INTO documents (id, filename) VALUES (?, ?)",
            (doc_id, filename),
        )
        # If name column exists and provided, update it
        if name and _has_column(conn, "documents", "name"):
            conn.execute(
                "UPDATE documents SET name=? WHERE id=?",
                (name, doc_id),
            )
        conn.commit()


def insert_sentences(doc_id: str, sentences: List[Dict]):
    rows = []
    for s in sentences:
        rows.append(
            (
                doc_id,
                int(s.get("page") or 0),
                s.get("text") or "",
                s.get("label") or "no_info",
                s.get("trimester"),
                1 if s.get("for_trying") else 0,
                int(s.get("strength") or 0),
            )
        )
    with _conn() as conn:
        conn.executemany(
            """
            INSERT INTO sentences (doc_id, page, text, label, trimester, for_trying, strength)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def list_documents() -> List[Dict]:
    with _conn() as conn:
        cur = conn.execute("SELECT id, filename, name FROM documents ORDER BY created_at DESC")
        return [{"doc_id": r[0], "filename": r[1], "name": r[2]} for r in cur.fetchall()]


def count_sentences(doc_id: str) -> int:
    with _conn() as conn:
        cur = conn.execute("SELECT COUNT(*) FROM sentences WHERE doc_id=?", (doc_id,))
        row = cur.fetchone()
        return int(row[0] or 0)


def fetch_sentences(doc_id: str) -> List[Dict]:
    with _conn() as conn:
        cur = conn.execute(
            """
            SELECT page, text, label, trimester, for_trying, strength
            FROM sentences WHERE doc_id=? ORDER BY id ASC
            """,
            (doc_id,),
        )
        out = []
        for page, text, label, trimester, for_trying, strength in cur.fetchall():
            out.append(
                {
                    "page": page,
                    "text": text,
                    "label": label,
                    "trimester": trimester,
                    "for_trying": bool(for_trying),
                    "strength": strength,
                }
            )
        return out


def get_document(doc_id: str) -> Optional[Dict]:
    with _conn() as conn:
        cur = conn.execute("SELECT id, filename, name FROM documents WHERE id=?", (doc_id,))
        row = cur.fetchone()
        if not row:
            return None
        return {"doc_id": row[0], "filename": row[1], "name": row[2]}


def insert_interaction_sentences(doc_id: str, items: List[Dict]):
    if not items:
        return
    rows = []
    for s in items:
        rows.append(
            (
                doc_id,
                int(s.get("page") or 0),
                s.get("text") or "",
                s.get("weak_label") or None,
                s.get("pred_label") or None,
                s.get("source") or "extractor",
            )
        )
    with _conn() as conn:
        conn.executemany(
            """
            INSERT INTO interaction_sentences (doc_id, page, text, weak_label, pred_label, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def fetch_interaction_sentences(doc_id: str) -> List[Dict]:
    with _conn() as conn:
        cur = conn.execute(
            "SELECT page, text, weak_label, pred_label, source FROM interaction_sentences WHERE doc_id=? ORDER BY id ASC",
            (doc_id,),
        )
        out = []
        for page, text, weak_label, pred_label, source in cur.fetchall():
            out.append({
                "page": page,
                "text": text,
                "weak_label": weak_label,
                "pred_label": pred_label,
                "source": source,
            })
        return out


def upsert_ingredient(canonical_name: str) -> int:
    canonical_name = (canonical_name or "").strip().lower()
    if not canonical_name:
        return 0
    with _conn() as conn:
        cur = conn.execute("SELECT id FROM ingredients WHERE canonical_name=?", (canonical_name,))
        row = cur.fetchone()
        if row:
            return int(row[0])
        conn.execute("INSERT INTO ingredients (canonical_name) VALUES (?)", (canonical_name,))
        conn.commit()
        cur = conn.execute("SELECT id FROM ingredients WHERE canonical_name=?", (canonical_name,))
        return int(cur.fetchone()[0])


def link_document_ingredients(doc_id: str, names: List[str]):
    if not names:
        return
    with _conn() as conn:
        for n in names:
            ing_id = upsert_ingredient(n)
            if ing_id:
                conn.execute(
                    "INSERT OR IGNORE INTO document_ingredients (doc_id, ingredient_id) VALUES (?, ?)",
                    (doc_id, ing_id),
                )
        conn.commit()


def get_document_ingredients(doc_id: str) -> List[str]:
    with _conn() as conn:
        cur = conn.execute(
            """
            SELECT i.canonical_name
            FROM document_ingredients di
            JOIN ingredients i ON i.id = di.ingredient_id
            WHERE di.doc_id=?
            ORDER BY i.canonical_name
            """,
            (doc_id,),
        )
        return [r[0] for r in cur.fetchall()]


