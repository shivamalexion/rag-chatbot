import sqlite3
import os
import re
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

DB_PATH = "chatbot.db"
CHROMA_DIR = "chroma_store"

# -----------------------------
# Connection Helper
# -----------------------------
def create_connection():
    return sqlite3.connect(DB_PATH)

# -----------------------------
# Clear Existing Data
# -----------------------------
def clear_existing_data():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = create_connection()
    cur = conn.cursor()

    # FTS table for text chunks
    cur.execute("""
        CREATE VIRTUAL TABLE pages_fts USING fts5(
            pdf,
            page,
            content
        )
    """)
    conn.commit()
    conn.close()

# -----------------------------
# Safe SQL helpers
# -----------------------------
def safe_sql_identifier(name: str) -> str:
    """Escape identifiers like column names safely."""
    return '"' + name.replace('"', '""') + '"'

def create_dynamic_table(table_name: str, headers: list[str]):
    conn = create_connection()
    cur = conn.cursor()
    safe_headers = [safe_sql_identifier(h) for h in headers]
    sql = f'CREATE TABLE IF NOT EXISTS "{table_name}" ({",".join(safe_headers)})'
    cur.execute(sql)
    conn.commit()
    conn.close()

def insert_dynamic_rows(table_name: str, headers: list[str], rows: list[dict]):
    if not rows:
        return
    conn = create_connection()
    cur = conn.cursor()
    safe_headers = [safe_sql_identifier(h) for h in headers]
    placeholders = ",".join(["?"] * len(headers))
    sql = f'INSERT INTO "{table_name}" ({",".join(safe_headers)}) VALUES ({placeholders})'
    values = [tuple(r.get(h, "") for h in headers) for r in rows]
    cur.executemany(sql, values)
    conn.commit()
    conn.close()

# -----------------------------
# Insert Text Chunks into FTS
# -----------------------------
def insert_text_chunk(pdf_name: str, page: int, content: str):
    conn = create_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO pages_fts (pdf, page, content) VALUES (?, ?, ?)",
        (pdf_name, page, content),
    )
    conn.commit()
    conn.close()

# -----------------------------
# Normalization Helpers
# -----------------------------
def normalize_key(s: str) -> str:
    """
    Normalize product names/queries to allow flexible matching.
    - Lowercase
    - Remove dashes, underscores, parentheses
    - Collapse spaces
    """
    if not s:
        return ""
    s = str(s).lower()
    s = re.sub(r"[-_()]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

# -----------------------------
# FTS Search (safe query)
# -----------------------------
def fts_search(query: str, limit: int = 10):
    """
    Full-text search with safe quoting to prevent SQLite from
    misinterpreting tokens like 'S24' as column names.
    """
    conn = create_connection()
    cur = conn.cursor()

    # Wrap query as phrase search to avoid syntax errors
    safe_query = '"' + query.replace('"', '""') + '"'

    sql = f"SELECT pdf, page, content FROM pages_fts WHERE pages_fts MATCH ? LIMIT {limit}"
    cur.execute(sql, (safe_query,))
    rows = cur.fetchall()
    conn.close()

    return [{"pdf": r[0], "page": r[1], "content": r[2]} for r in rows]

# -----------------------------
# Generic Row Search (any table) with normalization
# -----------------------------
def search_rows_any_column_like(query: str, limit_per_table: int = 5):
    conn = create_connection()
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cur.fetchall() if r[0] != "pages_fts"]

    norm_query = normalize_key(query)
    results = []

    for t in tables:
        cur.execute(f'PRAGMA table_info("{t}")')
        headers = [r[1] for r in cur.fetchall()]
        if not headers:
            continue

        sql = f'SELECT {",".join([safe_sql_identifier(h) for h in headers])} FROM "{t}" LIMIT 500'
        try:
            cur.execute(sql)
            rows = cur.fetchall()
            for row in rows:
                rowdict = dict(zip(headers, row))
                # normalize each cell and compare
                for val in rowdict.values():
                    if norm_query and norm_query in normalize_key(val):
                        results.append({"table": t, "rowdict": rowdict})
                        break
                if len(results) >= limit_per_table:
                    break
        except Exception:
            continue

    conn.close()
    return results

# -----------------------------
# Chroma Helpers
# -----------------------------
def create_or_load_collection():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
    return vectordb

def add_to_chroma(chunks, file_path, collection, metakey="source", rowified=False, extra_meta=None):
    base = file_path.split("/")[-1].split("\\")[-1]
    meta_base = extra_meta or {}
    metadatas = [{metakey: base, "rowified": str(rowified), **meta_base} for _ in chunks]
    collection.add_texts(chunks, metadatas=metadatas)
    print(f"✅ Added {len(chunks)} {'rowified ' if rowified else ''}chunks from {base}")

# Global client
chroma_client = create_or_load_collection()

def rerank(query, docs):
    q_terms = set((query or "").lower().split())
    scored = []
    for d in docs:
        d_terms = set((d.page_content or "").lower().split())
        scored.append((len(q_terms & d_terms), d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored]
