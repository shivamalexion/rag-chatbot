import os
import re
import fitz  # PyMuPDF
import unicodedata
from langchain.text_splitter import RecursiveCharacterTextSplitter
from db_utils import (
    clear_existing_data,
    create_dynamic_table,
    insert_dynamic_rows,
    insert_text_chunk,
    create_or_load_collection,
    add_to_chroma,
)

# Optional table extraction libs
try:
    import camelot
    CAMELOT_AVAILABLE = True
except ImportError:
    CAMELOT_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

DATA_DIR = "docs"

# ---------- Utils ----------
def clean_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"^\s*\d+\..{1,120}\.{2,}\d+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"(?mi)^(confidential|draft|page\s+\d+\s+of\s+\d+).*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"(?<=\w)\s(?=\w)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def sanitize_sql_identifier(name: str) -> str:
    name = (name or "").strip()
    name = re.sub(r"[^0-9a-zA-Z_]+", "_", name)
    if not name:
        name = "col"
    if re.match(r"^\d", name):
        name = f"c_{name}"
    return name

def extract_candidate_rows(query: str, context_text: str):
    q = (query or "").lower()
    lines = (context_text or "").splitlines()
    out = []
    for i, line in enumerate(lines):
        l = line.strip()
        if not l:
            continue
        if q and q in l.lower():
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            out.append({"match_line": l, "next_line": nxt})
    uniq, seen = [], set()
    for r in out:
        key = (r["match_line"].lower(), r["next_line"].lower())
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq

# ---------- Table helpers ----------
def detect_delimiter(line: str):
    if "\t" in line:
        return r"\t+"
    if re.search(r" {2,}", line):
        return r" {2,}"
    return None

def looks_like_header(cells):
    if not cells or len(cells) < 2:
        return False
    nonnum = sum(
        1 for c in cells if not re.fullmatch(r"\d+(?:\.\d+)?", c.replace(",", ""))
    )
    return nonnum >= max(1, int(0.6 * len(cells)))

def extract_tables_generic(text):
    lines = [normalize_text(ln.strip()) for ln in text.splitlines()]
    tables, i = [], 0
    while i < len(lines):
        delim = detect_delimiter(lines[i])
        if not delim:
            i += 1
            continue
        block, col_count, j = [], None, i
        while j < len(lines):
            d2 = detect_delimiter(lines[j])
            if d2 != delim:
                break
            cells = [c.strip() for c in re.split(delim, lines[j]) if c.strip()]
            if len(cells) < 2:
                break
            if col_count is None:
                col_count = len(cells)
            if not (col_count - 1 <= len(cells) <= col_count + 1):
                break
            block.append(cells)
            j += 1
        if len(block) >= 3:
            if looks_like_header(block[0]):
                header_cells, data_rows = block[0], block[1:]
            else:
                header_cells = [f"col_{k+1}" for k in range(len(block[0]))]
                data_rows = block
            seen, headers = set(), []
            for h in header_cells:
                base, name, c = h, h, 1
                while name.lower() in seen:
                    name = f"{base}_{c}"
                    c += 1
                seen.add(name.lower())
                headers.append(name)
            rows = []
            for r in data_rows:
                if len(r) < len(headers):
                    r = r + [""] * (len(headers) - len(r))
                elif len(r) > len(headers):
                    r = r[: len(headers)]
                rows.append(dict(zip(headers, r)))
            tables.append((headers, rows))
        i = max(j, i + 1)
    return tables

def extract_tables_with_camelot(file_path):
    out = []
    tables = camelot.read_pdf(file_path, pages="all", flavor="lattice")
    for tb in tables:
        df = tb.df
        headers = [sanitize_sql_identifier(h) for h in df.iloc[0].tolist()]
        rows = [dict(zip(headers, row)) for row in df.iloc[1:].values.tolist()]
        out.append((headers, rows))
    return out

def extract_tables_with_pdfplumber(file_path):
    out = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            for tb in page.extract_tables():
                if not tb or len(tb) < 2:
                    continue
                headers = [sanitize_sql_identifier(h) for h in tb[0]]
                rows = [dict(zip(headers, row)) for row in tb[1:] if any(row)]
                out.append((headers, rows))
    return out

# ---------- Chunking ----------
def chunk_text(text):
    text = clean_text(text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    return splitter.split_text(text)

# ---------- PDF extraction ----------
def extract_text_by_pages(file_path):
    doc = fitz.open(file_path)
    pages = [page.get_text() for page in doc]
    doc.close()
    return pages

def row_to_sentence(row_dict):
    return " | ".join(f"{k}: {v}" for k, v in row_dict.items())

# ---------- Main ----------
def process_pdf(file_path, collection):
    base = os.path.splitext(os.path.basename(file_path))[0]
    print(f"\n📄 Processing: {os.path.basename(file_path)}")
    try:
        page_texts = extract_text_by_pages(file_path)
        if not page_texts:
            print("⚠️ Empty PDF text; skipping")
            return

        # Store raw page text
        for idx, ptxt in enumerate(page_texts):
            cleaned = clean_text(ptxt)
            if cleaned:
                insert_text_chunk(base, idx + 1, cleaned)

        full_text = "\n".join(page_texts)
        print("✅ Digital text extracted")

        # ---- Table extraction with dedup ----
        tables_found = []
        if CAMELOT_AVAILABLE:
            try:
                tables_found.extend(extract_tables_with_camelot(file_path))
            except Exception:
                pass
        if PDFPLUMBER_AVAILABLE:
            try:
                tables_found.extend(extract_tables_with_pdfplumber(file_path))
            except Exception:
                pass
        if not tables_found:
            try:
                tables_found.extend(extract_tables_generic(full_text))
            except Exception:
                pass

        seen, unique_tables = set(), []
        for headers, rows in tables_found:
            key = (tuple(headers), len(rows), tuple(rows[0].values()) if rows else ())
            if key not in seen:
                seen.add(key)
                unique_tables.append((headers, rows))

        if unique_tables:
            print(f"📊 {len(unique_tables)} unique table(s) detected")
            for ti, (headers, rows) in enumerate(unique_tables, start=1):
                headers = [str(h or "").strip() or f"col_{i+1}" for i, h in enumerate(headers)]
                tname = f"{base}__t{ti}"
                create_dynamic_table(tname, headers)
                insert_dynamic_rows(tname, headers, rows)
                print(f"   📝 {tname}: {len(rows)} rows x {len(headers)} cols")
                row_sentences = [row_to_sentence(r) for r in rows]
                if row_sentences:
                    add_to_chroma(row_sentences, file_path, collection, rowified=True, extra_meta={"table": tname})
        else:
            print("⚠️ No tables detected")

        # ---- Chunk text to Chroma ----
        chunks = chunk_text(full_text)
        if chunks:
            add_to_chroma(chunks, file_path, collection)
            print(f"📚 Added {len(chunks)} text chunks")
        else:
            print("⚠️ No text chunks created")

    except Exception as e:
        print(f"❌ Failed to process {file_path}: {e}")

def main():
    print("📦 Starting indexing...")
    collection = create_or_load_collection()
    clear_existing_data()
    for filename in os.listdir(DATA_DIR):
        if filename.lower().endswith(".pdf"):
            process_pdf(os.path.join(DATA_DIR, filename), collection)
    print("✅ All documents indexed.")

if __name__ == "__main__":
    main()
