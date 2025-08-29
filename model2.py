import os
import re
import datetime
import warnings
import gradio as gr
from langchain_community.llms import LlamaCpp

from db_utils import search_rows_any_column_like, fts_search, chroma_client, rerank
from index1 import clean_text, normalize_text, extract_candidate_rows

# -----------------------------
# CPU optimization for GGUF
# -----------------------------
MODEL_PATH = os.getenv("LLM_MODEL_PATH", "model/mistral-7b-instruct-v0.2.Q4_K_M.gguf")
CPU_COUNT = max(1, (os.cpu_count() or 4) - 1)

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

llm = LlamaCpp(
    model_path=MODEL_PATH,
    n_ctx=2048,
    temperature=0.1,
    max_tokens=512,
    top_p=0.95,
    repeat_penalty=1.05,
    n_threads=CPU_COUNT,
    n_batch=1024,
    verbose=False,
    streaming=True,
)

MAX_CONTEXT_CHARS = 2400

# ---------- Format selection ----------
def detect_format(text: str, ui_choice: str = "Auto") -> str:
    t = (text or "").lower()
    if ui_choice and ui_choice != "Auto":
        return ui_choice
    if any(k in t for k in ["table", "tabular", "grid"]):
        return "Table"
    if any(k in t for k in ["paragraph", "para", "explain", "story"]):
        return "Paragraph"
    if any(k in t for k in ["list", "bullets", "bullet", "points"]):
        return "List"
    return "Paragraph"

# ---------- Renderers ----------
def dicts_to_markdown_table(dicts, title=None, source=None):
    if not dicts:
        return "Not available in the document."
    headers = []
    for d in dicts:
        for k in d.keys():
            if k not in headers:
                headers.append(k)
    out = []
    if title:
        out.append(f"**{title}**")
    if source:
        out.append(f"_Source: {source}_")
    out.append("| " + " | ".join(headers) + " |")
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for d in dicts:
        out.append("| " + " | ".join(str(d.get(h, "")) for h in headers) + " |")
    return "\n".join(out)

def rows_to_paragraph(rows, title=None, source=None):
    if not rows:
        return "Not available in the document."
    bits = []
    for r in rows:
        parts = [f"**{k}**: {v}" for k, v in r.items() if k and k[0] != "_" and str(v).strip()]
        if parts:
            bits.append("; ".join(parts) + ".")
    prefix = f"**{title}**\n" if title else ""
    suffix = f"\n\n_Source: {source}_" if source else ""
    return prefix + "\n".join(bits) + suffix

def rows_to_list(rows, title=None, source=None):
    if not rows:
        return "Not available in the document."
    out = []
    if title:
        out.append(f"**{title}**")
    for r in rows:
        for k, v in r.items():
            if k and k[0] != "_" and str(v).strip():
                out.append(f"- {k}: {v}")
        out.append("")
    if source:
        out.append(f"_Source: {source}_")
    return "\n".join(out).strip()

def render_answer(fmt, rows, title=None, source=None):
    if fmt == "Table":
        return dicts_to_markdown_table(rows, title=title, source=source)
    if fmt == "List":
        return rows_to_list(rows, title=title, source=source)
    return rows_to_paragraph(rows, title=title, source=source)

# ---------- Retrieval ----------
def normalize_product_key(s: str) -> str:
    """Aggressive normalization for product names to ensure matches."""
    s = s.lower()
    s = re.sub(r"[\-\_\–]", " ", s)     # replace -, _, – with space
    s = re.sub(r"[\(\)]", " ", s)       # remove parentheses
    s = re.sub(r"\s+", " ", s)          # collapse spaces
    s = s.replace("gb", " gb")          # enforce spacing for GB
    s = s.replace("/", " ")             # normalize 12/256GB -> 12 256GB
    return s.strip()

def retrieve_sql_rows(question):
    norm_q = normalize_product_key(question)
    rows = search_rows_any_column_like(norm_q, limit_per_table=8)
    out = []
    for r in rows:
        rowdict = dict(r["rowdict"])
        rowdict["_table"] = r["table"]
        out.append(rowdict)
    return out

def retrieve_fts_snippets(question):
    norm_q = normalize_product_key(question)
    try:
        hits = fts_search(norm_q, limit=8)
    except Exception:
        return []
    rows = []
    for h in hits:
        cands = extract_candidate_rows(norm_q, h["content"])
        for c in cands:
            rows.append({
                "match_line": c["match_line"],
                "next_line": c["next_line"],
                "_pdf": h["pdf"],
                "_page": h["page"],
            })
    return rows

def retrieve_chroma_chunks(question):
    norm_q = normalize_product_key(question)
    docs = chroma_client.similarity_search(norm_q, k=10)
    docs = rerank(norm_q, docs)
    total, kept = 0, []
    for d in docs:
        pc = (d.page_content or "").strip()
        if not pc:
            continue
        if total + len(pc) > MAX_CONTEXT_CHARS:
            break
        kept.append(pc)
        total += len(pc)
    return kept

# ---------- Helpers ----------
def extract_date_range(question: str):
    pattern = r"(\d{1,2}\s+\w+\s+\d{4})\s*(?:to|-|–)\s*(\d{1,2}\s+\w+\s+\d{4})"
    match = re.search(pattern, question, flags=re.IGNORECASE)
    if not match:
        return None, None
    try:
        start = datetime.datetime.strptime(match.group(1), "%d %B %Y").date()
        end = datetime.datetime.strptime(match.group(2), "%d %B %Y").date()
        return start, end
    except Exception:
        return None, None

def filter_by_period(rows, start_date, end_date):
    if not start_date or not end_date:
        return rows
    filtered = []
    for r in rows:
        period_str = r.get("scheme_period") or r.get("Scheme Period") or ""
        m = re.search(r"(\d{1,2}\s+\w+\s+\d{4})\s*(?:to|-|–)\s*(\d{1,2}\s+\w+\s+\d{4})", period_str)
        if not m:
            continue
        try:
            p_start = datetime.datetime.strptime(m.group(1), "%d %B %Y").date()
            p_end = datetime.datetime.strptime(m.group(2), "%d %B %Y").date()
            if (p_start >= start_date and p_end <= end_date) or (start_date <= p_start <= end_date):
                filtered.append(r)
        except Exception:
            continue
    return filtered

# ---------- Answering ----------
def format_instruction(fmt: str) -> str:
    if fmt == "Table":
        return "Format as a compact markdown table when possible."
    if fmt == "List":
        return "Respond as a concise bullet list."
    return "Write a short, clear paragraph."

BASE_PROMPT = (
    "You are a precise assistant. Answer ONLY using the context below. "
    "If the answer is not in the context, reply exactly: 'Not available in the document.'\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\n"
    "Instructions: {fmt_instructions}\n\nAnswer:"
)

def answer_from_text(question, fmt, text_chunks):
    if not text_chunks:
        return "Not available in the document."
    context = "\n\n".join(text_chunks)
    prompt = BASE_PROMPT.format(
        context=context,
        question=question.strip(),
        fmt_instructions=format_instruction(fmt),
    )
    ans = llm(prompt)
    return (ans or "").strip()

def hybrid_answer(question, ui_format_choice="Auto"):
    fmt = detect_format(question, ui_format_choice)
    start_date, end_date = extract_date_range(question)

    sql_rows = retrieve_sql_rows(question)
    if sql_rows:
        if start_date and end_date:
            sql_rows = filter_by_period(sql_rows, start_date, end_date)
        if sql_rows:
            if any(k in question.lower() for k in ["scheme payout", "dealer contribution", "total payout"]):
                table_rows = []
                for r in sql_rows:
                    table_rows.append({
                        "Product": r.get("product_name") or r.get("Product") or "",
                        "Scheme Payout": r.get("scheme_payout") or r.get("Scheme Payout") or "",
                        "Dealer Contribution": r.get("dealer_contribution") or r.get("Dealer Contribution") or "",
                        "Total Payout": r.get("total_payout") or r.get("Total Payout") or "",
                        "Scheme Name": r.get("scheme_name") or r.get("Scheme Name") or "",
                        "Scheme Period": r.get("scheme_period") or r.get("Scheme Period") or "",
                    })
                return dicts_to_markdown_table(
                    table_rows,
                    title="Payout Breakdown (Exact from document)",
                    source=sql_rows[0].get("_table", "tables")
                )
            src = sql_rows[0].get("_table", "tables")
            return render_answer(fmt, sql_rows[:8], title="Matches from tables", source=src)

    fts_rows = retrieve_fts_snippets(question)
    if fts_rows:
        top = fts_rows[:6]
        src = f"{top[0].get('_pdf','')} p.{top[0].get('_page','')}"
        if fmt == "Table":
            return dicts_to_markdown_table(top, title="Matches from pages", source=src)
        if fmt == "List":
            return rows_to_list(top, title="Matches from pages", source=src)
        return rows_to_paragraph(top, title="Matches from pages", source=src)

    chunks = retrieve_chroma_chunks(question)
    if chunks:
        return answer_from_text(question, fmt, chunks)

    return "Not available in the document."

# ---------- Gradio UI ----------
def ask(question, chat_history, ui_format_choice):
    q = (question or "").strip()
    if not q:
        return chat_history + [{"role": "assistant", "content": "⚠️ Please enter a question."}], ui_format_choice
    answer = hybrid_answer(q, ui_format_choice)
    chat_history = chat_history + [
        {"role": "user", "content": q},
        {"role": "assistant", "content": answer}
    ]
    return chat_history, ui_format_choice

with gr.Blocks() as demo:
    gr.Markdown("# 📚 ChatGPT-style PDF QA (Tables + Text • Normalized Matching • Hybrid Search)")
    with gr.Row():
        chatbot = gr.Chatbot(label="Chat", type="messages", height=520)
        with gr.Column(scale=0.45):
            fmt = gr.Radio(
                choices=["Auto", "Paragraph", "List", "Table"],
                value="Auto",
                label="Answer format"
            )
            gr.Markdown("Tip: say “in paragraph”, “as a table”, or choose above.")
    msg = gr.Textbox(placeholder="Ask anything from your PDFs", lines=2)
    clear = gr.Button("Clear")
    msg.submit(ask, [msg, chatbot, fmt], [chatbot, fmt])
    clear.click(lambda: ([], "Auto"), None, [chatbot, fmt])

demo = demo
demo.launch(server_name="127.0.0.1", server_port=8001)






















'''




import os
import re
import datetime
import warnings
import gradio as gr
from langchain_community.llms import LlamaCpp

from db_utils import search_rows_any_column_like, fts_search, chroma_client, rerank, normalize_key
from index1 import clean_text, normalize_text, extract_candidate_rows

# -----------------------------
# CPU optimization for GGUF
# -----------------------------
MODEL_PATH = os.getenv("LLM_MODEL_PATH", "model/mistral-7b-instruct-v0.2.Q4_K_M.gguf")
CPU_COUNT = max(1, (os.cpu_count() or 4) - 1)

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

llm = LlamaCpp(
    model_path=MODEL_PATH,
    n_ctx=2048,
    temperature=0.1,
    max_tokens=512,       # faster responses, can raise if you need more
    top_p=0.95,
    repeat_penalty=1.05,
    n_threads=CPU_COUNT,
    n_batch=1024,         # good batch size for CPU
    verbose=False,
    streaming=True,
)

MAX_CONTEXT_CHARS = 2400

# ---------- Format selection ----------
def detect_format(text: str, ui_choice: str = "Auto") -> str:
    t = (text or "").lower()
    if ui_choice and ui_choice != "Auto":
        return ui_choice
    if any(k in t for k in ["table", "tabular", "grid"]):
        return "Table"
    if any(k in t for k in ["paragraph", "para", "explain", "story"]):
        return "Paragraph"
    if any(k in t for k in ["list", "bullets", "bullet", "points"]):
        return "List"
    return "Paragraph"

# ---------- Renderers ----------
def dicts_to_markdown_table(dicts, title=None, source=None):
    if not dicts:
        return "Not available in the document."
    headers = []
    for d in dicts:
        for k in d.keys():
            if k not in headers:
                headers.append(k)
    out = []
    if title:
        out.append(f"**{title}**")
    if source:
        out.append(f"_Source: {source}_")
    out.append("| " + " | ".join(headers) + " |")
    out.append("|" + "|".join(["---"]*len(headers)) + "|")
    for d in dicts:
        out.append("| " + " | ".join(str(d.get(h, "")) for h in headers) + " |")
    return "\n".join(out)

def rows_to_paragraph(rows, title=None, source=None):
    if not rows:
        return "Not available in the document."
    bits = []
    for r in rows:
        parts = [f"**{k}**: {v}" for k, v in r.items() if k and k[0] != "_" and str(v).strip()]
        if parts:
            bits.append("; ".join(parts) + ".")
    prefix = f"**{title}**\n" if title else ""
    suffix = f"\n\n_Source: {source}_" if source else ""
    return prefix + "\n".join(bits) + suffix

def rows_to_list(rows, title=None, source=None):
    if not rows:
        return "Not available in the document."
    out = []
    if title:
        out.append(f"**{title}**")
    for r in rows:
        for k, v in r.items():
            if k and k[0] != "_" and str(v).strip():
                out.append(f"- {k}: {v}")
        out.append("")
    if source:
        out.append(f"_Source: {source}_")
    return "\n".join(out).strip()

def render_answer(fmt, rows, title=None, source=None):
    if fmt == "Table":
        return dicts_to_markdown_table(rows, title=title, source=source)
    if fmt == "List":
        return rows_to_list(rows, title=title, source=source)
    return rows_to_paragraph(rows, title=title, source=source)

# ---------- Retrieval ----------
def retrieve_sql_rows(question):
    norm_q = normalize_key(question)
    rows = search_rows_any_column_like(norm_q, limit_per_table=8)
    out = []
    for r in rows:
        rowdict = dict(r["rowdict"])
        rowdict["_table"] = r["table"]
        out.append(rowdict)
    return out

def retrieve_fts_snippets(question):
    try:
        hits = fts_search(question, limit=8)
    except Exception:
        return []
    rows = []
    for h in hits:
        cands = extract_candidate_rows(question, h["content"])
        for c in cands:
            rows.append({
                "match_line": c["match_line"],
                "next_line": c["next_line"],
                "_pdf": h["pdf"],
                "_page": h["page"],
            })
    return rows

def retrieve_chroma_chunks(question):
    docs = chroma_client.similarity_search(question, k=10)
    docs = rerank(question, docs)
    total, kept = 0, []
    for d in docs:
        pc = (d.page_content or "").strip()
        if not pc:
            continue
        if total + len(pc) > MAX_CONTEXT_CHARS:
            break
        kept.append(pc)
        total += len(pc)
    return kept

# ---------- Helpers ----------
def extract_date_range(question: str):
    pattern = r"(\d{1,2}\s+\w+\s+\d{4})\s*(?:to|-|–)\s*(\d{1,2}\s+\w+\s+\d{4})"
    match = re.search(pattern, question, flags=re.IGNORECASE)
    if not match:
        return None, None
    try:
        start = datetime.datetime.strptime(match.group(1), "%d %B %Y").date()
        end = datetime.datetime.strptime(match.group(2), "%d %B %Y").date()
        return start, end
    except Exception:
        return None, None

def filter_by_period(rows, start_date, end_date):
    if not start_date or not end_date:
        return rows
    filtered = []
    for r in rows:
        period_str = r.get("scheme_period") or r.get("Scheme Period") or ""
        m = re.search(r"(\d{1,2}\s+\w+\s+\d{4})\s*(?:to|-|–)\s*(\d{1,2}\s+\w+\s+\d{4})", period_str)
        if not m:
            continue
        try:
            p_start = datetime.datetime.strptime(m.group(1), "%d %B %Y").date()
            p_end = datetime.datetime.strptime(m.group(2), "%d %B %Y").date()
            if (p_start >= start_date and p_end <= end_date) or (start_date <= p_start <= end_date):
                filtered.append(r)
        except Exception:
            continue
    return filtered

# ---------- Answering ----------
def format_instruction(fmt: str) -> str:
    if fmt == "Table":
        return "Format as a compact markdown table when possible."
    if fmt == "List":
        return "Respond as a concise bullet list."
    return "Write a short, clear paragraph."

BASE_PROMPT = (
    "You are a precise assistant. Answer ONLY using the context below. "
    "If the answer is not in the context, reply exactly: 'Not available in the document.'\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\n"
    "Instructions: {fmt_instructions}\n\nAnswer:"
)

def answer_from_text(question, fmt, text_chunks):
    if not text_chunks:
        return "Not available in the document."
    context = "\n\n".join(text_chunks)
    prompt = BASE_PROMPT.format(
        context=context,
        question=question.strip(),
        fmt_instructions=format_instruction(fmt),
    )
    ans = llm(prompt)
    return (ans or "").strip()

def hybrid_answer(question, ui_format_choice="Auto"):
    fmt = detect_format(question, ui_format_choice)
    start_date, end_date = extract_date_range(question)

    sql_rows = retrieve_sql_rows(question)
    if sql_rows:
        if start_date and end_date:
            sql_rows = filter_by_period(sql_rows, start_date, end_date)
        if sql_rows:
            if any(k in question.lower() for k in ["scheme payout", "dealer contribution", "total payout"]):
                table_rows = []
                for r in sql_rows:
                    table_rows.append({
                        "Product": r.get("product_name") or r.get("Product") or "",
                        "Scheme Payout": r.get("scheme_payout") or r.get("Scheme Payout") or "",
                        "Dealer Contribution": r.get("dealer_contribution") or r.get("Dealer Contribution") or "",
                        "Total Payout": r.get("total_payout") or r.get("Total Payout") or "",
                        "Scheme Name": r.get("scheme_name") or r.get("Scheme Name") or "",
                        "Scheme Period": r.get("scheme_period") or r.get("Scheme Period") or "",
                    })
                return dicts_to_markdown_table(
                    table_rows,
                    title="Payout Breakdown (Exact from document)",
                    source=sql_rows[0].get("_table", "tables")
                )
            src = sql_rows[0].get("_table", "tables")
            return render_answer(fmt, sql_rows[:8], title="Matches from tables", source=src)

    fts_rows = retrieve_fts_snippets(question)
    if fts_rows:
        top = fts_rows[:6]
        src = f"{top[0].get('_pdf','')} p.{top[0].get('_page','')}"
        if fmt == "Table":
            return dicts_to_markdown_table(top, title="Matches from pages", source=src)
        if fmt == "List":
            return rows_to_list(top, title="Matches from pages", source=src)
        return rows_to_paragraph(top, title="Matches from pages", source=src)

    chunks = retrieve_chroma_chunks(question)
    if chunks:
        return answer_from_text(question, fmt, chunks)

    return "Not available in the document."

# ---------- Gradio UI ----------
def ask(question, chat_history, ui_format_choice):
    q = (question or "").strip()
    if not q:
        return chat_history + [{"role": "assistant", "content": "⚠️ Please enter a question."}], ui_format_choice
    answer = hybrid_answer(q, ui_format_choice)
    chat_history = chat_history + [
        {"role": "user", "content": q},
        {"role": "assistant", "content": answer}
    ]
    return chat_history, ui_format_choice

with gr.Blocks() as demo:
    gr.Markdown("# 📚 ChatGPT-style PDF QA (Tables + Text • Normalized Matching • Hybrid Search)")
    with gr.Row():
        chatbot = gr.Chatbot(label="Chat", type="messages", height=520)
        with gr.Column(scale=0.45):
            fmt = gr.Radio(
                choices=["Auto", "Paragraph", "List", "Table"],
                value="Auto",
                label="Answer format"
            )
            gr.Markdown("Tip: say “in paragraph”, “as a table”, or choose above.")
    msg = gr.Textbox(placeholder="Ask anything from your PDFs", lines=2)
    clear = gr.Button("Clear")
    msg.submit(ask, [msg, chatbot, fmt], [chatbot, fmt])
    clear.click(lambda: ([], "Auto"), None, [chatbot, fmt])

demo = demo
demo.launch(server_name="127.0.0.1", server_port=8001)






'''