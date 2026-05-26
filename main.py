#!/usr/bin/env python3
"""
MiMo Knowledge Base - Semantic search and Q&A powered by Xiaomi MiMo AI.
Indexes documents, performs semantic search, and answers questions with context.
"""

import os
import sys
import json
import hashlib
import math
from pathlib import Path
from collections import Counter

try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────────
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")
MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://api.xiaomimo.com/v1")
MIMO_MODEL = os.getenv("MIMO_MODEL", "mimopro/mimo-v2.5")
EMBEDDING_MODEL = os.getenv("MIMO_EMBEDDING_MODEL", "text-embedding-3-small")
KB_DIR = Path(os.getenv("KB_DIR", "kb_data"))

client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)


# ── Text Processing ────────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks by character count."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks


def tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer."""
    import re
    return re.findall(r'\b\w+\b', text.lower())


# ── TF-IDF based search (no external dependencies) ────────────────────────────
class TFIDFIndex:
    """Lightweight TF-IDF search index for document chunks."""

    def __init__(self):
        self.documents: list[dict] = []  # {text, source, chunk_id}
        self.doc_vectors: list[dict] = []  # term -> tfidf
        self.idf: dict[str, float] = {}
        self._dirty = True

    def add_document(self, text: str, source: str):
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            self.documents.append({
                "text": chunk,
                "source": source,
                "chunk_id": i,
            })
        self._dirty = True

    def _build_index(self):
        n = len(self.documents)
        if n == 0:
            return

        # Compute document frequencies
        df = Counter()
        doc_freqs = []
        for doc in self.documents:
            tokens = set(tokenize(doc["text"]))
            doc_freqs.append(Counter(tokenize(doc["text"])))
            for t in tokens:
                df[t] += 1

        # IDF
        self.idf = {t: math.log((n + 1) / (count + 1)) + 1 for t, count in df.items()}

        # TF-IDF vectors
        self.doc_vectors = []
        for freq in doc_freqs:
            total = sum(freq.values()) or 1
            vec = {}
            for t, count in freq.items():
                tf = count / total
                vec[t] = tf * self.idf.get(t, 1.0)
            self.doc_vectors.append(vec)

        self._dirty = False

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if self._dirty:
            self._build_index()
        if not self.documents:
            return []

        query_tokens = Counter(tokenize(query))
        total = sum(query_tokens.values()) or 1
        q_vec = {}
        for t, count in query_tokens.items():
            tf = count / total
            q_vec[t] = tf * self.idf.get(t, 1.0)

        # Cosine similarity
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1
        results = []
        for i, d_vec in enumerate(self.doc_vectors):
            dot = sum(q_vec.get(t, 0) * d_vec.get(t, 0) for t in q_vec)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1
            sim = dot / (q_norm * d_norm)
            results.append((sim, i))

        results.sort(reverse=True)
        out = []
        for sim, idx in results[:top_k]:
            doc = self.documents[idx].copy()
            doc["score"] = round(sim, 4)
            out.append(doc)
        return out

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.documents, f, indent=2)

    def load(self, path: Path):
        if path.exists():
            with open(path) as f:
                self.documents = json.load(f)
            self._dirty = True


# ── Knowledge Base Manager ─────────────────────────────────────────────────────
class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.kb_dir = kb_dir
        self.index = TFIDFIndex()
        self.index_path = kb_dir / "index.json"
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.index.load(self.index_path)

    def ingest_file(self, filepath: str) -> int:
        """Ingest a text/markdown file into the knowledge base."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        text = path.read_text(encoding="utf-8")
        source = path.name
        before = len(self.index.documents)
        self.index.add_document(text, source)
        added = len(self.index.documents) - before
        self.index.save(self.index_path)
        return added

    def ingest_directory(self, dirpath: str) -> int:
        """Ingest all .txt/.md files from a directory."""
        d = Path(dirpath)
        total = 0
        for f in sorted(d.rglob("*")):
            if f.suffix in (".txt", ".md", ".rst", ".csv", ".json", ".py"):
                total += self.ingest_file(str(f))
        return total

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return self.index.search(query, top_k)

    def ask(self, question: str, top_k: int = 5) -> str:
        """Search the KB and ask MiMo to answer using retrieved context."""
        results = self.search(question, top_k)
        if not results:
            return "No relevant documents found in the knowledge base."

        context_parts = []
        for i, r in enumerate(results, 1):
            context_parts.append(
                f"[Source {i}: {r['source']} (score: {r['score']})]\n{r['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        response = client.chat.completions.create(
            model=MIMO_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant that answers questions using ONLY the "
                        "provided knowledge base context. If the answer isn't in the context, "
                        "say so clearly. Cite sources when possible."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Knowledge Base Context:\n\n{context}\n\n"
                        f"Question: {question}\n\n"
                        "Answer based on the context above:"
                    ),
                },
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    def stats(self) -> dict:
        sources = set(d["source"] for d in self.index.documents)
        return {
            "total_chunks": len(self.index.documents),
            "total_sources": len(sources),
            "sources": sorted(sources),
        }


# ── CLI Mode ───────────────────────────────────────────────────────────────────
def cli_main():
    import argparse
    parser = argparse.ArgumentParser(description="MiMo Knowledge Base")
    sub = parser.add_subparsers(dest="command")

    # ingest
    p_ingest = sub.add_parser("ingest", help="Ingest files into KB")
    p_ingest.add_argument("path", help="File or directory path")
    p_ingest.add_argument("--recursive", "-r", action="store_true")

    # search
    p_search = sub.add_parser("search", help="Search the KB")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("-k", "--top-k", type=int, default=5)

    # ask
    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question", help="Your question")
    p_ask.add_argument("-k", "--top-k", type=int, default=5)

    # stats
    sub.add_parser("stats", help="Show KB statistics")

    args = parser.parse_args()
    kb = KnowledgeBase()

    if args.command == "ingest":
        p = Path(args.path)
        if p.is_dir():
            n = kb.ingest_directory(str(p))
        else:
            n = kb.ingest_file(str(p))
        print(f"✅ Ingested {n} chunks from '{args.path}'")

    elif args.command == "search":
        results = kb.search(args.query, args.top_k)
        if not results:
            print("No results found.")
        for i, r in enumerate(results, 1):
            print(f"\n{'─' * 60}")
            print(f"Result {i} | Source: {r['source']} | Score: {r['score']}")
            print(f"{'─' * 60}")
            print(r["text"][:300] + ("..." if len(r["text"]) > 300 else ""))

    elif args.command == "ask":
        answer = kb.ask(args.question, args.top_k)
        print(f"\n💡 Answer:\n{answer}")

    elif args.command == "stats":
        s = kb.stats()
        print(f"📊 Knowledge Base Stats:")
        print(f"   Chunks: {s['total_chunks']}")
        print(f"   Sources: {s['total_sources']}")
        for src in s["sources"]:
            print(f"   • {src}")

    else:
        parser.print_help()


# ── Streamlit Mode ─────────────────────────────────────────────────────────────
def streamlit_main():
    st.set_page_config(page_title="MiMo Knowledge Base", page_icon="📚", layout="wide")
    st.title("📚 MiMo Knowledge Base")
    st.caption("Semantic search and Q&A powered by Xiaomi MiMo AI")

    if "kb" not in st.session_state:
        st.session_state.kb = KnowledgeBase(Path("kb_data"))

    kb = st.session_state.kb

    tab_search, tab_ingest, tab_stats = st.tabs(["🔍 Search & Ask", "📥 Ingest", "📊 Stats"])

    with tab_ingest:
        st.subheader("Ingest Documents")
        uploaded = st.file_uploader(
            "Upload files", type=["txt", "md", "csv", "json", "py"], accept_multiple_files=True
        )
        if uploaded and st.button("Ingest Uploaded Files"):
            for f in uploaded:
                tmp = Path("/tmp") / f.name
                tmp.write_bytes(f.read())
                n = kb.ingest_file(str(tmp))
                st.success(f"Ingested {n} chunks from {f.name}")

        dir_path = st.text_input("Or enter a directory path:")
        if dir_path and st.button("Ingest Directory"):
            try:
                n = kb.ingest_directory(dir_path)
                st.success(f"Ingested {n} chunks from '{dir_path}'")
            except Exception as e:
                st.error(str(e))

    with tab_search:
        col1, col2 = st.columns([3, 1])
        with col1:
            query = st.text_input("Ask a question or search:")
        with col2:
            top_k = st.number_input("Top K", 1, 20, 5)

        mode = st.radio("Mode", ["Search (show matches)", "Ask (AI answer)"], horizontal=True)

        if query:
            if mode.startswith("Search"):
                results = kb.search(query, top_k)
                if not results:
                    st.info("No results found.")
                for r in results:
                    with st.expander(
                        f"📄 {r['source']} — Score: {r['score']}", expanded=True
                    ):
                        st.text(r["text"])
            else:
                with st.spinner("MiMo is thinking..."):
                    answer = kb.ask(query, top_k)
                st.markdown("### 💡 Answer")
                st.markdown(answer)

                st.markdown("### 📄 Sources Used")
                results = kb.search(query, top_k)
                for r in results:
                    st.caption(f"{r['source']} (score: {r['score']})")

    with tab_stats:
        s = kb.stats()
        col1, col2 = st.columns(2)
        col1.metric("Total Chunks", s["total_chunks"])
        col2.metric("Total Sources", s["total_sources"])
        if s["sources"]:
            st.subheader("Indexed Sources")
            for src in s["sources"]:
                st.write(f"• {src}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli_main()
    elif HAS_STREAMLIT and os.getenv("STREAMLIT_SERVER_PORT"):
        streamlit_main()
    else:
        cli_main()
