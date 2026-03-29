"""
app.py
------
Streamlit front-end for the Research Paper Assistant (Ollama + HuggingFace).

Run:
    streamlit run app.py
"""

import logging
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

# ── Logging ──────────────────────────────────────────────────────────────── #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# ── Page config (must be first Streamlit call) ────────────────────────────── #
st.set_page_config(
    page_title="Research Paper Assistant",
    page_icon="🦙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────── #
st.markdown(
    """
    <style>
    .source-pill {
        display: inline-block;
        background: #1c3d5a;
        color: #7dd3fc;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.80em;
        margin: 2px 3px;
    }
    .ollama-badge {
        background: #2d4a22;
        color: #86efac;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.78em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Pipeline (cached across reruns) ──────────────────────────────────────── #
@st.cache_resource(show_spinner=False)
def load_pipeline():
    from src.pipeline import RAGPipeline
    return RAGPipeline(
        data_dir="data",
        vector_dir="vectordb",
        embed_cache="embeddings",
        top_k=int(os.getenv("DEFAULT_TOP_K", "5")),
    )


# ── Sidebar ───────────────────────────────────────────────────────────────── #
def render_sidebar(pipeline):
    with st.sidebar:
        st.markdown(
            "## 🦙 Research Assistant\n"
            '<span class="ollama-badge">Ollama · llama3</span>&nbsp;'
            '<span class="ollama-badge">HuggingFace Embeddings</span>',
            unsafe_allow_html=True,
        )
        st.caption("100 % free • no API keys required")
        st.divider()

        # ── Ollama status ──────────────────────────────────────────── #
        st.subheader("🔌 Ollama Status")
        if st.button("Check connection", use_container_width=True):
            _check_ollama(pipeline)

        # ── Upload PDFs ────────────────────────────────────────────── #
        st.divider()
        st.subheader("1️⃣  Upload PDFs")
        uploads = st.file_uploader(
            "Research papers",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploads and st.button("📥 Index documents", use_container_width=True):
            _ingest(pipeline, uploads)

        # ── Indexed documents list ─────────────────────────────────── #
        docs = pipeline.indexed_documents
        if docs:
            st.divider()
            st.subheader("📂 Indexed")
            for d in docs:
                st.markdown(f"✅ `{d}`")

        # ── Settings ──────────────────────────────────────────────── #
        st.divider()
        st.subheader("2️⃣  Settings")

        model_name = os.getenv("OLLAMA_MODEL", "llama3")
        try:
            from src.generator import OllamaGenerator
            gen = OllamaGenerator()
            available = gen.list_models()
        except Exception:
            available = [model_name]

        selected_model = st.selectbox(
            "Ollama model",
            options=available if available else [model_name],
            index=0,
        )
        os.environ["OLLAMA_MODEL"] = selected_model

        summary_mode = st.selectbox(
            "Summary mode",
            ["None", "Short", "Detailed", "Bullet points"],
        )
        mode_map = {
            "None": None,
            "Short": "short",
            "Detailed": "detailed",
            "Bullet points": "bullet",
        }
        st.session_state["summary_mode"] = mode_map[summary_mode]

        top_k = st.slider("Top-K chunks", 1, 15, 5)
        st.session_state["top_k"] = top_k

        use_stream = st.toggle("Stream response", value=True)
        st.session_state["stream"] = use_stream

        # ── Actions ────────────────────────────────────────────────── #
        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑 Clear chat", use_container_width=True):
                pipeline.clear_memory()
                st.session_state["messages"] = []
                st.rerun()
        with col2:
            if st.button("♻️ Clear index", use_container_width=True):
                pipeline.clear_index()
                st.session_state["messages"] = []
                st.success("Index cleared.")
                st.rerun()

        if st.checkbox("Show memory"):
            st.text_area(
                "Conversation memory",
                pipeline.memory.summary(),
                height=130,
                disabled=True,
            )


# ── Helpers ──────────────────────────────────────────────────────────────── #

def _check_ollama(pipeline):
    try:
        from src.generator import OllamaGenerator
        gen = OllamaGenerator()
        models = gen.list_models()
        if models:
            st.sidebar.success(f"✅ Ollama running · {len(models)} model(s): {', '.join(models)}")
        else:
            st.sidebar.warning("Ollama running but no models found. Run: ollama pull llama3")
    except Exception as exc:
        st.sidebar.error(f"❌ {exc}")


def _ingest(pipeline, uploads):
    paths = []
    with tempfile.TemporaryDirectory() as tmp:
        for uf in uploads:
            dest = Path(tmp) / uf.name
            dest.write_bytes(uf.getbuffer())
            paths.append(str(dest))
        with st.spinner("Indexing… (embedding may take a minute the first time)"):
            result = pipeline.ingest(paths)
    if result["status"] == "ok":
        st.sidebar.success(
            f"✅ {result['pages']} pages → {result['chunks']} chunks "
            f"in {result['elapsed_sec']}s"
        )
    else:
        st.sidebar.error(result.get("message", "Ingestion failed."))


# ── Main chat area ────────────────────────────────────────────────────────── #

def render_chat(pipeline):
    st.title("🔬 Research Paper Assistant")
    st.caption(
        "Powered by **HuggingFace** (embeddings) + **Ollama / llama3** (LLM) — "
        "fully offline, zero API costs."
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # ── Sample prompts ─────────────────────────────────────────────── #
    with st.expander("💡 Sample queries", expanded=False):
        samples = [
            "Summarize the main contributions of each paper.",
            "What methodology is used in the experiments?",
            "Compare the approaches taken across all papers.",
            "What datasets or benchmarks are used?",
            "What limitations do the authors acknowledge?",
            "What future work is suggested?",
        ]
        cols = st.columns(2)
        for i, s in enumerate(samples):
            if cols[i % 2].button(s, key=f"sp_{i}"):
                st.session_state["pending"] = s

    st.divider()

    # ── Render history ─────────────────────────────────────────────── #
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                _show_sources(msg["sources"])
            if msg.get("metrics"):
                _show_metrics(msg["metrics"])

    # ── Input ──────────────────────────────────────────────────────── #
    pending = st.session_state.pop("pending", None)
    user_input = st.chat_input("Ask about your papers…") or pending

    if not user_input:
        return

    # Show user bubble
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # ── Generate answer ────────────────────────────────────────────── #
    with st.chat_message("assistant"):
        summary_mode = st.session_state.get("summary_mode")
        top_k = st.session_state.get("top_k", 5)
        use_stream = st.session_state.get("stream", True)

        if use_stream:
            # Streaming path
            try:
                streamer = pipeline.query_stream(
                    question=user_input,
                    summary_mode=summary_mode,
                    top_k=top_k,
                )
                answer = st.write_stream(streamer)
                meta = pipeline.get_last_result_meta()
                sources = meta["sources"]
                metrics = meta["metrics"]
            except ConnectionError as exc:
                answer = str(exc)
                st.error(answer)
                sources, metrics = [], {}
        else:
            # Blocking path
            with st.spinner("Generating …"):
                try:
                    result = pipeline.query(
                        question=user_input,
                        summary_mode=summary_mode,
                        top_k=top_k,
                    )
                    answer = result["answer"]
                    sources = result["sources"]
                    metrics = result["metrics"]
                    st.markdown(answer)
                except ConnectionError as exc:
                    answer = str(exc)
                    st.error(answer)
                    sources, metrics = [], {}

        _show_sources(sources)
        _show_metrics(metrics)

    # Save to session
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "metrics": metrics,
        }
    )


def _show_sources(sources: list) -> None:
    if not sources:
        return
    pills = " ".join(
        f'<span class="source-pill">📄 {s["doc_name"]} p.{s["page_number"]}'
        + (f' [{s["section"]}]' if s.get("section") else "")
        + "</span>"
        for s in sources
    )
    st.markdown(f"**Sources:** {pills}", unsafe_allow_html=True)


def _show_metrics(metrics: dict) -> None:
    if not metrics:
        return
    with st.expander("📊 Metrics", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Chunks", metrics.get("retrieval_count", "-"))
        c2.metric("Words", metrics.get("answer_words", "-"))
        c3.metric("Latency (s)", metrics.get("latency_sec", "-"))
        c4.metric("Citations", "✅" if metrics.get("has_citations") else "❌")


# ── Entry point ───────────────────────────────────────────────────────────── #

def main():
    for d in ("data", "vectordb", "embeddings"):
        Path(d).mkdir(exist_ok=True)

    pipeline = load_pipeline()
    render_sidebar(pipeline)
    render_chat(pipeline)


if __name__ == "__main__":
    main()
