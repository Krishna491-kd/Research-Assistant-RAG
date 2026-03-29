# 🦙 Research Paper Assistant — Ollama + HuggingFace RAG

A fully **free and offline** research assistant. Upload academic PDFs, ask questions, and receive cited answers — powered by local embeddings (HuggingFace) and a local LLM (Ollama / llama3). **No API keys. No cloud. No cost.**

---

## ✨ Features

| Feature | Detail |
|---|---|
| 100 % free | HuggingFace sentence-transformers + Ollama LLM |
| Multi-PDF support | Query across all uploaded papers at once |
| Section-aware chunking | Detects Abstract, Intro, Methodology, Results, Conclusion |
| Hybrid retrieval | Dense (FAISS cosine) + Sparse (BM25) via Reciprocal Rank Fusion |
| Streaming responses | Token-by-token output via Ollama streaming API |
| Conversational memory | Follow-up questions remember prior context |
| Source citations | Every answer cites `[Doc: name, Page: number]` |
| Summary modes | Short / Detailed / Bullet-point on demand |
| Embedding cache | Re-runs skip already-embedded chunks |

---

## ⚡ Quick Start

### Step 1 — Install Ollama

**macOS / Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**  
Download the installer from https://ollama.com/download

**Start the server and pull the model:**
```bash
ollama serve          # start in background (or it auto-starts on macOS)
ollama pull llama3    # download once (~4 GB)
```

Verify it works:
```bash
ollama list           # should show llama3
```

### Step 2 — Set up Python environment

```bash
git clone <your-repo>
cd research_rag_ollama

python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Step 3 — Run

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
research_rag_ollama/
├── app.py                  # Streamlit UI
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py        # PDF → page dicts (PyMuPDF)
│   ├── chunking.py         # Section-aware + fixed-size chunkers
│   ├── embeddings.py       # HuggingFace embeddings + disk cache
│   ├── retriever.py        # FAISS + BM25 + Hybrid (RRF)
│   ├── generator.py        # Ollama client + prompt engineering
│   ├── memory.py           # Rolling window chat memory
│   └── pipeline.py         # End-to-end RAG orchestrator
│
├── data/                   # Uploaded PDFs (auto-created)
├── vectordb/               # FAISS index + chunk metadata (auto-created)
└── embeddings/             # Cached embedding vectors (auto-created)
```

---

## 🧠 How RAG Works

```
1. INGEST   PDF → page text → section-aware chunks
2. EMBED    chunks → 384-dim vectors (all-MiniLM-L6-v2)  ← HuggingFace, local
3. INDEX    vectors → FAISS flat index; text → BM25 index
4. QUERY    question → embed → FAISS search + BM25 search
5. FUSE     Reciprocal Rank Fusion combines both ranked lists
6. PROMPT   top-K chunks injected into structured prompt
7. GENERATE Ollama (llama3) streams the grounded answer
8. CITE     every claim includes [Doc: name, Page: number]
```

---

## ⚙️ Configuration

All settings can be overridden with environment variables (no code changes needed):

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | Model to use (also selectable in the UI) |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `EMBED_BATCH_SIZE` | `64` | Batch size for embedding computation |
| `DEFAULT_TOP_K` | `5` | Chunks retrieved per query |
| `CHUNK_SIZE` | `400` | Words per chunk |
| `CHUNK_OVERLAP` | `80` | Overlap between consecutive chunks |
| `LLM_TEMPERATURE` | `0.1` | Lower = more factual answers |
| `LLM_MAX_TOKENS` | `1500` | Max tokens in model response |

---

## 💬 Sample Test Queries

```
# General understanding
"Summarize the main contributions of each paper."
"What problem does this research solve?"

# Methodology
"What methodology or approach is proposed?"
"What datasets or benchmarks are used in the experiments?"

# Results
"What are the key experimental results?"
"How does the proposed method compare to baselines?"

# Limitations / future work
"What limitations do the authors acknowledge?"
"What future research directions are suggested?"

# Cross-paper comparison
"Compare the experimental setups across all uploaded papers."
"Which paper achieves the best results and why?"

# Follow-up (uses memory)
"Can you expand on the third point you mentioned?"
"What do the authors say specifically about that limitation?"
```

---

## 🔧 Alternative Free Models

Replace `llama3` with any model available via Ollama:

```bash
ollama pull mistral         # Mistral 7B — faster
ollama pull phi3            # Microsoft Phi-3 — lightweight
ollama pull gemma2          # Google Gemma 2
ollama pull llama3:70b      # Larger, more accurate (needs ~40 GB RAM)
```

Better embedding models (still free, via HuggingFace):

```bash
EMBED_MODEL=BAAI/bge-small-en-v1.5    # better retrieval quality
EMBED_MODEL=BAAI/bge-large-en-v1.5    # highest quality, larger
```

---

## 🛡️ Hallucination Prevention

The system prompt enforces:
- Answer **only** from the provided context
- If context is insufficient, say "Not found in documents"
- Cite **every** factual claim with document name + page number
- Low temperature (`0.1`) reduces creative deviation

---

## 🐛 Troubleshooting

**"Cannot reach Ollama"**
```bash
ollama serve                  # start the server
curl http://localhost:11434   # verify it responds
```

**Model not found**
```bash
ollama pull llama3
ollama list                   # confirm it appears
```

**Slow first run**
The first query downloads `all-MiniLM-L6-v2` (~90 MB) from HuggingFace. Subsequent runs use the local cache.

**Poor answer quality**
- Increase Top-K in the sidebar (more context)
- Try a larger model: `ollama pull llama3:70b`
- Switch embedding model to `BAAI/bge-large-en-v1.5`
