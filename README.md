## 📚 MiMo Knowledge Base

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![MiMo](https://img.shields.io/badge/Powered%20by-MiMo-orange)

> Semantic search and Q&A system powered by **Xiaomi MiMo AI**. Index documents, search them intelligently, and get AI-generated answers grounded in your data.

### ✨ Features

- **Document Ingestion** — Index `.txt`, `.md`, `.csv`, `.json`, `.py` files and directories
- **Semantic Search** — TF-IDF based relevance ranking with cosine similarity
- **AI Q&A** — Ask questions and get answers grounded in your knowledge base
- **CLI Interface** — Full command-line tool for scripting and automation
- **Streamlit UI** — Beautiful web interface for interactive use
- **Persistent Index** — Knowledge base persists between sessions

### 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your MiMo API key

# CLI Usage
python main.py ingest ./docs/          # Index a directory
python main.py search "How does X work?" # Search
python main.py ask "Explain the architecture" # AI answer
python main.py stats                   # Show statistics

# Streamlit UI
streamlit run main.py
```

### 📖 CLI Commands

| Command | Description |
|---------|-------------|
| `ingest <path>` | Ingest file or directory into KB |
| `search <query>` | Search with TF-IDF ranking |
| `ask <question>` | Get AI answer from KB context |
| `stats` | Show knowledge base statistics |

### ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MIMO_API_KEY` | — | Your MiMo API key |
| `MIMO_BASE_URL` | `https://api.xiaomimo.com/v1` | API base URL |
| `MIMO_MODEL` | `mimopro/mimo-v2.5` | Chat model |
| `KB_DIR` | `kb_data` | Knowledge base storage directory |

### 📄 License

MIT © Xiaomi MiMo Showcase
