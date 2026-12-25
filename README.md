# Loopnotes · DSA Revision RAG

[Ask a question](https://dsa-revision-rag.vercel.app) · [Python API](web/api/ask.py) · [Index builder](web/scripts/reindex.py) · [Portfolio](https://portfolio-nu-smoky-34.vercel.app)

Find the part of a lecture that explains a data structure or algorithm. Loopnotes retrieves relevant passages, generates a short answer and links back to the corresponding moments on YouTube.

**Try it** — Ask “Why does binary search need a sorted array?” Then open a timestamp to compare the explanation with the lecture.

## Architecture

```mermaid
flowchart TD
    A[121 timed transcripts] --> B[Pair adjacent segments]
    B --> C[Encode with MiniLM]
    C --> D[4,811 indexed passages]
    Q[Question] --> E[MiniLM query vector]
    E --> F[Cosine similarity search]
    D --> F
    F --> G[Fetch matching transcript passages]
    G --> H[Qwen generates an explanation]
    G --> I[Python selects timestamped sources]
    H --> J[Answer and lecture links]
    I --> J
```

## How it works

| Stage | Implementation |
| --- | --- |
| Indexing | [Reindex script](web/scripts/reindex.py) embeds pairs of timed segments with the lecture title and stores 384-dimensional vectors as signed 8-bit values. |
| Retrieval | [Python backend](web/api/ask.py) normalizes the vectors and ranks passages with a NumPy matrix multiplication. It limits each lecture to two matches. |
| Generation | Qwen2.5-1.5B-Instruct runs through llama.cpp on the server. The prompt includes up to three retrieved passages and relevant revision notes. |
| Interface | [HTML and JavaScript](web/index.html) display the answer, source links and worked examples. Bookmarks stay in the browser. |

The catalog contains 126 unique videos. Five are available by title only. The [vector index](web/db) ships with the app, so the deployed version needs no external vector database or hosted LLM key.

## Test the API

```bash
curl -X POST https://dsa-revision-rag.vercel.app/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I detect a cycle in a linked list?"}'
```

The response includes an answer and a list of sources. Each source contains the video ID, title, start time in seconds and cosine score. The score measures similarity to the question, not the probability that the answer is correct.

## Setup and deployment

Use Linux x86-64, Python 3.12 and Node.js 22. The Python dependencies include a Linux build of llama.cpp. Run these commands from the repository root.

```bash
cd web
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
node prepare.mjs
python -c "from api.ask import retrieve; print(retrieve('How does binary search work?')[0])"
```

The [build script](web/prepare.mjs) downloads and verifies MiniLM, then copies the static interface into `public/`. The committed index is ready for queries. To rebuild it from the transcript source, run `python scripts/reindex.py` from `web/`.

For Vercel, set the project root to `web/`. The [deployment configuration](web/vercel.json) defines the build command and Python function settings.

## Limitations

- A cold function instance downloads the quantized Qwen model. The first response can take tens of seconds.
- Transcript availability and machine transcription errors affect retrieval. Timestamps point to the beginning of a passage.
- Generated answers can be incorrect. The app labels revision notes separately when its BFS/DFS consistency check withholds a generated comparison.

## Future upgrades

### Qdrant vector database

The backend currently loads embeddings from JSON files into memory and uses NumPy to compare each question with every indexed passage using cosine similarity.

As the lecture library grows, we could move the embeddings, video IDs and timestamps into **Qdrant**. Qdrant could keep cosine similarity as the scoring metric while using an HNSW index to find likely matches without scanning every vector. This would also let us filter results by lecture and add new passages without rebuilding the bundled JSON files.

Before switching, we would compare query latency and retrieval quality against the current exact search.

## Technical references

[MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) · [Qwen GGUF](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF) · [Original Qdrant and Groq design](https://github.com/nmit-1nt23cs006/DSA-revision-RAG/blob/774e3479d5ab738224fd1d72cfed750c932bd393/README.md)
