# DSA Revision RAG

Search a Hindi YouTube DSA playlist by concept. Ask an English revision question to get a short answer grounded in the translated captions, plus YouTube links that jump to the retrieved sections.

```mermaid
flowchart LR
    A["Hindi captions"] --> B["Argos translation and timed chunks"]
    B --> C["MiniLM embeddings"]
    C --> D["Qdrant cosine search"]
    Q["English question"] --> D
    D --> E["Groq answer and Python source links"]
```

## Setup

Use Python 3.11, Docker with Compose, and a public YouTube playlist with Hindi captions. A [Groq API key](https://console.groq.com/keys) is required for generated answers. Timestamp search works without one. The first run downloads the Argos and embedding models.

Extract the ZIP or clone your GitHub repository, then open a terminal in the project folder.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
docker compose up -d
.\.venv\Scripts\python.exe -m dsa_rag setup-translation
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
docker compose up -d
python -m dsa_rag setup-translation
```

Put your Groq key in `.env` as `GROQ_API_KEY=your_key`. You can use managed Qdrant by setting `QDRANT_URL` and `QDRANT_API_KEY` in the same file and skipping Docker. The default collection is `dsa_revision_minilm`. Use a separate collection name per playlist if you want isolated search results.

## Index and ask

On Windows, replace `python` in the commands below with `.\.venv\Scripts\python.exe` to use the virtual environment without activating it.

```bash
python -m dsa_rag ingest --playlist "https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID" --limit 3
python -m dsa_rag ask "How does binary search work?" --search-only
python -m dsa_rag ask "What is the difference between a stack and a queue?"
```

Use a question covered in the videos you indexed. Drop `--limit 3` to index the whole playlist. Each failure is reported by video ID and ingestion continues to the next video. The command exits with status 1 if any video fails. Run one ingestion process per collection. Re-run the same command to refresh a video's chunks. For a playlist whose membership changed, use a fresh collection to exclude removed videos.

Output is JSON. An answer contains `answer` and `sources`. Search-only mode returns `matches` with caption excerpts. Each source includes a title, a time range, start and end milliseconds, a cosine score, and a timestamped URL such as `https://www.youtube.com/watch?v=VIDEO_ID&t=72s`. This URL format opens the video at 1:12.

```bash
python -m dsa_rag ask "When should I use a hash map?" --top-k 5 --threshold 0.35
python -m dsa_rag ask --help
```

## How it works

1. **Captions.** yt-dlp lists the playlist videos and loads their subtitle tracks. The project tries manually supplied Hindi JSON3 captions first, then available automatic Hindi tracks. JSON3 events supply the original cue timings. The command downloads caption data only.
2. **Translation and chunking.** Argos translates each cue from Hindi to English. Chunks group nearby cues up to 200 MiniLM tokens and aim to overlap by up to 40 tokens using whole cues. Long individual cues are split on tokenizer offsets with their time range preserved.
3. **Vector indexing.** MiniLM encodes each English chunk as a normalized 384-dimensional vector. Qdrant stores the vector and a payload with the video title, URL, timing, caption text and chunk index. Stable point IDs keep repeated ingestion from duplicating chunk indices.
4. **Retrieval.** The question uses the same embedding model. Qdrant returns up to five cosine matches scoring at least 0.35 by default. This is a starting threshold, so tune it against questions your playlist covers and unrelated questions.
5. **Answer and links.** Groq GPT-OSS-120B receives the English question and retrieved excerpts. Python builds all source links using the retrieved payload. Source rows show the retrieved passages used as context. They do not represent claim-by-claim validation. If the search returns no results or Groq reports insufficient context, the CLI returns a short out-of-scope response.

The link starts at the caption chunk's first cue, rounded down to the nearest second. Captions and translation can vary in quality. Use `--search-only` to inspect the matched excerpt and jump directly to the video.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Qdrant connection fails | Run `docker compose ps` and confirm the container is running. For managed Qdrant, check the URL and API key. |
| yt-dlp reports an extraction or JavaScript runtime error | Update with `python -m pip install -U "yt-dlp[default]"`. Current YouTube extraction may require a supported runtime such as Deno. See the yt-dlp EJS guide below. |
| No usable Hindi captions | Check subtitle options on that video and try a video with a Hindi caption track. Audio transcription is outside this implementation. |
| Python dependency installation fails on Windows | Try Python 3.11 64-bit. WSL2 with Python 3.11 is a fallback if native dependencies have no usable Windows wheels. |
| A known topic returns no results | Confirm the video was indexed and inspect results in `--search-only` mode with a lower threshold. |
| Groq rejects a request | Verify your key and model access. Timestamp search is available via `--search-only`. |

## Tests

```bash
python -m unittest discover -s tests -v
```

Unit tests run without external dependencies or API keys. When `qdrant-client` is installed, the suite also runs an in-memory Qdrant integration test using synthetic embeddings. GitHub Actions runs both checks.

## Repository layout

```text
dsa_rag/
  __main__.py       Command-line interface
  transcripts.py    Playlist discovery and caption parsing
  chunks.py         Translation-aware chunking
  pipeline.py       Qdrant, embeddings, Groq, and source formatting
tests/              Unit and Qdrant integration tests
.github/workflows/  Continuous integration
.env.example        Configuration template
.gitignore          Excludes secrets and generated local files
compose.yaml        Local Qdrant service
requirements.txt   Python dependencies
README.md          Setup and usage
```

## Upload to GitHub

Create an empty repository on GitHub. From the extracted project directory, run these commands after replacing the remote URL with yours.

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/dsa-revision-rag.git
git push -u origin main
```

`.env` is ignored by Git. The archive uses `.env.example` for the configuration template.

## References

- [yt-dlp](https://github.com/yt-dlp/yt-dlp) and [YouTube EJS setup](https://github.com/yt-dlp/yt-dlp/wiki/EJS)
- [Argos Translate](https://github.com/argosopentech/argos-translate)
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Qdrant Query Points API](https://api.qdrant.tech/api-reference/search/query-points/)
- [Groq GPT-OSS-120B](https://console.groq.com/docs/model/openai/gpt-oss-120b)
