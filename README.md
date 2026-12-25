# Loopnotes · DSA Revision

**Web app by Abhinav Gupta** · [Open the live app](https://dsa-revision-rag.vercel.app)

Loopnotes helps you revisit a data structures and algorithms concept without scrubbing through an entire lecture. Search for **binary search**, **BFS vs DFS**, or **memoization aur tabulation** to find a revision note, a worked example and relevant video links.

## How it works

1. The browser loads a keyword index covering 126 video titles and 121 timestamped transcripts.
2. Search matches topic aliases, video titles and segment keywords. A result opens YouTube at an approximate timestamp. Videos without transcripts open at the beginning.
3. For 36 topics, the app displays prewritten notes and examples. Save a lesson with the star button to revisit it in the same browser.
4. **View transcript context** fetches the relevant passage from an external transcript repository. If the browser already has a compatible local language model available, **Generate answer on device** can answer the question using that passage.

The web app uses keyword retrieval. Search and notes work without a model or API key. Lecture videos and machine transcripts are third-party material. Transcript errors can affect matches.

## Run locally

From the repository root, run

```sh
python -m http.server 8000 --directory web
```

Open [localhost on port 8000](http://localhost:8000). Try **Two pointers** and check that the first lesson opens at 15:30. Save it, refresh and open **Saved** to check persistence.

## Deployment

Vercel serves the static files in `web/`. No build step is required.

- `web/index.html` contains the interface, search logic, bookmarks and optional on-device generation.
- `web/data.json` contains the revision notes, lecture metadata and timestamped keyword index.

The Python requirements, Docker Compose file and environment template at the repository root belong to an earlier backend design. The deployed app does not use them.
