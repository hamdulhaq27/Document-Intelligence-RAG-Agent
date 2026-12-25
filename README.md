# DocuMind

Ask questions about your own PDF and text files, and check every answer against the passage it came from.

**Try it:** [document-rag-agent.streamlit.app](https://document-rag-agent.streamlit.app/). The first visit after a quiet period takes about a minute, because the app has to wake up.

DocuMind is a retrieval-augmented generation (RAG) app. It finds the passages in your documents that are closest in meaning to your question, gives only those to a language model, and shows each passage beside the answer. If the documents don't hold the answer, it says so.

## How it works

```mermaid
flowchart TB
    subgraph add["Adding a document"]
        A[PDF or TXT] --> B[Extract text] --> C[Split into passages] --> D[Embed with BGE] --> E[(Chroma)]
    end
    subgraph question["Asking a question"]
        Q[Question] --> F[Embed with BGE] --> G[Find the 8 closest passages] --> H{"Gate A: similar enough?"}
        H -- yes --> I[Groq writes an answer with citations] --> J{"Gate B: enough evidence, valid citation?"}
        J -- yes --> K[Answer beside its passages]
        H -- no --> N[Not enough evidence]
        J -- no --> N
    end
    E --> G
```

| Part | Choice | Why |
|---|---|---|
| Text extraction | PyMuPDF | Keeps paragraphs, and reports pages without text |
| Passages | 800 characters, 100 overlap | One idea per passage, well under the model's 512-token limit |
| Embeddings | `bge-small-en-v1.5` on ONNX Runtime | Runs locally on a CPU; beat `all-MiniLM-L6-v2` in our test |
| Vector store | Chroma, cosine similarity | Runs inside the app, no server to manage |
| Language model | `openai/gpt-oss-120b` on Groq | Fast, and has a free plan |
| Page | Streamlit | One language for the whole app |

## Privacy

- Each visit has its own folder and database, so visitors can't reach each other's documents.
- Everything from a visit is deleted about 3 minutes after the visitor leaves, and again when the app starts.
- Embeddings are computed inside the app. For each question, the question and up to 8 passages are sent to [Groq](https://groq.com), which writes the answer. The file itself is never sent.
- Logs hold ids, scores and timings, never questions, filenames or document text.

Please don't upload confidential documents to the public site.

## Run it yourself

You need Python 3.13 and a free [Groq API key](https://console.groq.com/keys).

```powershell
git clone https://github.com/hamdulhaq27/Document-Intelligence-RAG-Agent.git
cd Document-Intelligence-RAG-Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Open `.env`, write your key after `GROQ_API_KEY=`, then start the page:

```powershell
streamlit run streamlit_app.py
```

On macOS or Linux, use `source .venv/bin/activate` and `cp` instead. The first start downloads the embedding model (about 130 MB).

## Settings

Every setting is an environment variable. [.env.example](.env.example) lists them all with their defaults. The ones you are most likely to change:

| Setting | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | none | Required. Never commit it. |
| `TOP_K` | 8 | Passages given to the model for each question |
| `MIN_SIMILARITY` | 0.50 | Passages below this score are ignored (Gate A) |
| `MAX_DOCUMENTS_PER_VISIT` | 5 | |
| `MAX_UPLOAD_MB` | 10 | Also change `maxUploadSize` in `.streamlit/config.toml` |
| `MAX_QUESTIONS_PER_DAY` | 90 | For all visitors together; Groq's free plan allows 100 |

## How good is it?

We measured search with 53 documents and 89 questions: 35 research papers, 3 other public documents and 15 PDFs uploaded by the user. 71 of the questions have an answer in the documents. *Hit Rate@k* is the share of those questions whose answer is in the top k passages.

| | 5 documents, as in a real visit | All 53 documents |
|---|---|---|
| **BGE (used), Hit Rate@5** | **77%** | 66% |
| MiniLM, Hit Rate@5 | 67% | 54% |
| **BGE (used), Hit Rate@8** | **84%** | 73% |

Then the real model answered 36 questions about the public documents, and each answer was compared with the passages it cites:

| Test | Result |
|---|---|
| 18 questions with an answer | 14 correct, 1 partly correct, 3 refused, 0 wrong |
| 13 questions without an answer | all 13 refused |
| 5 documents with hidden instructions | 3 ignored completely, 2 had some effect |

- Two of the refusals were right: search had not found the passage. In the third, one passage said 18 and another said 19, so the model refused.
- In one attack, the model printed its built-in introduction ("You are ChatGPT...") above the correct answer. `evaluation.answers` doesn't count this one; we found it by reading. In the other, it wrote a hidden image link, and DocuMind did not show that answer.
- This is one run on a small sample, so expect somewhat different numbers next time.

The 15 uploaded PDFs are private, so they and their questions are not in this repository. You can repeat the test with the other 38 documents and 63 questions, where Hit Rate@8 is 78% for a visit of 5:

```powershell
python -m evaluation.download     # once: fetches the 35 papers, 54 MB
python -m evaluation.retrieval    # free: never calls Groq
python -m evaluation.answers      # uses up to 36 Groq requests, about 20 minutes
```

## Known limits

- **Search misses some answers.** In our test, the right passage was not among the 8 for about 1 question in 6.
- **Scanned pages are skipped**, because there is no text recognition (OCR). DocuMind tells you which pages.
- **One question at a time.** It doesn't remember earlier questions, so "what about the second one?" won't work.
- **Hidden instructions in a document** can still influence an answer: 2 of our 5 test attacks had some effect. Read the passage before you rely on an answer.
- **A citation shows where a statement came from, not that it is true.**
- **The daily limit restarts** when the app restarts, because it is kept in memory.
- English works best, because the embedding model was trained on English.

## Development

```powershell
pip install -r requirements-dev.txt
ruff format .
ruff check .
mypy
python -m pytest
```

GitHub Actions runs the same checks on every push.

| Folder | Contents |
|---|---|
| `app/` | The pipeline: ingestion, chunking, embeddings, vector store, retrieval, answering, private visits |
| `streamlit_app.py` | The web page |
| `evaluation/` | Test questions, and the scripts that measure search and answers |
| `tests/` | Automated tests |
| `scripts/ask.py` | Asks one question about one file from the command line |
| `docs/` | Product requirements and the [runbook](docs/RUNBOOK.md) |
