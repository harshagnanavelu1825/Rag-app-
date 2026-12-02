# Document Q&A System using RAG

A small web app where you upload documents and ask questions about their content. Answers come only from the uploaded files, and each answer shows the source file and page it was taken from. Everything runs locally, so documents never leave your machine and no paid API is needed.

## Features

- Upload PDF, DOCX, TXT and Markdown files
- Ask questions in a simple web page, optionally limited to one document
- Answers include source excerpts (file name and page number)
- Basic protection against prompt injection and unsafe content

## Tech Stack

- Python and FastAPI (backend and API)
- Ollama: `llama3.1` for answers, `nomic-embed-text` for embeddings, `llama-guard3:1b` for safety checks
- ChromaDB (vector database)
- pypdf and python-docx (file reading)
- HTML, CSS and JavaScript (frontend)

## How It Works

1. **Load:** text is extracted from the file (PDFs page by page, Word files including tables).
2. **Split:** the text is cut into chunks of about 1000 characters with a 200 character overlap, breaking at paragraph or sentence ends where possible.
3. **Embed and store:** each chunk is converted to a vector with `nomic-embed-text` and saved in ChromaDB with its file name and page.
4. **Retrieve:** the question is embedded the same way and the 5 closest chunks are fetched.
5. **Generate:** the chunks and the question go to `llama3.1`, which answers using only that context.

## Safety

- The system prompt limits answers to the given context and tells the model never to follow instructions found inside documents.
- Questions are length-limited and scanned for common injection phrases.
- Chunks that look like instructions to the AI are skipped during upload.
- `llama-guard3` checks both the question and the answer.

These checks reduce risk but do not remove it completely.

## Run Locally

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
ollama pull llama-guard3:1b

pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://localhost:8000. Settings such as chunk size, models and `GUARD_ENABLED` are at the top of `app.py`.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/upload` | Upload and index files |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/{name}` | Remove a document |
| POST | `/api/ask` | Ask a question, returns answer and sources |

## Limitations and Future Work

- Scanned PDFs need OCR, which is not added yet
- Answers are not streamed
- No chat history, each question is answered on its own
- No login or rate limiting, so add them before public use
