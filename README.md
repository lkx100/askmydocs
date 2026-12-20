# AskMyDocs

Chat with your own PDFs. Upload a document, then ask questions about it: the answers come
only from your documents, with numbered citations pointing to the passages they used.

**Try it:** https://askmydocs-hbjl.onrender.com — sign up with any email and password, upload a
PDF, wait until it says `ready`, then ask away. API docs: https://askmydocs-hbjl.onrender.com/docs

> Runs on free tiers: after 15 minutes without visitors the server sleeps, so the first page
> load can take about a minute. Please don't upload anything private.

## How it works

1. **Upload** a PDF. It is stored, and a background task extracts its text, splits it into
   overlapping chunks, and turns each chunk into an embedding (a vector) with Gemini.
2. **Ask** a question. It is embedded the same way, and Postgres (pgvector) finds the chunks
   closest to it, only among your own documents.
3. Those chunks go to Gemini with instructions to answer **only** from them and cite them.
   The question, the answer and its sources are saved to the chat.

Each user can ask 10 questions a minute and 200 a day. The app also keeps its own count of
the Gemini quota, so it slows down before Google starts refusing requests.

**Stack:** Python 3.14 · FastAPI · SQLAlchemy + Alembic · PostgreSQL + pgvector (Neon) ·
Google Gemini (`gemini-embedding-001`, Flash-Lite) · JWT auth · deployed on Render.

## Run it locally

You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.14 for you), a PostgreSQL
database with the **pgvector** extension, and optionally a Gemini API key.

```bash
git clone https://github.com/lkx100/askmydocs.git
cd askmydocs
uv sync

# A local Postgres with pgvector (Docker or Podman), or use a free Neon database instead
docker run -d --name askmydocs-db -e POSTGRES_PASSWORD=pw -e POSTGRES_DB=askmydocs \
  -p 5432:5432 pgvector/pgvector:pg18

cp .env.example .env   # then edit it, see below
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

Open http://localhost:8000 for the app, or http://localhost:8000/docs for the API.

### Settings (`.env`)

| Variable | What to put |
|---|---|
| `DATABASE_URL` | `postgresql://postgres:pw@localhost:5432/askmydocs` for the container above, or your Neon URL |
| `JWT_SECRET` | Any random string of 32+ characters: `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `GEMINI_API_KEY` | A free key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `LLM_PROVIDER` | `gemini` (default), or `fake` to run with **no key and no network** (answers just quote the closest passage) |

The rest of `.env.example` (upload size, rate limits, ...) is optional and documented there.

## API at a glance

All routes are under `/api/v1`; everything except signup and login needs
`Authorization: Bearer <token>`.

| Route | Does |
|---|---|
| `POST /auth/signup`, `POST /auth/login` | Create an account; log in to get a 30-minute token |
| `GET /users/me` | Who am I |
| `POST /documents` | Upload a PDF (max 10 MB); processing continues in the background |
| `GET /documents`, `GET /documents/{id}`, `DELETE /documents/{id}` | List, check status, delete |
| `POST /documents/{id}/reprocess` | Retry a document whose processing failed |
| `POST /chats`, `GET /chats` | Start a chat; list your chats |
| `POST /chats/{id}/messages` | Ask a question; get the answer with its sources |
| `GET /chats/{id}/messages` | The conversation so far |
