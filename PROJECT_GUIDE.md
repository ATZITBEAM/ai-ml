# Local AI/ML Chatbot (FastAPI + RAG + Supabase)

You asked for a **full AI/ML project** that works **without paid APIs** (no OpenAI), includes a **chatbot API**, has **RAG** (retrieval augmented generation), and stores every **question/answer in Supabase**.

This project does that by using:

- **FastAPI**: backend API
- **Ollama (local)**: runs an LLM on your machine for free
- **RAG with classic ML (TF‑IDF)**: vector search over your own docs (works on CPU, no GPU required)
- **Supabase**: store chat sessions/messages (and optional doc metadata)

---

## What I built (files)

- `main.py`: FastAPI app + routers
- `Router/chat.py`: `POST /chat` endpoint
- `services/llm_ollama.py`: local LLM client (calls Ollama HTTP)
- `services/rag_system.py`: classic-ML RAG retriever (TF‑IDF + cosine similarity)
- `services/chat_service.py`: combines RAG + LLM + Supabase logging
- `services/supabase_chat_store.py`: saves messages to Supabase tables
- `requirements.txt`: Python dependencies
- `.env.example`: safe env template (no secrets)

---

## 1) Install Ollama (local LLM)

1. Install Ollama for Windows.
2. Pull a small model (fast + good for learning):

```bash
ollama pull llama3.2:3b
```

3. Start Ollama (it runs a local server on `http://127.0.0.1:11434`).

You can change model via `.env`:

- `OLLAMA_MODEL=llama3.2:3b`

---

## 2) Create Supabase tables (schema)

Run this SQL in **Supabase SQL Editor**.

```sql
-- Chat sessions
create table if not exists public.chat_sessions (
  id uuid primary key,
  user_id text null,
  created_at timestamptz not null default now()
);

-- Messages (both user + assistant)
create table if not exists public.chat_messages (
  id uuid primary key,
  session_id uuid not null references public.chat_sessions(id) on delete cascade,
  user_id text null,
  role text not null check (role in ('user', 'assistant', 'system')),
  content text not null,
  sources jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now()
);

create index if not exists chat_messages_session_id_idx on public.chat_messages(session_id);
create index if not exists chat_messages_user_id_idx on public.chat_messages(user_id);
create index if not exists chat_messages_created_at_idx on public.chat_messages(created_at);

-- OPTIONAL: track documents you put into the knowledge base folder
create table if not exists public.rag_documents (
  id uuid primary key,
  path text not null unique,
  title text null,
  created_at timestamptz not null default now()
);
```

### Row Level Security (RLS)
If you keep RLS enabled, you must add policies. For learning/dev, many people start with RLS off for these tables.

---

## 3) Put docs for RAG (knowledge base)

Create this folder:

- `data/knowledge_base/`

Add files like:

- `data/knowledge_base/python_basics.md`
- `data/knowledge_base/my_notes.txt`

Only `.txt` and `.md` are indexed right now.

The index cache is written to:

- `data/rag_index/`

---

## 4) Python setup + run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the API

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- `http://127.0.0.1:8000/docs`

---

## 5) Chat API usage (payload + full request)

### Endpoint

- `POST /chat`

### Request JSON

```json
{
  "question": "Explain overfitting in machine learning with an example",
  "session_id": "2b50d0c2-2f4b-45c6-9a78-08b4e8da8d8c",
  "user_id": "demo-user-1",
  "use_rag": true,
  "top_k": 4
}
```

### Response JSON

```json
{
  "session_id": "2b50d0c2-2f4b-45c6-9a78-08b4e8da8d8c",
  "answer": "…",
  "sources": [
    {
      "source_id": "data/knowledge_base/python_basics.md#chunk=0",
      "source_path": "data/knowledge_base/python_basics.md",
      "score": 0.42
    }
  ]
}
```

### cURL example

```bash
curl -X POST "http://127.0.0.1:8000/chat" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What is gradient descent?\",\"use_rag\":true}"
```

---

## 6) How the “AI/ML” parts work (simple but real)

### RAG (Retrieval)
- Your docs are split into chunks.
- Each chunk is converted into a **TF‑IDF vector**.
- Your question is also vectorized.
- We compute **cosine similarity** and take the top \(k\) chunks.

### Generation
- We send a prompt to your **local LLM (Ollama)**.
- If retrieval found context, the prompt includes it as `Context:` and asks the assistant to cite sources.

### Storage (Supabase)
- Every request stores:
  - user message (role=`user`)
  - assistant answer (role=`assistant`)
  - `sources` JSON (what chunks were used)

---

## 7) Next upgrades (when you’re ready)

- Add streaming responses (`/chat/stream`) with Server-Sent Events.
- Add conversation memory (fetch previous messages from Supabase and include in prompt).
- Upgrade TF‑IDF to embeddings (SentenceTransformers / fastembed) for better retrieval quality.
- Add PDF ingestion + HTML ingestion.
- Add user authentication to `/chat` using Supabase JWT and enforce RLS policies.

