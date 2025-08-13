# NanoNLP

[🇷🇺 Russian documentation](https://github.com/PotatoHD404/NanoNLP/blob/main/README.ru.md)

🔗 **GitHub Repository:** [https://github.com/PotatoHD404/NanoNLP/](https://github.com/PotatoHD404/NanoNLP/)

> **Brief description:**  
> **NanoNLP** — a tiny FastAPI service for embeddings, reranking, and (future) lightweight LLM inference with OpenAI/Ollama/Cohere-style endpoints.

### What is this?

**NanoNLP** is a small FastAPI microservice that serves:

* **Embeddings** (OpenAI-compatible + Ollama-compatible)
* **Reranking** (Cohere-compatible)
* **Future**: plug-in **LLM inference** (hooks/structure already in place)

It keeps **only one model in memory** at a time to stay lightweight.

### Supported models

**Embeddings**

* `qwen3-embedding-0.6b`
* `text-embedding-3-small` (alias → uses Qwen3 under the hood, fixed 1024 dims)
* `sergeyzh/rubert-mini-frida`

**Rerankers**

* `sergeyzh/rubert-mini-frida` (cosine sim over ST embeddings)
* `qwen3-reranker-0.6b` (Qwen3 yes/no probability trick)
* `DiTy/cross-encoder-russian-msmarco` (CrossEncoder scores → \[0,1])
* `BAAI/bge-reranker-v2-m3` (Transformers CE, sigmoid → \[0,1])
* `qilowoq/bge-reranker-v2-m3-en-ru` (same as above, EN/RU)

### Dimensionality policy

* For **OpenAI alias** `text-embedding-3-small`: embeddings are **always 1024-d**.
* For **explicit models** (`qwen3-embedding-0.6b`, `sergeyzh/rubert-mini-frida`): return **native dims**. You can truncate with `dimensions` (OpenAI route only).
* **Ollama route** always returns **native dims** (no forced size).

### Device selection

Auto-picks **MPS** (Apple Silicon) → **CUDA** → **CPU**.

---

## Quickstart

```bash
# Python 3.10+
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install fastapi uvicorn "sentence-transformers>=3.0.0" "transformers>=4.41.0" torch numpy
# (Optional) For Apple M-series: pip install torch --index-url https://download.pytorch.org/whl/cpu

# Run
uvicorn server:app --host 0.0.0.0 --port 8000
# Docs: http://localhost:8000/docs
```

---

## API

### Root

* `GET /`

  * Basic info and advertised endpoints.

### Health & Memory

* `GET /health` – status, current model kind, native dims, etc.
* `GET /memory` – simple device/memory report.

### Model Listings

* `GET /v1/models` – OpenAI-style list (embedders + rerankers).
* `GET /api/tags` – Ollama-style list (advertises currently loaded embedder).
* `POST /api/show` – Ollama-style model info:

  ```json
  { "model": "qwen3-embedding-0.6b" }
  ```

### Embeddings (OpenAI-compatible)

* `POST /v1/embeddings`

  * Request:

    ```json
    {
      "input": ["hello world", "привет мир"],
      "model": "text-embedding-3-small",
      "encoding_format": "float",
      "dimensions": 1024
    }
    ```
  * Notes:

    * If `model` is `text-embedding-3-small`, dims are **forced to 1024**.
    * If `model` is explicit (qwen3/rubert), `dimensions` can **truncate** (no padding).
    * This route **adds instruct wrapper** for short queries when using Qwen3/alias.

**cURL:**

```bash
curl -X POST http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["hello world", "test query"],
    "model": "text-embedding-3-small"
  }'
```

### Embeddings (Ollama-compatible)

* `POST /api/embed`

  * Request:

    ```json
    {
      "model": "qwen3-embedding-0.6b",
      "input": ["hello world", "привет мир"],
      "truncate": true,
      "options": null,
      "keep_alive": "5m"
    }
    ```
  * Notes:

    * Returns **native dims** (no forced size).
    * Uses same instruct wrapper logic for Qwen3/alias.

**cURL:**

```bash
curl -X POST http://localhost:8000/api/embed \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-embedding-0.6b",
    "input": ["hello world", "another sample"]
  }'
```

### Reranking (Cohere-compatible)

* `POST /v1/rerank`

  * Request:

    ```json
    {
      "model": "BAAI/bge-reranker-v2-m3",
      "query": "best cafe in moscow",
      "documents": [
        "Cafe Pushkin is a legendary spot.",
        {"text": "Double B Coffee has specialty beans."},
        {"id": 3, "text": "Some random unrelated sentence."}
      ],
      "top_n": 2,
      "return_documents": true
    }
    ```
  * Model behaviors:

    * **`sergeyzh/rubert-mini-frida`**: SentenceTransformer embed + cosine → \[0,1]
    * **`qwen3-reranker-0.6b`**: formats (Instruct/Query/Document) → **yes/no** probability
    * **`DiTy/cross-encoder-russian-msmarco`**: CrossEncoder scores → \[0,1]
    * **`BAAI/bge-reranker-v2-m3`** & **`qilowoq/bge-reranker-v2-m3-en-ru`**: Transformers CE logits → **sigmoid** → \[0,1]

**cURL (BGE):**

```bash
curl -X POST http://localhost:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "BAAI/bge-reranker-v2-m3",
    "query": "best cafe in moscow",
    "documents": ["Cafe Pushkin is a legendary spot.", {"text": "Double B Coffee has specialty beans."}],
    "top_n": 2,
    "return_documents": true
  }'
```

**cURL (Qwen3 yes/no):**

```bash
curl -X POST http://localhost:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-reranker-0.6b",
    "query": "python web frameworks",
    "documents": ["FastAPI is a modern web framework.", "Hadoop is for big data batches."],
    "top_n": 2
  }'
```

**cURL (Default = BERTA)**

```bash
curl -X POST http://localhost:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "vector databases",
    "documents": ["Weaviate ...", "Postgres pgvector ...", "MongoDB Atlas Vector Search ..."]
  }'
```

---

## Design choices

* **Single-model manager** loads **one** model at a time (frees GPU/MPS/CPU RAM on swap).
* Qwen3 reranker uses a **system/user prompt template** and reads the **final token logits** for `yes`/`no`.
* **Instruction wrapper** is applied to short/single queries for embeddings (Qwen3/alias) to improve search use-cases.
* Future **LLM inference**: the `ModelManager` scaffolding (tokenizer/model slots) is ready to add a small causal LM.

---

## Roadmap

* [ ] Minimal **LLM inference** endpoint (`/v1/chat` or `/v1/generate`)
* [ ] Simple **rate limiting** / API key
* [ ] Dockerfile & CI
* [ ] Streaming for rerank/inference
