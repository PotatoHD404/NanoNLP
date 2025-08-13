# NanoNLP

[🇬🇧 Read in English](https://github.com/PotatoHD404/NanoNLP/blob/main/README.md)

🔗 **Репозиторий на GitHub:** [https://github.com/PotatoHD404/NanoNLP/](https://github.com/PotatoHD404/NanoNLP/)

> **Краткое описание:**  
> **NanoNLP** — небольшой сервис на FastAPI для эмбеддингов, реранкинга и (в будущем) лёгкого LLM-инференса с совместимыми API (OpenAI / Ollama / Cohere).

---

### Что это?

**NanoNLP** — небольшой сервис на FastAPI для:

* **Эмбеддингов** (совместимо с OpenAI и Ollama)
* **Реранкинга** (совместимо с Cohere)
* **В будущем**: лёгкий **LLM-инференс**

Сервис держит **только одну модель в памяти** одновременно — экономит ресурсы.

### Поддерживаемые модели

**Эмбеддинги**

* `qwen3-embedding-0.6b`
* `text-embedding-3-small` (алиас → под капотом Qwen3, фиксированные 1024 измерения)
* `sergeyzh/rubert-mini-frida`

**Реранкеры**

* `sergeyzh/rubert-mini-frida` (SentenceTransformer + косинус → \[0,1])
* `qwen3-reranker-0.6b` (вероятность ответа **yes/no**)
* `DiTy/cross-encoder-russian-msmarco` (CrossEncoder → \[0,1])
* `BAAI/bge-reranker-v2-m3` (Transformers CE, сигмоида → \[0,1])
* `qilowoq/bge-reranker-v2-m3-en-ru` (EN/RU, сигмоида → \[0,1])

### Политика размерности

* Для алиаса **`text-embedding-3-small`** размер **строго 1024**.
* Для явных моделей (qwen3/rubert) — **нативная размерность**, можно **усечь** через `dimensions` (только в OpenAI-роуте).
* **Ollama-роут** всегда возвращает **нативную размерность**.

### Выбор устройства

Автовыбор: **MPS** (Apple Silicon) → **CUDA** → **CPU**.

---

## Быстрый старт

```bash
# Python 3.10+
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install fastapi uvicorn "sentence-transformers>=3.0.0" "transformers>=4.41.0" torch numpy

uvicorn server:app --host 0.0.0.0 --port 8000
# Документация: http://localhost:8000/docs
```

---

## API

### Корень

* `GET /` — базовая информация.

### Здоровье и память

* `GET /health` — статус и сведения о текущей модели.
* `GET /memory` — краткий отчёт по устройству/памяти.

### Списки моделей

* `GET /v1/models` — список в стиле OpenAI (эмбеддеры и реранкеры).
* `GET /api/tags` — список в стиле Ollama (текущий эмбеддер).
* `POST /api/show` — инфо о модели (Ollama-формат):

  ```json
  { "model": "qwen3-embedding-0.6b" }
  ```

### Эмбеддинги (совместимо с OpenAI)

* `POST /v1/embeddings`

  * Пример запроса:

    ```json
    {
      "input": ["hello world", "привет мир"],
      "model": "text-embedding-3-small",
      "encoding_format": "float",
      "dimensions": 1024
    }
    ```
  * Примечания:

    * Для `text-embedding-3-small` размер **всегда 1024**.
    * Для явных моделей можно **усечь** размер через `dimensions`.
    * Для Qwen3/алиаса применяется **инструкционный префикс** для коротких запросов.

**cURL:**

```bash
curl -X POST http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["hello world", "тестовый запрос"],
    "model": "text-embedding-3-small"
  }'
```

### Эмбеддинги (совместимо с Ollama)

* `POST /api/embed`

  * Пример:

    ```json
    {
      "model": "qwen3-embedding-0.6b",
      "input": ["hello world", "привет мир"],
      "truncate": true,
      "options": null,
      "keep_alive": "5m"
    }
    ```
  * **Всегда нативная размерность.**

**cURL:**

```bash
curl -X POST http://localhost:8000/api/embed \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-embedding-0.6b",
    "input": ["hello world", "ещё пример"]
  }'
```

### Реранкинг (совместимо с Cohere)

* `POST /v1/rerank`

  * Пример:

    ```json
    {
      "model": "BAAI/bge-reranker-v2-m3",
      "query": "лучшее кафе в москве",
      "documents": [
        "Кафе Пушкин — легендарное место.",
        {"text": "Double B Coffee — спешиалти зерно."}
      ],
      "top_n": 2,
      "return_documents": true
    }
    ```

**cURL (BGE):**

```bash
curl -X POST http://localhost:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "BAAI/bge-reranker-v2-m3",
    "query": "лучшее кафе в москве",
    "documents": ["Кафе Пушкин — легендарное место.", {"text": "Double B Coffee — спешиалти зерно."}],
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
    "documents": ["FastAPI — современный веб-фреймворк.", "Hadoop — для batch-задач big data."],
    "top_n": 2
  }'
```

**cURL (По умолчанию = BERTA):**

```bash
curl -X POST http://localhost:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "vector databases",
    "documents": ["Weaviate ...", "Postgres pgvector ...", "MongoDB Atlas Vector Search ..."]
  }'
```

---

## Дизайн

* **Один менеджер моделей** → одна модель в памяти.
* Qwen3-реранкер читает **логиты последнего токена** для `yes`/`no`.
* Инструкционный префикс помогает коротким запросам для эмбеддингов.
* Инференс LLM легко добавить поверх существующих слотов в `ModelManager`.

---

## План

* [ ] Минимальный эндпоинт инференса LLM
* [ ] Простой rate-limit / ключи
* [ ] Dockerfile и CI
* [ ] Стриминг ответов
