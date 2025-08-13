from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
import torch
import uvicorn
from typing import List, Union, Literal, Optional, Any, Dict, Tuple
import logging
from contextlib import asynccontextmanager
import gc
import numpy as np
import uuid
import time

# =========================
# Setup logging
# =========================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================
# Globals & constants
# =========================
# OpenAI-compatible embedding choices
EMBED_QWEN3 = "qwen3-embedding-0.6b"
EMBED_OPENAI_ALIAS = "text-embedding-3-small"  # alias -> qwen3
EMBED_RUBERT_FRIDA = "sergeyzh/rubert-mini-frida"

SUPPORTED_MODELS = [EMBED_QWEN3, EMBED_OPENAI_ALIAS, EMBED_RUBERT_FRIDA]

# Ollama-compatible embedding models we accept
OLLAMA_EMBED_MODELS = [EMBED_QWEN3, EMBED_OPENAI_ALIAS, EMBED_RUBERT_FRIDA]
# NOTE: We do NOT force dims for Ollama responses; always return native dims.

# Rerank model ids (external names expected in API)
RERANK_BERTA = EMBED_RUBERT_FRIDA  # keep external id the same
RERANK_QWEN3 = "qwen3-reranker-0.6b"           # external id
RERANK_QWEN3_HF = "Qwen/Qwen3-Reranker-0.6B"   # HF id
RERANK_DITY = "DiTy/cross-encoder-russian-msmarco"

# NEW: BGE rerankers
RERANK_BGE_M3 = "BAAI/bge-reranker-v2-m3"
RERANK_BGE_M3_ENRU = "qilowoq/bge-reranker-v2-m3-en-ru"

# Fixed size for the OpenAI alias only
OPENAI_ALIAS_DIM = 1024

# Device helper
def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

# =========================
# API Schemas
# =========================
class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: Literal[EMBED_QWEN3, EMBED_OPENAI_ALIAS, EMBED_RUBERT_FRIDA] = EMBED_QWEN3
    encoding_format: str = "float"
    dimensions: Optional[int] = None  # honored only for explicit models (not the OpenAI alias)

class EmbeddingData(BaseModel):
    object: str = "embedding"
    embedding: List[float]
    index: int

class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingData]
    model: str
    usage: dict

class OllamaEmbedRequest(BaseModel):
    model: str
    input: Union[str, List[str]]
    truncate: bool = True
    options: Optional[dict] = None
    keep_alive: Optional[str] = "5m"

class OllamaEmbedResponse(BaseModel):
    model: str
    embeddings: List[List[float]]
    total_duration: Optional[int] = None
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None

# --- Cohere-compatible Rerank ---
class CohereRerankRequest(BaseModel):
    # Support BERTA, Qwen3, DiTy, and NEW BGE rerankers
    model: Optional[Literal[
        RERANK_BERTA, RERANK_QWEN3, RERANK_DITY, RERANK_BGE_M3, RERANK_BGE_M3_ENRU
    ]] = RERANK_BERTA
    query: str
    documents: List[Union[str, Dict[str, Any]]]
    top_n: Optional[int] = None
    return_documents: Optional[bool] = True
    max_chunks_per_doc: Optional[int] = None  # accepted but unused

class CohereRerankResult(BaseModel):
    index: int
    relevance_score: float
    document: Optional[Any] = None

class CohereRerankResponse(BaseModel):
    id: str
    model: str
    results: List[CohereRerankResult]
    meta: dict = {"api_version": {"version": "1"}}

# =========================
# Helpers
# =========================
def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery: {query}'

def adjust_embedding_dimensions(embeddings: np.ndarray, target_dim: int) -> np.ndarray:
    current_dim = embeddings.shape[1]
    if current_dim == target_dim:
        return embeddings
    elif current_dim > target_dim:
        logger.info(f"Truncating embeddings {current_dim} -> {target_dim}")
        return embeddings[:, :target_dim]
    else:
        logger.info(f"Padding embeddings {current_dim} -> {target_dim}")
        padding = np.zeros((embeddings.shape[0], target_dim - current_dim))
        return np.concatenate([embeddings, padding], axis=1)

def extract_doc_texts(raw_docs: List[Any]) -> List[str]:
    out = []
    for d in raw_docs:
        if isinstance(d, str):
            out.append(d)
        elif isinstance(d, dict):
            if "text" in d and isinstance(d["text"], str):
                out.append(d["text"])
            else:
                out.append(str(d))
        else:
            out.append(str(d))
    return out

# =========================
# Single-Model Manager
# =========================
class ModelManager:
    """
    Ensures ONLY ONE model lives in memory at a time.
    Kinds:
      - embedding-qwen3
      - embedding-rubert
      - rerank-berta
      - rerank-qwen3
      - rerank-dity
      - rerank-bge-m3
      - rerank-bge-m3-enru
    """
    def __init__(self):
        self.device = pick_device()
        self.current_kind: Optional[str] = None

        # Embedders
        self.embedding_model: Optional[SentenceTransformer] = None
        self.embedding_model_name: Optional[str] = None  # which embedder is loaded

        # Rerankers (SentenceTransformer, CausalLM, CrossEncoder, Transformers CE)
        self.rerank_berta: Optional[SentenceTransformer] = None

        self.qwen3_tokenizer: Optional[AutoTokenizer] = None
        self.qwen3_model: Optional[AutoModelForCausalLM] = None
        self.qwen3_prefix_tokens: Optional[List[int]] = None
        self.qwen3_suffix_tokens: Optional[List[int]] = None
        self.qwen3_true_id: Optional[int] = None
        self.qwen3_false_id: Optional[int] = None
        self.qwen3_max_length: int = 8192

        self.rerank_dity: Optional[CrossEncoder] = None

        # NEW: BGE (Transformers CE)
        self.bge_tokenizer: Optional[AutoTokenizer] = None
        self.bge_model: Optional[AutoModelForSequenceClassification] = None
        self.bge_variant: Optional[str] = None  # RERANK_BGE_M3 or RERANK_BGE_M3_ENRU

    def _unload_all(self):
        self.embedding_model = None
        self.embedding_model_name = None

        self.rerank_berta = None

        self.qwen3_model = None
        self.qwen3_tokenizer = None
        self.qwen3_prefix_tokens = None
        self.qwen3_suffix_tokens = None
        self.qwen3_true_id = None
        self.qwen3_false_id = None

        self.rerank_dity = None

        self.bge_tokenizer = None
        self.bge_model = None
        self.bge_variant = None

        self.current_kind = None
        gc.collect()
        if torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    # ---------- Embedding loaders (each unloads others first) ----------
    def ensure_embedding_qwen3(self):
        if self.current_kind == "embedding-qwen3" and self.embedding_model is not None:
            return
        logger.info("Loading Qwen3 Embedding model (SentenceTransformer).")
        self._unload_all()
        torch.set_num_threads(4)
        self.embedding_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=self.device)
        if self.device == "mps":
            self.embedding_model = self.embedding_model.to(self.device)
        self.embedding_model_name = EMBED_QWEN3
        self.current_kind = "embedding-qwen3"
        logger.info("Qwen3 embedding ready.")

    def ensure_embedding_rubert(self):
        if self.current_kind == "embedding-rubert" and self.embedding_model is not None:
            return
        logger.info(f"Loading RuBERT/Frida embedder: {EMBED_RUBERT_FRIDA}")
        self._unload_all()
        self.embedding_model = SentenceTransformer(EMBED_RUBERT_FRIDA, device=self.device)
        if self.device == "mps":
            self.embedding_model = self.embedding_model.to(self.device)
        self.embedding_model_name = EMBED_RUBERT_FRIDA
        self.current_kind = "embedding-rubert"
        logger.info("RuBERT/Frida embedding ready.")

    # ---------- Reranker loaders ----------
    def ensure_rerank_berta(self):
        if self.current_kind == "rerank-berta" and self.rerank_berta is not None:
            return
        logger.info("Loading rerank model: sergeyzh/rubert-mini-frida (SentenceTransformer).")
        self._unload_all()
        self.rerank_berta = SentenceTransformer(RERANK_BERTA, device=self.device)
        if self.device == "mps":
            self.rerank_berta = self.rerank_berta.to(self.device)
        self.current_kind = "rerank-berta"
        logger.info("BERTA reranker ready.")

    def ensure_rerank_qwen3(self):
        if self.current_kind == "rerank-qwen3" and self.qwen3_model is not None:
            return
        logger.info(f"Loading rerank model: {RERANK_QWEN3_HF}")
        self._unload_all()
        self.qwen3_tokenizer = AutoTokenizer.from_pretrained(RERANK_QWEN3_HF, padding_side="left")
        self.qwen3_model = AutoModelForCausalLM.from_pretrained(RERANK_QWEN3_HF).eval()
        token_false_id = self.qwen3_tokenizer.convert_tokens_to_ids("no")
        token_true_id = self.qwen3_tokenizer.convert_tokens_to_ids("yes")
        self.qwen3_true_id = token_true_id
        self.qwen3_false_id = token_false_id
        prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
            "<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.qwen3_prefix_tokens = self.qwen3_tokenizer.encode(prefix, add_special_tokens=False)
        self.qwen3_suffix_tokens = self.qwen3_tokenizer.encode(suffix, add_special_tokens=False)
        self.current_kind = "rerank-qwen3"
        logger.info("Qwen3 reranker ready.")

    def ensure_rerank_dity(self):
        if self.current_kind == "rerank-dity" and self.rerank_dity is not None:
            return
        logger.info(f"Loading rerank model: {RERANK_DITY}")
        self._unload_all()
        self.rerank_dity = CrossEncoder(RERANK_DITY, max_length=512, device=self.device)
        self.current_kind = "rerank-dity"
        logger.info("DiTy cross-encoder reranker ready.")

    def ensure_rerank_bge(self, variant: str):
        assert variant in (RERANK_BGE_M3, RERANK_BGE_M3_ENRU)
        if self.current_kind in ("rerank-bge-m3", "rerank-bge-m3-enru") and self.bge_model is not None and self.bge_variant == variant:
            return
        logger.info(f"Loading BGE reranker: {variant}")
        self._unload_all()
        self.bge_tokenizer = AutoTokenizer.from_pretrained(variant)
        self.bge_model = AutoModelForSequenceClassification.from_pretrained(variant).eval()
        if self.device != "cpu":
            self.bge_model.to(self.device)
        self.bge_variant = variant
        self.current_kind = "rerank-bge-m3" if variant == RERANK_BGE_M3 else "rerank-bge-m3-enru"
        logger.info("BGE reranker ready.")

    # ---------- Qwen3 formatting & scoring ----------
    def qwen3_format_pair(self, instruction: str, query: str, doc: str) -> List[int]:
        if instruction is None:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        user = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"
        user_ids = self.qwen3_tokenizer.encode(user, add_special_tokens=False)
        seq = self.qwen3_prefix_tokens + user_ids + self.qwen3_suffix_tokens
        if len(seq) > self.qwen3_max_length:
            seq = seq[-self.qwen3_max_length:]
        return seq

    @torch.no_grad()
    def qwen3_score_batch(self, pairs: List[Tuple[str, str]], instruction: Optional[str]) -> List[float]:
        inputs = [self.qwen3_format_pair(instruction, q, d) for (q, d) in pairs]
        maxlen = max(len(x) for x in inputs)
        pad_id = self.qwen3_tokenizer.pad_token_id or self.qwen3_tokenizer.eos_token_id
        batch_ids = [([pad_id] * (maxlen - len(x)) + x) for x in inputs]
        input_ids = torch.tensor(batch_ids, device=self.qwen3_model.device)
        logits = self.qwen3_model(input_ids=input_ids).logits
        last_logits = logits[:, -1, :]
        true_vec = last_logits[:, self.qwen3_true_id]
        false_vec = last_logits[:, self.qwen3_false_id]
        stacked = torch.stack([false_vec, true_vec], dim=1)
        probs = torch.nn.functional.log_softmax(stacked, dim=1).exp()
        yes_probs = probs[:, 1]
        return yes_probs.detach().cpu().tolist()

    @torch.no_grad()
    def dity_score_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        scores = self.rerank_dity.predict([[q, d] for (q, d) in pairs])
        out = [float(max(0.0, min(1.0, s))) for s in scores.tolist()]
        return out

    @torch.no_grad()
    def bge_score_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """
        Transformers CE; outputs logits that we map to [0,1] with sigmoid,
        as recommended by BGE docs.
        """
        assert self.bge_model is not None and self.bge_tokenizer is not None
        tok = self.bge_tokenizer(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt")
        if self.device != "cpu":
            tok = {k: v.to(self.device) for k, v in tok.items()}
        logits = self.bge_model(**tok, return_dict=True).logits.view(-1).float()
        probs = torch.sigmoid(logits)
        return probs.detach().cpu().tolist()

model_manager = ModelManager()

# =========================
# FastAPI app
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up application...")
    yield
    logger.info("Shutting down application...")
    model_manager._unload_all()

app = FastAPI(
    title="Qwen3 Embedding API (M1 Optimized) with Ollama + Cohere Rerank (BERTA/Qwen3/DiTy/BGE)",
    version="1.4.0",
    lifespan=lifespan
)

# =========================
# Embedding text preprocessing (per model)
# =========================
def prepare_texts_for_embedding(model_name: str, texts: List[str]) -> List[str]:
    """
    Qwen3: add instruct wrapper for short queries/singletons.
    RuBERT/Frida: pass through (no instruct).
    """
    if model_name in (EMBED_QWEN3, EMBED_OPENAI_ALIAS):
        task_description = "Given a web search query, retrieve relevant passages that answer the query"
        out = []
        for t in texts:
            if len(t.split()) <= 20 or len(texts) == 1:
                out.append(get_detailed_instruct(task_description, t))
            else:
                out.append(t)
        return out
    else:
        return texts  # raw for RuBERT/Frida

# =========================
# Embeddings (OpenAI-compatible)
# =========================
@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest):
    try:
        # Load the correct embedder
        if request.model in (EMBED_QWEN3, EMBED_OPENAI_ALIAS):
            model_manager.ensure_embedding_qwen3()
            embedder_name = EMBED_QWEN3  # underlying
        elif request.model == EMBED_RUBERT_FRIDA:
            model_manager.ensure_embedding_rubert()
            embedder_name = EMBED_RUBERT_FRIDA
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported embedding model '{request.model}'.")

        st = model_manager.embedding_model
        texts = request.input if isinstance(request.input, list) else [request.input]
        logger.info(f"OpenAI API: Request for model: {request.model}, texts: {len(texts)}")

        processed_texts = prepare_texts_for_embedding(request.model, texts)

        with torch.no_grad():
            embeddings = st.encode(
                processed_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=32,
                convert_to_numpy=True
            )

        # Dimension policy:
        # - If alias 'text-embedding-3-small' -> ALWAYS 1024
        # - Else (explicit qwen3 or rubert/frida): keep native, unless user requested smaller via 'dimensions'
        if request.model == EMBED_OPENAI_ALIAS:
            embeddings = adjust_embedding_dimensions(embeddings, OPENAI_ALIAS_DIM)
        else:
            if request.dimensions and request.dimensions < embeddings.shape[1]:
                embeddings = embeddings[:, :request.dimensions]
                logger.info(f"Truncated embeddings to {request.dimensions} dims for model {request.model}")

        data = [EmbeddingData(embedding=e.tolist(), index=i) for i, e in enumerate(embeddings)]
        total_tokens = sum(len(t.split()) for t in texts)

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        return EmbeddingResponse(
            data=data,
            model=request.model,
            usage={"prompt_tokens": total_tokens, "total_tokens": total_tokens},
            object="list",
        )
    except Exception as e:
        logger.error(f"/v1/embeddings error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Embeddings (Ollama-compatible)
# =========================
@app.post("/api/embed", response_model=OllamaEmbedResponse)
async def ollama_embed(request: OllamaEmbedRequest):
    try:
        if request.model not in OLLAMA_EMBED_MODELS:
            raise HTTPException(status_code=400, detail=f"Model '{request.model}' not found. Available: {', '.join(OLLAMA_EMBED_MODELS)}")

        # Load embedder by requested model
        if request.model in (EMBED_QWEN3, EMBED_OPENAI_ALIAS):
            model_manager.ensure_embedding_qwen3()
            used_model_name = EMBED_QWEN3  # underlying
        elif request.model == EMBED_RUBERT_FRIDA:
            model_manager.ensure_embedding_rubert()
            used_model_name = EMBED_RUBERT_FRIDA

        st = model_manager.embedding_model

        start_time = time.time_ns()
        texts = request.input if isinstance(request.input, list) else [request.input]
        logger.info(f"Ollama API: model {request.model}, texts: {len(texts)}")

        processed_texts = prepare_texts_for_embedding(request.model, texts)

        load_start_time = time.time_ns()
        with torch.no_grad():
            embeddings = st.encode(
                processed_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=32,
                convert_to_numpy=True
            )

        # IMPORTANT: Ollama returns native dims (no forced 1024 here)
        end_time = time.time_ns()
        total_duration = end_time - start_time
        load_duration = load_start_time - start_time
        prompt_eval_count = sum(len(t.split()) for t in texts)

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        return OllamaEmbedResponse(
            model=request.model,
            embeddings=[e.tolist() for e in embeddings],
            total_duration=total_duration,
            load_duration=load_duration,
            prompt_eval_count=prompt_eval_count
        )
    except Exception as e:
        logger.error(f"/api/embed error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Model lists / tags
# =========================
@app.get("/v1/models")
async def list_models():
    # Expose embedders and rerankers
    return {
        "object": "list",
        "data": [
            {"id": EMBED_QWEN3, "object": "model", "created": 1234567890, "owned_by": "qwen"},
            {"id": EMBED_OPENAI_ALIAS, "object": "model", "created": 1234567890, "owned_by": "qwen-alias"},
            {"id": EMBED_RUBERT_FRIDA, "object": "model", "created": 1234567890, "owned_by": "sentence-transformers"},
            {"id": RERANK_BERTA, "object": "model", "created": 1234567890, "owned_by": "cohere-compatible"},
            {"id": RERANK_QWEN3, "object": "model", "created": 1234567890, "owned_by": "qwen3"},
            {"id": RERANK_DITY, "object": "model", "created": 1234567890, "owned_by": "sentence-transformers"},
            {"id": RERANK_BGE_M3, "object": "model", "created": 1234567890, "owned_by": "flagembedding"},
            {"id": RERANK_BGE_M3_ENRU, "object": "model", "created": 1234567890, "owned_by": "flagembedding"},
        ]
    }

@app.get("/api/tags")
async def ollama_list_models():
    # Advertise whichever embedder is currently loaded (keeps your prior behavior)
    models_list = []
    if model_manager.current_kind in ("embedding-qwen3", "embedding-rubert") and model_manager.embedding_model is not None:
        current = model_manager.embedding_model_name or EMBED_QWEN3
        details = {
            "format": "pytorch",
            "family": "qwen" if current == EMBED_QWEN3 else "rubert",
            "families": ["qwen"] if current == EMBED_QWEN3 else ["rubert"],
            "parameter_size": "0.6B" if current == EMBED_QWEN3 else "mini",
            "quantization_level": "none"
        }
        models_list = [{
            "name": current,
            "modified_at": "2024-01-01T00:00:00.000000Z",
            "size": 1200000000,
            "digest": f"mock_digest_for_{current.replace('/','_')}",
            "details": details
        }]
        # Also allow the alias to show up for Qwen3
        if current == EMBED_QWEN3:
            models_list.append({
                "name": EMBED_OPENAI_ALIAS,
                "modified_at": "2024-01-01T00:00:00.000000Z",
                "size": 1200000000,
                "digest": "mock_digest_for_text_embedding_3_small",
                "details": details
            })
    return {"models": models_list}

@app.post("/api/show")
async def ollama_show_model(request: dict):
    model_name = request.get("model")
    if model_name not in OLLAMA_EMBED_MODELS:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    # Try to infer native embedding length via a tiny encode if an embedder is loaded,
    # otherwise leave it out to avoid side-effects.
    emb_len = None
    if model_manager.current_kind in ("embedding-qwen3", "embedding-rubert") and model_manager.embedding_model is not None:
        test_embedding = model_manager.embedding_model.encode("test", normalize_embeddings=True)
        emb_len = int(test_embedding.shape[-1]) if hasattr(test_embedding, "shape") else None
    return {
        "modelfile": f"FROM {model_name}\n# Embedding Model",
        "parameters": "",
        "template": "",
        "details": {
            "parent_model": "",
            "format": "pytorch",
            "family": "qwen" if model_name in (EMBED_QWEN3, EMBED_OPENAI_ALIAS) else "rubert",
            "families": ["qwen"] if model_name in (EMBED_QWEN3, EMBED_OPENAI_ALIAS) else ["rubert"],
            "parameter_size": "0.6B" if model_name in (EMBED_QWEN3, EMBED_OPENAI_ALIAS) else "mini",
            "quantization_level": "none"
        },
        "model_info": {
            "general.architecture": "qwen" if model_name in (EMBED_QWEN3, EMBED_OPENAI_ALIAS) else "rubert",
            "embedding.length": emb_len if emb_len is not None else "native"
        }
    }

# =========================
# Health & memory
# =========================
@app.get("/health")
async def health_check():
    info = {"status": "healthy", "model_loaded": model_manager.current_kind is not None, "model_info": {}}
    if model_manager.current_kind in ("embedding-qwen3", "embedding-rubert") and model_manager.embedding_model is not None:
        device = pick_device()
        test_embedding = model_manager.embedding_model.encode("test", normalize_embeddings=True)
        info["model_info"] = {
            "kind": model_manager.current_kind,
            "device": device,
            "native_embedding_dim": int(len(test_embedding)),
            "dtype": "float16",
            "supported_models": SUPPORTED_MODELS,
            "underlying_model": model_manager.embedding_model_name
        }
    elif model_manager.current_kind == "rerank-berta" and model_manager.rerank_berta is not None:
        info["model_info"] = {"kind": "rerank-berta", "hf_id": RERANK_BERTA}
    elif model_manager.current_kind == "rerank-qwen3" and model_manager.qwen3_model is not None:
        info["model_info"] = {"kind": "rerank-qwen3", "hf_id": RERANK_QWEN3_HF}
    elif model_manager.current_kind == "rerank-dity" and model_manager.rerank_dity is not None:
        info["model_info"] = {"kind": "rerank-dity", "hf_id": RERANK_DITY}
    elif model_manager.current_kind in ("rerank-bge-m3", "rerank-bge-m3-enru") and model_manager.bge_model is not None:
        info["model_info"] = {"kind": model_manager.current_kind, "hf_id": model_manager.bge_variant}
    return info

@app.get("/memory")
async def memory_status():
    memory_info = {}
    if torch.backends.mps.is_available():
        memory_info["mps_allocated"] = f"{torch.mps.current_allocated_memory() / 1024 ** 3:.2f} GB"
        memory_info["mps_available"] = "Available"
    elif torch.cuda.is_available():
        memory_info["cuda_available"] = True
    else:
        memory_info["device"] = "CPU only"
    return memory_info

@app.get("/")
async def root():
    return {
        "message": "Qwen3 Embedding API (M1 Optimized) + Rerank (Cohere-compatible: BERTA / Qwen3 / DiTy / BGE)",
        "version": "1.4.0",
        "docs": "/docs",
        "apis": {
            "openai_compatible": {
                "endpoint": "/v1/embeddings",
                "supported_models": SUPPORTED_MODELS,
                "alias_fixed_dim": {EMBED_OPENAI_ALIAS: OPENAI_ALIAS_DIM}
            },
            "ollama_compatible": {
                "endpoint": "/api/embed",
                "supported_models": OLLAMA_EMBED_MODELS,
                "returns_native_dims": True
            },
            "cohere_compatible": {
                "endpoint": "/v1/rerank",
                "supported_models": [RERANK_BERTA, RERANK_QWEN3, RERANK_DITY, RERANK_BGE_M3, RERANK_BGE_M3_ENRU]
            }
        },
        "single_model_in_memory": True
    }

# =========================
# RERANK endpoint (Cohere-compatible)
# =========================
@app.post("/v1/rerank", response_model=CohereRerankResponse)
async def cohere_rerank(request: CohereRerankRequest):
    """
    Supports:
      - sergeyzh/rubert-mini-frida       -> SentenceTransformer; cosine sim w/ normalize
      - qwen3-reranker-0.6b              -> Qwen3 pipeline with yes/no logits
      - DiTy/cross-encoder-russian-msmarco-> CrossEncoder scores in [0,1]
      - BAAI/bge-reranker-v2-m3          -> Transformers CE, sigmoid-normalized to [0,1]
      - qilowoq/bge-reranker-v2-m3-en-ru -> Transformers CE, sigmoid-normalized to [0,1]
    """
    try:
        raw_docs = request.documents
        doc_texts = extract_doc_texts(raw_docs)
        if not doc_texts:
            raise HTTPException(status_code=400, detail="No documents provided.")
        top_n = request.top_n or len(doc_texts)

        if request.model == RERANK_QWEN3:
            model_manager.ensure_rerank_qwen3()
            pairs = [(request.query, d) for d in doc_texts]
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
            scores = model_manager.qwen3_score_batch(pairs, instruction)
            indexed = list(enumerate(scores))
            indexed.sort(key=lambda x: x[1], reverse=True)

            results = []
            for idx, score in indexed[:top_n]:
                item = {"index": idx, "relevance_score": float(score)}
                if request.return_documents:
                    item["document"] = raw_docs[idx]
                results.append(CohereRerankResult(**item))
            return CohereRerankResponse(id=str(uuid.uuid4()), model=RERANK_QWEN3, results=results)

        if request.model == RERANK_DITY:
            model_manager.ensure_rerank_dity()
            pairs = [(request.query, d) for d in doc_texts]
            scores = model_manager.dity_score_batch(pairs)
            indexed = list(enumerate(scores))
            indexed.sort(key=lambda x: x[1], reverse=True)
            results = []
            for idx, score in indexed[:top_n]:
                item = {"index": idx, "relevance_score": float(score)}
                if request.return_documents:
                    item["document"] = raw_docs[idx]
                results.append(CohereRerankResult(**item))
            return CohereRerankResponse(id=str(uuid.uuid4()), model=RERANK_DITY, results=results)

        if request.model in (RERANK_BGE_M3, RERANK_BGE_M3_ENRU):
            model_manager.ensure_rerank_bge(request.model)
            pairs = [(request.query, d) for d in doc_texts]
            scores = model_manager.bge_score_batch(pairs)
            indexed = list(enumerate(scores))
            indexed.sort(key=lambda x: x[1], reverse=True)
            results = []
            for idx, score in indexed[:top_n]:
                item = {"index": idx, "relevance_score": float(score)}
                if request.return_documents:
                    item["document"] = raw_docs[idx]
                results.append(CohereRerankResult(**item))
            return CohereRerankResponse(id=str(uuid.uuid4()), model=request.model, results=results)

        # Default/explicit BERTA path (SentenceTransformer cosine similarity)
        if request.model not in (None, RERANK_BERTA):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported rerank model '{request.model}'. Use '{RERANK_BERTA}', '{RERANK_QWEN3}', '{RERANK_DITY}', '{RERANK_BGE_M3}', or '{RERANK_BGE_M3_ENRU}'."
            )

        model_manager.ensure_rerank_berta()
        st = model_manager.rerank_berta
        with torch.no_grad():
            q_vec = st.encode(
                [request.query],
                prompt="search_query: ",
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=1,
                convert_to_numpy=True
            )[0]
            d_mat = st.encode(
                doc_texts,
                prompt="search_document: ",
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=64,
                convert_to_numpy=True
            )
        sims = (d_mat @ q_vec.T)  # cosine since normalized
        scores = ((sims + 1.0) / 2.0).tolist()  # map [-1,1] -> [0,1]

        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in indexed[:top_n]:
            item = {"index": idx, "relevance_score": float(score)}
            if request.return_documents:
                item["document"] = raw_docs[idx]
            results.append(CohereRerankResult(**item))

        return CohereRerankResponse(id=str(uuid.uuid4()), model=RERANK_BERTA, results=results)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/v1/rerank error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Main
# =========================
if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
