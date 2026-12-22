"""RAG 在线检索资源的生命周期管理。

导入 app.rag 或其子模块不再产生连接外部服务的副作用：
- 在线服务由 FastAPI lifespan 在启动时调用 init_rag()、关闭时调用 close_rag()
- 评测脚本等独立入口在真正需要检索前显式调用 init_rag()
- 只导入缓存、模型、上下文捕获等子模块时，不依赖 Milvus
"""

import threading
from typing import Any

_lock = threading.Lock()
_embeddings: Any | None = None
_vector_store: Any | None = None
_retrieval_cache: Any | None = None
_retriever: Any | None = None


def init_rag() -> Any:
    """初始化在线检索资源（幂等），返回 ParentChunkRetriever 实例。"""

    global _embeddings, _vector_store, _retrieval_cache, _retriever
    if _retriever is not None:
        return _retriever

    with _lock:
        if _retriever is not None:
            return _retriever

        from langchain_milvus import BM25BuiltInFunction, Milvus
        from langchain_ollama import OllamaEmbeddings

        from app.core.config import settings
        from app.rag.cache import RetrievalCache
        from app.rag.retriever import ParentChunkRetriever

        embeddings = OllamaEmbeddings(
            model="qwen3-embedding:0.6b",
            dimensions=1024,
        )
        vector_store = Milvus(
            embedding_function=embeddings,
            collection_name="insurance_collection",
            builtin_function=BM25BuiltInFunction(
                analyzer_params={"type": "chinese"}
            ),
            vector_field=["dense", "sparse"],
            connection_args={"uri": settings.rag.milvus_url},
            auto_id=True,
        )
        # 检索缓存惰性连接 Redis；故障直通检索
        retrieval_cache = RetrievalCache(
            url=settings.rag.cache_redis_url,
            ttl=settings.rag.cache_ttl,
            enabled=settings.rag.cache_enabled,
        )
        retriever = ParentChunkRetriever(vector_store, cache=retrieval_cache)

        _embeddings = embeddings
        _vector_store = vector_store
        _retrieval_cache = retrieval_cache
        _retriever = retriever
        return retriever


def get_retriever() -> Any:
    """取在线检索器；尚未初始化时按需初始化（正常由 lifespan 预热）。"""

    if _retriever is None:
        return init_rag()
    return _retriever


def close_rag() -> None:
    """关闭在线检索资源；未初始化或重复关闭均为空操作。"""

    global _embeddings, _vector_store, _retrieval_cache, _retriever
    vector_store = _vector_store
    _embeddings = None
    _vector_store = None
    _retrieval_cache = None
    _retriever = None
    if vector_store is not None:
        vector_store.client.close()
