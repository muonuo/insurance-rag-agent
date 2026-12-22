"""RAG 资源生命周期：导入子模块不连接 Milvus，由显式 init/close 管理"""

import importlib

import app.rag
import app.rag.runtime as runtime


def test_importing_rag_modules_does_not_initialize_milvus(monkeypatch):
    import langchain_milvus

    def boom(*args, **kwargs):
        raise AssertionError("导入 app.rag 时不应初始化 Milvus")

    monkeypatch.setattr(langchain_milvus, "Milvus", boom)
    monkeypatch.setattr(langchain_milvus, "BM25BuiltInFunction", boom)
    monkeypatch.setattr(runtime, "_embeddings", None)
    monkeypatch.setattr(runtime, "_vector_store", None)
    monkeypatch.setattr(runtime, "_retrieval_cache", None)
    monkeypatch.setattr(runtime, "_retriever", None)

    importlib.reload(app.rag)

    assert runtime._retriever is None
    assert runtime._vector_store is None


def test_init_rag_is_idempotent_and_close_releases_resources(monkeypatch):
    created = []

    class FakeClient:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeVectorStore:
        def __init__(self, **kwargs):
            self.client = FakeClient()
            created.append(self)

    class FakeRetriever:
        def __init__(self, vector_store, cache=None):
            self.vector_store = vector_store
            self.cache = cache

    class FakeCache:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    import langchain_milvus
    import langchain_ollama

    cache_module = importlib.import_module("app.rag.cache")
    retriever_module = importlib.import_module("app.rag.retriever")
    monkeypatch.setattr(langchain_milvus, "Milvus", FakeVectorStore)
    monkeypatch.setattr(
        langchain_milvus, "BM25BuiltInFunction", lambda **kwargs: object()
    )
    monkeypatch.setattr(
        langchain_ollama, "OllamaEmbeddings", lambda **kwargs: object()
    )
    monkeypatch.setattr(cache_module, "RetrievalCache", FakeCache)
    monkeypatch.setattr(retriever_module, "ParentChunkRetriever", FakeRetriever)
    monkeypatch.setattr(runtime, "_embeddings", None)
    monkeypatch.setattr(runtime, "_vector_store", None)
    monkeypatch.setattr(runtime, "_retrieval_cache", None)
    monkeypatch.setattr(runtime, "_retriever", None)

    first = runtime.init_rag()
    second = runtime.get_retriever()

    assert first is second
    assert len(created) == 1
    runtime.close_rag()
    assert created[0].client.closed is True
    assert runtime._retriever is None
    # 未初始化时关闭是空操作
    runtime.close_rag()
