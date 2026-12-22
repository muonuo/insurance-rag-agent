"""RAG 包入口：只导出资源生命周期接口，导入时不连接 Milvus/Redis。

在线检索资源由应用生命周期（app.main.lifespan）显式初始化与关闭；
入库脚本（scripts/ingest_rag.py）自行创建入库所需的 Pipeline。
"""

from app.rag.runtime import close_rag, get_retriever, init_rag

__all__ = ["init_rag", "get_retriever", "close_rag"]
