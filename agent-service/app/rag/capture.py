"""兼容入口：实现已迁移到 app/core/capture.py

保留此模块是为了让既有导入路径（评测脚本、检索工具）无需改动。
新代码请直接从 app.core.capture 导入，避免为一个埋点钩子拖上向量库依赖。
"""

from app.core.capture import capture_contexts, record_contexts

__all__ = ["capture_contexts", "record_contexts"]
