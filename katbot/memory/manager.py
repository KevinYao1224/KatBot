"""向后兼容导出垫片：长期记忆逻辑已统一迁移至 `katbot.state.long_term`。"""

from ..state.long_term import LongTermMemoryState, MemoryManager

__all__ = ["LongTermMemoryState", "MemoryManager"]
