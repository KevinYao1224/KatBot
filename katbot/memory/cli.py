"""向后兼容导出垫片：记忆与状态 CLI 已统一迁移至 `katbot.state.cli`。"""

from ..state.cli import (
    clear_memory_data,
    export_memory_data,
    import_memory_data,
    run_memory_cli,
)

__all__ = [
    "clear_memory_data",
    "export_memory_data",
    "import_memory_data",
    "run_memory_cli",
]
