"""[状态域 3] 自主中期记忆笔记板（PlanStateManager / MidTermBoardManager）。

定位：位于「短期交接（上轮摘要+原话尾巴）」与「长期记忆库（按需 RAG）」之间的**中期工作记忆栏**。
- 由模型自主写入与删除条目，**不强制要求设定唤醒时间**（可选 `delay_minutes` 兼作定时提醒）；
- 严格限制总条数（默认 6 条）与总字数（默认 180 字），直接注入醒来上下文且几乎零额外 Token 成本；
- 容量已满时拒绝写入，要求模型先删掉旧条目（删除时可选择“沉淀进长期记忆”或“直接忘掉”）。
"""

from __future__ import annotations

import time

from ..config import MemoryConfig
from ..store.db import KatBotDB
from ..store.models import PlanItem
from ..utils import format_relative_time


class PlanStateManager:
    """自主中期记忆笔记板与可选定时计划管理器（向后兼容旧 PlanStateManager 接口）。"""

    def __init__(self, db: KatBotDB, memory_cfg: MemoryConfig | None = None) -> None:
        self._db = db
        self._cfg = memory_cfg or MemoryConfig()

    @property
    def max_items(self) -> int:
        return max(1, int(self._cfg.board_max_items))

    @property
    def max_total_chars(self) -> int:
        return max(40, int(self._cfg.board_max_total_chars))

    @property
    def max_item_chars(self) -> int:
        return max(15, int(self._cfg.board_max_item_chars))

    def get_item(self, plan_id: int) -> PlanItem | None:
        return self._db.get_plan(plan_id)

    def get_usage(self, items: list[PlanItem] | None = None) -> dict[str, int]:
        active = items if items is not None else self.list_pending(limit=self.max_items + 20)
        used_chars = sum(len(p.content) for p in active)
        return {
            "count": len(active),
            "max_items": self.max_items,
            "chars": used_chars,
            "max_total_chars": self.max_total_chars,
            "remaining_chars": max(0, self.max_total_chars - used_chars),
        }

    def add(
        self,
        content: str,
        *,
        delay_minutes: float | None = None,
        due_at: float | None = None,
        chat_id: str | None = None,
    ) -> PlanItem:
        """程序级直接写入条目（供状态包导入或测试使用，不触发容量拒绝）。"""
        resolved_due = due_at
        if resolved_due is None and delay_minutes is not None and delay_minutes > 0:
            resolved_due = time.time() + float(delay_minutes) * 60.0
        return self._db.add_plan(content.strip(), due_at=resolved_due, chat_id=chat_id)

    def add_note(
        self,
        content: str,
        *,
        delay_minutes: float | None = None,
        due_at: float | None = None,
        chat_id: str | None = None,
    ) -> tuple[bool, str, PlanItem | None]:
        """模型工具写入中期笔记板：严格校验单条字数、总条数与总字数，满额时拒绝并提示先删后写。"""
        clean = " ".join((content or "").strip().split())
        if not clean:
            return False, "笔记内容不能为空。", None
        if len(clean) > self.max_item_chars:
            return (
                False,
                f"单条笔记过长（{len(clean)} 字 > 上限 {self.max_item_chars} 字），请压缩成更精炼的一句话再写。",
                None,
            )

        active = self.list_pending(limit=self.max_items + 20)
        usage = self.get_usage(active)
        if usage["count"] >= self.max_items or (usage["chars"] + len(clean)) > self.max_total_chars:
            cur_list = "\n".join(f"- #{p.id} ({len(p.content)}字) {p.content}" for p in active)
            return (
                False,
                (
                    f"中期笔记板已满（当前 {usage['count']}/{usage['max_items']} 条，"
                    f"{usage['chars']}/{usage['max_total_chars']} 字；新条目需 {len(clean)} 字）。\n"
                    "请先用 memory(action='remove', note_id=...) 删掉至少一条旧条目（可设 promote=true 沉淀进长期记忆，或直接忘掉），再写入新内容。\n"
                    f"当前笔记板条目：\n{cur_list}"
                ),
                None,
            )

        item = self.add(clean, delay_minutes=delay_minutes, due_at=due_at, chat_id=chat_id)
        new_usage = self.get_usage([*active, item])
        due_part = f"（{int(round(delay_minutes))} 分钟后提醒）" if delay_minutes and delay_minutes > 0 else ""
        return (
            True,
            (
                f"已写入中期笔记板（#{item.id}）：{item.content}{due_part} "
                f"[容量 {new_usage['count']}/{new_usage['max_items']} 条 · {new_usage['chars']}/{new_usage['max_total_chars']} 字]"
            ),
            item,
        )

    def remove_note(self, plan_id: int, *, status: str = "done") -> PlanItem | None:
        item = self._db.get_plan(plan_id)
        if item is None:
            return None
        self._db.update_plan_status(plan_id, status)
        item.status = status
        return item

    def list_pending(self, limit: int = 20) -> list[PlanItem]:
        return self._db.list_pending_plans(limit=limit)

    def list_all(self, limit: int = 500) -> list[PlanItem]:
        return self._db.list_all_plans(limit=limit)

    def get_due(self, now: float | None = None) -> list[PlanItem]:
        return self._db.get_due_plans(now)

    def mark_status(self, plan_id: int, status: str) -> None:
        self._db.update_plan_status(plan_id, status)

    def format_wake_section(
        self, plans: list[PlanItem] | None = None, now: float | None = None
    ) -> str:
        """格式化为 Wake Observation 中的中期记忆笔记板栏目（低开销常驻注入）。"""
        items = plans if plans is not None else self.list_pending(limit=self.max_items)
        if not items:
            return ""
        usage = self.get_usage(items)
        current = now if now is not None else time.time()
        lines: list[str] = []
        for p in items:
            due_tag = ""
            if p.due_at:
                if p.due_at <= current:
                    due_tag = " [已到点]"
                else:
                    due_tag = f" [约{int((p.due_at - current) // 60) + 1}分钟后]"
            lines.append(f"- #{p.id} {p.content}{due_tag}")
        return (
            f"【中期记忆笔记板（你自主维护，当前 {usage['count']}/{usage['max_items']} 条 · "
            f"{usage['chars']}/{usage['max_total_chars']} 字；满额需先删再写，删时可转存长期记忆）】\n"
            + "\n".join(lines)
        )

    def format_list_for_tool(self, limit: int = 20, now: float | None = None) -> str:
        """格式化为 manage_notes(action='list') 工具输出。"""
        items = self.list_pending(limit=limit)
        usage = self.get_usage(items)
        header = (
            f"中期记忆笔记板（{usage['count']}/{usage['max_items']} 条 · "
            f"{usage['chars']}/{usage['max_total_chars']} 字，剩余 {usage['remaining_chars']} 字）："
        )
        if not items:
            return f"{header}\n(目前空着，可以随时记下近期在意的事或可选定时提醒)"
        current = now if now is not None else time.time()
        lines: list[str] = [header]
        for p in items:
            due_hint = ""
            if p.due_at:
                if p.due_at <= current:
                    due_hint = "（已到点）"
                else:
                    due_hint = f"（约 {int((p.due_at - current) // 60) + 1} 分钟后）"
            lines.append(
                f"- #{p.id} ({len(p.content)}字) {p.content}{due_hint} [{format_relative_time(p.created_at, current)}记下]"
            )
        return "\n".join(lines)


# 语义别名
MidTermBoardManager = PlanStateManager
