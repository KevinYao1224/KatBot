"""[状态域 3] 自主计划栈管理器（PlanStateManager）。

统一维护机器人自己记下的待办意图：新增、查询、到点巡检、标记完成/取消以及上下文格式化。
"""

from __future__ import annotations

import time

from ..store.db import KatBotDB
from ..store.models import PlanItem
from ..utils import format_relative_time


class PlanStateManager:
    """机器人自主计划栈状态管理器。"""

    def __init__(self, db: KatBotDB) -> None:
        self._db = db

    def add(
        self,
        content: str,
        *,
        delay_minutes: float | None = None,
        due_at: float | None = None,
        chat_id: str | None = None,
    ) -> PlanItem:
        resolved_due = due_at
        if resolved_due is None and delay_minutes is not None and delay_minutes > 0:
            resolved_due = time.time() + float(delay_minutes) * 60.0
        return self._db.add_plan(content.strip(), due_at=resolved_due, chat_id=chat_id)

    def list_pending(self, limit: int = 10) -> list[PlanItem]:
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
        """格式化为 Wake Observation 中的计划栏。"""
        items = plans if plans is not None else self.list_pending(limit=6)
        if not items:
            return ""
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
        return "【脑子里记着的小计划】\n" + "\n".join(lines)

    def format_list_for_tool(self, limit: int = 10, now: float | None = None) -> str:
        """格式化为 manage_plan(action='list') 工具输出。"""
        items = self.list_pending(limit=limit)
        if not items:
            return "目前脑子里没什么待办小计划。"
        current = now if now is not None else time.time()
        lines: list[str] = []
        for p in items:
            due_hint = ""
            if p.due_at:
                if p.due_at <= current:
                    due_hint = "（已到点）"
                else:
                    due_hint = f"（约 {int((p.due_at - current) // 60) + 1} 分钟后）"
            lines.append(
                f"- #{p.id} {p.content}{due_hint} [{format_relative_time(p.created_at, current)}记下]"
            )
        return "\n".join(lines)
