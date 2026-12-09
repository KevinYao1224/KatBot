"""内置长期记忆、计划栈与渐进式 Skill 加载工具。"""

from __future__ import annotations

import time
from typing import Any

from ..memory.manager import MemoryManager
from ..skills.manager import SkillManager
from ..store.db import KatBotDB
from ..utils import format_relative_time
from .registry import ToolBroker, ToolExecutionContext, ToolSpec


def register_memory_and_skill_tools(
    broker: ToolBroker,
    *,
    db: KatBotDB,
    memory: MemoryManager,
    skills: SkillManager,
) -> None:
    """注册长期记忆查询/记录、计划管理以及 Skill 动态加载工具。"""

    async def handle_recall_memory(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            return "请给个想回忆的关键词或线索。"
        items = await memory.recall(query)
        return memory.format_memories_as_impressions(items)

    async def handle_note_impression(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        content = str(args.get("content") or "").strip()
        if not content:
            return "要记的印象不能为空。"
        category = str(args.get("category") or "fact").strip()
        keywords = str(args.get("keywords") or "").strip()
        importance = float(args.get("importance") or 0.65)
        ttl_days = float(args["ttl_days"]) if args.get("ttl_days") else None

        # 根据当前聚焦会话轻量化归类作用域（统一记忆池，不做私聊隔离）
        scope_type = str(args.get("scope_type") or "").strip()
        scope_id = "global"
        if ctx.focus_chat_id:
            if ctx.focus_chat_type == "private":
                scope_type = scope_type if scope_type in ("user", "self") else "user"
                scope_id = ctx.focus_chat_id.split(":", 1)[-1]
            else:
                scope_type = scope_type if scope_type in ("group", "user", "self") else "group"
                scope_id = ctx.focus_chat_id.split(":", 1)[-1] if scope_type == "group" else "global"
        else:
            scope_type = "self"

        await memory.anote_impression(
            content=content,
            scope_type=scope_type,
            scope_id=scope_id,
            category=category,
            keywords=keywords,
            importance=importance,
            ttl_days=ttl_days,
        )
        return "已经记在心里了（请自然继续聊天，不要向对方汇报“已记录”）。"

    async def handle_manage_plan(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        action = str(args.get("action") or "list").strip().lower()
        if action == "add":
            content = str(args.get("content") or "").strip()
            if not content:
                return "计划内容不能为空。"
            delay_min = args.get("delay_minutes")
            due_at = (time.time() + float(delay_min) * 60.0) if delay_min else None
            plan = db.add_plan(content, due_at=due_at, chat_id=ctx.focus_chat_id)
            return f"已放进自己的小计划里（编号 #{plan.id}）：{plan.content}"
        if action in ("done", "cancel") and args.get("plan_id"):
            status = "done" if action == "done" else "cancelled"
            db.update_plan_status(int(args["plan_id"]), status)
            return f"已将计划 #{args['plan_id']} 标记为 {status}。"

        plans = db.list_pending_plans(limit=10)
        if not plans:
            return "目前脑子里没什么待办小计划。"
        now = time.time()
        lines = []
        for p in plans:
            due_hint = ""
            if p.due_at:
                if p.due_at <= now:
                    due_hint = "（已到点）"
                else:
                    due_hint = f"（约 {int((p.due_at - now) // 60) + 1} 分钟后）"
            lines.append(f"- #{p.id} {p.content}{due_hint} [{format_relative_time(p.created_at, now)}记下]")
        return "\n".join(lines)

    async def handle_load_skill(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        skill_name = str(args.get("skill_name") or "").strip()
        skill = skills.get(skill_name)
        if skill is None:
            avail = ", ".join(s.name for s in skills.list_skills()) or "(暂无)"
            return f"没找到名为 '{skill_name}' 的技能。可用技能：{avail}"

        activated: list[str] = []
        for tool_name in skill.tools:
            if broker.has_tool(tool_name):
                ctx.active_dynamic_tools.add(tool_name)
                activated.append(tool_name)

        extra = f"\n\n[本轮已为你解锁专属工具：{', '.join(activated)}]" if activated else ""
        return f"=== 技能【{skill.name}】说明 ===\n{skill.instructions}{extra}"

    broker.register_many(
        [
            ToolSpec(
                name="recall_memory",
                description=(
                    "主动回忆长期记忆（比如以前聊过的人、梗、偏好、久远但印象深的事）。"
                    "当翻不到更早聊天记录、或想不起某人某事时调用。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "想回忆的关键词、人名或话题线索"}
                    },
                    "required": ["query"],
                },
                handler=handle_recall_memory,
                core=True,
            ),
            ToolSpec(
                name="note_impression",
                description="遇到确实值得长期记住的趣事、人设细节或约定时，顺手在心里记一笔（日常闲聊无需调用）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "一句自然简短的印象描述"},
                        "category": {
                            "type": "string",
                            "enum": ["fact", "preference", "episode", "meme", "relation"],
                        },
                        "keywords": {"type": "string", "description": "2-4个检索词"},
                        "importance": {"type": "number", "description": "重要度 0.1~1.0"},
                        "ttl_days": {"type": "number", "description": "若是短期事可填有效期天数"},
                    },
                    "required": ["content"],
                },
                handler=handle_note_impression,
                core=True,
            ),
            ToolSpec(
                name="manage_plan",
                description="管理自己脑子里的小计划（新增/查看/划掉，例如过半小时再去问某人某事）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "add", "done", "cancel"]},
                        "content": {"type": "string", "description": "action=add 时的计划内容"},
                        "delay_minutes": {
                            "type": "number",
                            "description": "action=add 时可选：大约多少分钟后提醒自己",
                        },
                        "plan_id": {"type": "integer", "description": "action=done/cancel 时的编号"},
                    },
                    "required": ["action"],
                },
                handler=handle_manage_plan,
                core=True,
            ),
            ToolSpec(
                name="load_skill",
                description="按需加载醒来目录中列出的某个 Skill 的详细说明，并解锁该技能附带的专属工具。",
                parameters={
                    "type": "object",
                    "properties": {
                        "skill_name": {"type": "string", "description": "技能名称"}
                    },
                    "required": ["skill_name"],
                },
                handler=handle_load_skill,
                core=True,
            ),
        ]
    )
