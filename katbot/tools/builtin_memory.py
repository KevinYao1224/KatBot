"""内置长期记忆、计划栈与渐进式 Skill 加载工具。"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from ..memory.manager import MemoryManager
from ..skills.manager import SkillManager
from ..store.db import KatBotDB
from ..utils import format_relative_time
from .registry import ToolBroker, ToolExecutionContext, ToolSpec

if TYPE_CHECKING:
    from ..memory.profiles import UserProfileManager


def register_memory_and_skill_tools(
    broker: ToolBroker,
    *,
    db: KatBotDB,
    memory: MemoryManager,
    skills: SkillManager,
    profiles: UserProfileManager | None = None,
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

    async def handle_check_person(args: dict[str, Any], _ctx: ToolExecutionContext) -> str:
        if profiles is None:
            return "当前未启用人物印象档案。"
        ref = str(args.get("name_or_id") or "").strip()
        if not ref:
            return "请提供要查看的人名、外号或 QQ 号。"
        prof = db.find_user_profile(ref)
        if prof is None:
            return f"暂时没有关于 '{ref}' 的人物档案，可能还不熟。"
        card = profiles.format_person_card(prof)
        query_terms = " ".join(
            dict.fromkeys(t for t in (prof.canonical_name, prof.last_nickname, prof.user_id) if t)
        )
        rel_mems = await memory.recall(query_terms, top_k=3)
        if rel_mems:
            card += "\n相关记忆：\n" + memory.format_memories_as_impressions(rel_mems)
        return card

    async def handle_update_person_impression(args: dict[str, Any], _ctx: ToolExecutionContext) -> str:
        if profiles is None:
            return "当前未启用人物印象档案。"
        ref = str(args.get("name_or_id") or "").strip()
        if not ref:
            return "请指明要更新印象的群友昵称或 QQ 号。"
        impression = args.get("impression")
        familiarity = args.get("familiarity")
        affinity_delta = args.get("affinity_delta")
        updated = profiles.update_impression(
            ref,
            impression=str(impression) if impression is not None else None,
            familiarity=str(familiarity) if familiarity is not None else None,
            affinity_delta=float(affinity_delta) if affinity_delta is not None else None,
        )
        if updated is None:
            return f"没找到名为 '{ref}' 的群友档案。"
        ev = profiles.evaluate_at_gate(updated.user_id)
        display_name = updated.canonical_name or updated.last_nickname or updated.user_id
        if updated.last_nickname and updated.last_nickname.casefold() != display_name.casefold():
            display_name = f"{display_name}（现名：{updated.last_nickname}）"
        return (
            f"已更新对 {display_name} 的印象（熟络度={updated.familiarity}，"
            f"好感={updated.affinity:+.2f}，当前@响应概率约 {ev.accept_prob:.0%}）。"
            "请自然继续，不要向对方播报你修改了他的好感度。"
        )

    async def handle_rename_person(args: dict[str, Any], _ctx: ToolExecutionContext) -> str:
        if profiles is None:
            return "当前未启用人物印象档案。"
        ref = str(args.get("name_or_id") or "").strip()
        new_name = str(args.get("new_name") or "").strip()
        if not ref or not new_name:
            return "需要同时提供目标群友当前称呼/昵称（name_or_id）以及新的唯一称呼（new_name）。"
        _ok, msg, _prof = profiles.rename_person(ref, new_name)
        return msg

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
                name="check_person",
                description="查看某位群友的个人印象档案（历史外号、熟络度、好感值、近期@频率与相关记忆）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {"type": "string", "description": "群友昵称、外号或 QQ 号"}
                    },
                    "required": ["name_or_id"],
                },
                handler=handle_check_person,
                core=True,
            ),
            ToolSpec(
                name="update_person_impression",
                description=(
                    "更新对某位群友的1-2句个人印象或微调好感修正值（affinity_delta ∈ [-0.35, +0.25]）。"
                    "如果觉得某人老爱无聊刷@没啥意思，可以顺手调低 affinity_delta（如 -0.2），以后程序会更高概率自动无视他的@；"
                    "觉得聊得有趣也可小幅调高。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {"type": "string", "description": "群友昵称或 QQ 号"},
                        "impression": {"type": "string", "description": "简短口语化的1-2句人物印象"},
                        "familiarity": {"type": "string", "enum": ["陌生", "眼熟", "熟络"]},
                        "affinity_delta": {
                            "type": "number",
                            "description": "好感变化量（负数为降好感/更易忽略其@，正数为升好感，范围 -0.35~+0.25）",
                        },
                    },
                    "required": ["name_or_id"],
                },
                handler=handle_update_person_impression,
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
            ToolSpec(
                name="rename_person",
                description=(
                    "修改某位群友的全局唯一固定称呼/外号（当原固定称呼过时、与大家平时叫的不符或容易和别人搞混时使用）。"
                    "新称呼必须与所有其他群友可区分，原称呼会自动保留在曾用名中。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {
                            "type": "string",
                            "description": "目标群友当前的固定称呼、当前群名片、曾用外号或 QQ 号",
                        },
                        "new_name": {
                            "type": "string",
                            "description": "要改成的新的全局唯一固定称呼或外号（建议简短自然，1~20字）",
                        },
                    },
                    "required": ["name_or_id", "new_name"],
                },
                handler=handle_rename_person,
                core=False,  # 隐藏按需工具：仅加载 person_naming Skill 后在当前 Session 解锁
            ),
        ]
    )
