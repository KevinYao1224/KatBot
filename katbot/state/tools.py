"""由统一状态模块（BotState）向 ToolBroker 暴露的状态类核心工具。

Core Tools（直接注册为常驻工具）：
- `memory`：检索长期记忆（FTS5 + 语义向量混合检索）
- `note_impression`：主动写入长期记忆（支持 `people` / `about_nickname` 锚定群友 `user_id`）
- `check_person` / `update_person_impression` / `rename_person`：查看与维护群友档案、印象、好感与固定称呼
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..tools.registry import ToolBroker, ToolExecutionContext, ToolSpec

if TYPE_CHECKING:
    from .manager import BotState


def register_state_tools(broker: ToolBroker, state: BotState) -> None:
    """向 ToolBroker 注册所有由 BotState 提供的状态读写工具。"""

    def _resolve_memory_scope(
        *,
        about_nickname: str = "",
        raw_scope_type: str = "",
        chat_id: str | None = None,
        chat_type: str | None = None,
        keywords: str = "",
    ) -> tuple[str, str, str]:
        """解析记忆归属作用域：优先按 about_nickname 绑定群友 user:<uid>，其次按会话回退。"""
        kw = (keywords or "").strip()
        about = (about_nickname or "").strip()
        if about:
            prof = state.people.find(about)
            if prof is not None:
                cname = prof.canonical_name or prof.last_nickname or prof.user_id
                if cname and cname not in kw:
                    kw = f"{cname} {kw}".strip()
                return "user", prof.user_id, kw

        sc = (raw_scope_type or "").strip()
        if chat_id:
            ctype = chat_type or ("group" if chat_id.startswith("group:") else "private")
            if ctype == "private":
                sc = sc if sc in ("user", "self") else "user"
                return sc, (chat_id.split(":", 1)[-1] if sc == "user" else "global"), kw
            sc = sc if sc in ("group", "user", "self") else "group"
            return sc, (chat_id.split(":", 1)[-1] if sc == "group" else "global"), kw
        return "self", "global", kw

    async def handle_recall_memory(args: dict[str, Any], _ctx: ToolExecutionContext) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            return "请给个想回忆的关键词或线索。"
        items = await state.long_term.recall(query)
        return state.long_term.format_memories_as_impressions(items)

    async def handle_note_impression(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        content = str(args.get("content") or "").strip()
        if not content:
            return "要记的印象不能为空。"
        category = str(args.get("category") or "fact").strip()
        importance = float(args.get("importance") or 0.65)
        ttl_days = float(args["ttl_days"]) if args.get("ttl_days") else None

        about_nick = str(args.get("about_nickname") or "").strip()
        raw_people = args.get("people")
        pids = state.people.resolve_person_names_to_ids(raw_people)
        if about_nick:
            for uid in state.people.resolve_person_names_to_ids([about_nick]):
                if uid not in pids:
                    pids.insert(0, uid)

        scope_type, scope_id, keywords = _resolve_memory_scope(
            about_nickname=about_nick or (pids[0] if len(pids) == 1 else ""),
            raw_scope_type=str(args.get("scope_type") or ""),
            chat_id=ctx.focus_chat_id,
            chat_type=ctx.focus_chat_type,
            keywords=str(args.get("keywords") or ""),
        )
        # 多人标签名称顺带加入检索关键词
        if pids:
            pnames = state.people.resolve_ids_to_canonical_names(pids)
            for nm in pnames:
                if nm and nm not in keywords:
                    keywords = f"{keywords} {nm}".strip()

        await state.long_term.anote_impression(
            content=content,
            scope_type=scope_type,
            scope_id=scope_id,
            category=category,
            keywords=keywords,
            importance=importance,
            ttl_days=ttl_days,
            person_ids=pids,
        )
        return "已经记在心里了。"

    async def handle_manage_notes(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        action = str(args.get("action") or "list").strip().lower()
        if action == "add":
            content = str(args.get("text") if args.get("text") is not None else args.get("content") or "").strip()
            delay_min = args.get("delay_minutes")
            prio = args.get("priority") if args.get("priority") is not None else "mid"
            raw_people = args.get("people") if args.get("people") is not None else args.get("about")
            rep_id = args.get("replace") if args.get("replace") is not None else args.get("replace_id")
            _ok, msg, _item = state.plans.add_note(
                content,
                delay_minutes=float(delay_min) if delay_min else None,
                chat_id=ctx.focus_chat_id,
                priority=prio,
                people=raw_people,
                replace_id=int(rep_id) if rep_id is not None else None,
            )
            return msg

        raw_id = args.get("note_id") if args.get("note_id") is not None else args.get("plan_id")
        if action == "boost" and raw_id is not None:
            try:
                nid = int(raw_id)
            except (TypeError, ValueError):
                return "请提供有效的数字编号 note_id。"
            boosted = state.plans.boost_note(nid, priority=args.get("priority"))
            if boosted is None:
                return f"中期记忆池里没有编号为 #{nid} 的活跃条目。"
            return f"已为中期记忆 #{nid} 重置衰减计时（续×{boosted.boost_count}，档位={boosted.priority_tier}）。"

        if action in ("remove", "delete", "done", "cancel", "drop") and raw_id is not None:
            try:
                nid = int(raw_id)
            except (TypeError, ValueError):
                return "请提供有效的数字编号 note_id。"
            existing = state.plans.get_item(nid)
            if existing is None or existing.status != "pending":
                return f"笔记板里没有编号为 #{nid} 的活跃条目。"

            promote = bool(
                args.get("promote")
                if args.get("promote") is not None
                else args.get("promote_to_long_term", False)
            )
            if promote:
                about_nick = str(
                    args.get("about") if args.get("about") is not None else args.get("about_nickname") or ""
                )
                pids = list(existing.person_ids)
                for uid in state.people.resolve_person_names_to_ids(args.get("people") or ([about_nick] if about_nick else [])):
                    if uid not in pids:
                        pids.append(uid)
                scope_type, scope_id, keywords = _resolve_memory_scope(
                    about_nickname=about_nick or (pids[0] if len(pids) == 1 else ""),
                    chat_id=existing.chat_id or ctx.focus_chat_id,
                    chat_type=ctx.focus_chat_type if not existing.chat_id else None,
                    keywords=str(args.get("keywords") or ""),
                )
                category = str(args.get("category") or "episode").strip()
                if category not in ("fact", "preference", "episode", "meme", "relation"):
                    category = "episode"
                mem = await state.long_term.anote_impression(
                    content=existing.content,
                    scope_type=scope_type,
                    scope_id=scope_id,
                    category=category,
                    keywords=keywords,
                    importance=0.72,
                    person_ids=pids,
                )
                state.plans.mark_promoted_to_ltm(nid)
                state.plans.remove_note(nid, status="promoted")
                usage = state.plans.get_usage()
                return (
                    f"已将 #{nid} 从中期笔记板移除并沉淀进长期记忆（#{mem.id}，归属 {scope_type}:{scope_id}）。"
                    f"[当前容量 {usage['count']}/{usage['max_items']} 条 · {usage['chars']}/{usage['max_total_chars']} 字]"
                )

            status = "cancelled" if action == "cancel" else "done"
            state.plans.remove_note(nid, status=status)
            usage = state.plans.get_usage()
            return (
                f"已从中期笔记板移除 #{nid}（直接忘掉，未转存长期记忆）。"
                f"[当前容量 {usage['count']}/{usage['max_items']} 条 · {usage['chars']}/{usage['max_total_chars']} 字]"
            )

        return state.plans.format_list_for_tool(limit=20)

    async def handle_memory(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        raw_action = str(args.get("action") or "").strip().lower()
        if not raw_action or raw_action in ("recall", "search", "query"):
            q = str(args.get("query") or args.get("text") or args.get("content") or "").strip()
            return await handle_recall_memory({"query": q}, ctx)
        return await handle_manage_notes(args, ctx)

    async def handle_check_person(args: dict[str, Any], _ctx: ToolExecutionContext) -> str:
        ref = str(args.get("name_or_id") or "").strip()
        if not ref:
            return "请提供要查看的人名、外号或 QQ 号。"
        prof = state.people.find(ref)
        if prof is None:
            return f"暂时没有关于 '{ref}' 的人物档案，可能还不熟。"
        card = state.people.format_person_card(prof)
        # v1.11.0 精确展示绑定到此人 user_id 的中期记忆池条目与长期记忆
        mt_items = state.plans.list_pending_by_person(prof.user_id)
        if mt_items:
            mt_lines = [
                f"- #{p.id} [{state.plans.heat_label(state.plans.compute_effective_priority(p))}·"
                f"{state.plans.compute_effective_priority(p):.2f}] {p.content}"
                for p in mt_items[:4]
            ]
            card += "\n近期中期记忆池关联：\n" + "\n".join(mt_lines)

        tagged_mems = state.long_term.recall_by_persons([prof.user_id], limit_per_person=5, total_limit=5)
        seen_ids = {m.id for m in tagged_mems}
        if len(tagged_mems) < 4:
            query_terms = " ".join(
                dict.fromkeys(t for t in (prof.canonical_name, prof.last_nickname, prof.user_id) if t)
            )
            extra = await state.long_term.recall(query_terms, top_k=3)
            for em in extra:
                if em.id not in seen_ids:
                    tagged_mems.append(em)
                    seen_ids.add(em.id)
        if tagged_mems:
            card += "\n相关长期记忆：\n" + state.long_term.format_memories_as_impressions(tagged_mems[:5])
        return card

    async def handle_update_person_impression(
        args: dict[str, Any], _ctx: ToolExecutionContext
    ) -> str:
        ref = str(args.get("name_or_id") or "").strip()
        if not ref:
            return "请指明要更新印象的群友昵称或 QQ 号。"
        impression = args.get("impression")
        familiarity = args.get("familiarity")
        affinity_delta = args.get("affinity_delta")
        updated = state.people.update_impression(
            ref,
            impression=str(impression) if impression is not None else None,
            familiarity=str(familiarity) if familiarity is not None else None,
            affinity_delta=float(affinity_delta) if affinity_delta is not None else None,
        )
        if updated is None:
            return f"没找到名为 '{ref}' 的群友档案。"
        ev = state.evaluate_at_gate(updated.user_id)
        display_name = updated.canonical_name or updated.last_nickname or updated.user_id
        if updated.last_nickname and updated.last_nickname.casefold() != display_name.casefold():
            display_name = f"{display_name}（现名：{updated.last_nickname}）"
        return (
            f"已更新对 {display_name} 的印象（熟络度={updated.familiarity}，"
            f"好感={updated.affinity:+.2f}，当前@响应概率约 {ev.accept_prob:.0%}）。"
        )

    async def handle_rename_person(args: dict[str, Any], _ctx: ToolExecutionContext) -> str:
        ref = str(args.get("name_or_id") or "").strip()
        new_name = str(args.get("new_name") or "").strip()
        if not ref or not new_name:
            return "需要同时提供目标群友当前称呼/昵称（name_or_id）以及新的唯一称呼（new_name）。"
        _ok, msg, _prof = state.people.rename_person(ref, new_name)
        return msg

    broker.register_many(
        [
            ToolSpec(
                name="memory",
                description=(
                    "按关键词或人名深查长期记忆库（FTS5 + 语义向量混合检索）。"
                    "醒来时系统已自动浮现在场人物绑定记忆与高相关印象，仅当眼前信息不够、需要主动回忆过往细节时再调用。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "想回忆的关键词、事件线索或群友称呼"},
                        "memo": {"type": "string", "description": "可选的本轮备忘，仅在旧记录压缩时可能保留"},
                    },
                },
                handler=handle_memory,
                core=True,
            ),
            ToolSpec(
                name="note_impression",
                description=(
                    "手动把一件值得长期记住的事实、群梗、偏好或约定写入长期记忆库。"
                    "1-3 天内的短期热事优先记入 send_message/close_session 的 notes 中期记忆池；"
                    "明确想长期留存的再调用本工具，并填 people 或 about_nickname 绑定到对应群友。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "精炼完整的长期记忆内容（1-2 句话说清谁、什么事）"},
                        "people": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选：这条记忆涉及的群友唯一称呼列表，绑定后对方在场会自动浮现",
                        },
                        "about_nickname": {"type": "string", "description": "可选：关联的单个群友称呼、昵称或 QQ 号"},
                        "category": {
                            "type": "string",
                            "enum": ["fact", "preference", "episode", "meme", "relation"],
                            "description": "记忆分类：fact=事实，preference=偏好，episode=事件经历，meme=群梗，relation=人物关系",
                        },
                        "keywords": {"type": "string", "description": "2-4 个便于日后检索的关键词（空格分隔）"},
                        "importance": {"type": "number", "description": "重要度 0.1~1.0（越重要越不易随时间衰减）"},
                        "ttl_days": {"type": "number", "description": "可选有效期天数（适合有明确过期时间的事）"},
                    },
                    "required": ["content"],
                },
                handler=handle_note_impression,
                core=True,
            ),
            ToolSpec(
                name="check_person",
                description=(
                    "查阅某位群友的完整档案：固定称呼、曾用名、初识来源、熟络度、主观好感度、"
                    "近期互动统计，以及所有锚定在此人身上的中期与长期记忆。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {"type": "string", "description": "群友的固定称呼、当前昵称或 QQ 号"}
                    },
                    "required": ["name_or_id"],
                },
                handler=handle_check_person,
                core=True,
            ),
            ToolSpec(
                name="update_person_impression",
                description=(
                    "直接更新某位群友的主观人物印象、熟络度或微调好感度。"
                    "日常对话收尾时也可直接通过 send_message/close_session 的 notes.people 零额外步数顺手更新；"
                    "需要单独调整印象或拉低骚扰者好感（会提高后续忽略其 @ 的概率）时可调用本工具。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {"type": "string", "description": "群友固定称呼、昵称或 QQ 号"},
                        "impression": {"type": "string", "description": "1-2 句关于此人的自然主观印象"},
                        "familiarity": {
                            "type": "string",
                            "enum": ["陌生", "眼熟", "熟络"],
                            "description": "可选：手动校准与对方的熟络度档位",
                        },
                        "affinity_delta": {
                            "type": "number",
                            "description": "可选：单次好感度微调量，范围 -0.35 到 +0.25",
                        },
                    },
                    "required": ["name_or_id"],
                },
                handler=handle_update_person_impression,
                core=True,
            ),
            ToolSpec(
                name="rename_person",
                description=(
                    "修改某位群友的全局唯一固定称呼/外号（当对方改名、外号已叫熟或初始称呼太长/容易撞名时使用）。"
                    "改名后所有历史与未来记忆中的人物标签会自动同步，原称呼会保留在曾用名中。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {"type": "string", "description": "目标群友当前的固定称呼、昵称或 QQ 号"},
                        "new_name": {"type": "string", "description": "新的全局唯一称呼（1~20 字，避免与已有群友重名）"},
                    },
                    "required": ["name_or_id", "new_name"],
                },
                handler=handle_rename_person,
                core=True,
            ),
        ]
    )
    # 零 Schema 成本向后兼容旧工具名
    broker.register_compat_handler("recall_memory", handle_recall_memory)
    broker.register_compat_handler("manage_notes", handle_manage_notes)
    broker.register_compat_handler("manage_plan", handle_manage_notes)
