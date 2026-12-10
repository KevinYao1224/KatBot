"""由统一状态模块（BotState）向 ToolBroker 暴露的状态类 Tool（v1.7.0 精简 Schema 版）。

Core Tools（常驻极简 Schema）：
- `recall_memory`：检索长期记忆
- `manage_notes`（别名 `manage_plan`）：自主中期记忆笔记板（严格字数/条数限额，删时可选沉淀进长期记忆或忘掉）

On-Demand Tools（按需通过 load_skill 激活，省去日常每步输入 Token）：
- `note_impression`（经 `chat_extras` 解锁，支持 `about_nickname` 绑定群友 `user:<uid>`）
- `check_person` / `update_person_impression`（经 `person_profile` 解锁）
- `rename_person`（经 `person_naming` 或 `person_profile` 解锁）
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
        return "已经记在心里了（请自然继续聊天，不要向对方汇报“已记录”）。"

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
            "请自然继续，不要向对方播报你修改了他的好感度。"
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
                description="深查长期记忆(近期中期池与在场人物记忆已自动浮现,不够再查)。",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "回忆线索或人名"},
                        "memo": {"type": "string"},
                        "think_next": {"type": "boolean"},
                    },
                },
                handler=handle_memory,
                core=True,
            ),
            ToolSpec(
                name="note_impression",
                description="手动将值得长期记住的事记入长期记忆（填 people 或 about_nickname 自动锚定对应群友）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "简短印象描述"},
                        "people": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选：关联的群友唯一称呼列表",
                        },
                        "about_nickname": {"type": "string", "description": "可选：关联的单个群友称呼/QQ号"},
                        "category": {
                            "type": "string",
                            "enum": ["fact", "preference", "episode", "meme", "relation"],
                        },
                        "keywords": {"type": "string", "description": "2-4个检索词"},
                        "importance": {"type": "number", "description": "0.1~1.0"},
                        "ttl_days": {"type": "number", "description": "可选有效期天数"},
                    },
                    "required": ["content"],
                },
                handler=handle_note_impression,
                core=False,  # 下沉至 chat_extras 按需加载
            ),
            ToolSpec(
                name="check_person",
                description="查看群友完整档案（外号、熟络度、好感、@频率与相关记忆）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {"type": "string", "description": "群友称呼/昵称/QQ号"}
                    },
                    "required": ["name_or_id"],
                },
                handler=handle_check_person,
                core=False,  # 下沉至 person_profile 按需加载
            ),
            ToolSpec(
                name="update_person_impression",
                description="更新群友印象、熟络度或微调好感（affinity_delta ∈ [-0.35,+0.25]；降好感会提高自动忽略其@的概率）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {"type": "string", "description": "群友称呼或QQ号"},
                        "impression": {"type": "string", "description": "1-2句人物印象"},
                        "familiarity": {"type": "string", "enum": ["陌生", "眼熟", "熟络"]},
                        "affinity_delta": {"type": "number", "description": "-0.35~+0.25"},
                    },
                    "required": ["name_or_id"],
                },
                handler=handle_update_person_impression,
                core=False,  # 下沉至 person_profile 按需加载
            ),
            ToolSpec(
                name="rename_person",
                description="修改群友的全局唯一固定称呼/外号（原称呼保留为曾用名）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "name_or_id": {"type": "string", "description": "当前称呼/名片/QQ号"},
                        "new_name": {"type": "string", "description": "新的唯一称呼（1~20字）"},
                    },
                    "required": ["name_or_id", "new_name"],
                },
                handler=handle_rename_person,
                core=False,  # 仅加载 person_naming / person_profile 后解锁
            ),
        ]
    )
    # 零 Schema 成本向后兼容旧工具名
    broker.register_compat_handler("recall_memory", handle_recall_memory)
    broker.register_compat_handler("manage_notes", handle_manage_notes)
    broker.register_compat_handler("manage_plan", handle_manage_notes)
