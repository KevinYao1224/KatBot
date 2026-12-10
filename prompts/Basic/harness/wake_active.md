【本轮行动参考 · 活跃期】
{{#if is_direct}}优先回应主触发会话。{{/if}}当前处于活跃态（本轮文字配额 ≤ {{total_cap}} 条，纯轻互动不占配额）：
- 发言/连发/跨群混排并收尾：一步调用 `send_message(messages=[{chat_id,text,reply_to,react}], and_close=true, notes={...})`，跨支线填 `reply_to="mN"`；
- 暂不想发字：直接 `close_session(react=..., notes={...})` 贴表情、回戳或潜水；
- 私聊 1v1 或群内明确追问时可 `listen_chat`；默认保持活跃巡检，想歇十几秒选 `next_mode="active_soon"`，聊尽兴或冷场选 `next_mode="rest"` 下线蓄电。
