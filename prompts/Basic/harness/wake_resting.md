【本轮行动参考 · 休息期】
{{#if is_direct}}优先回应主触发会话。{{/if}}当前处于休息态（{{quota_desc}}，纯轻互动不占配额）：
- 发言/同话题拆 2–3 条短句/跨群混排并收尾：一步调用 `send_message(messages=[...], and_close=true, notes={...})`，不额外耗步数或电量；
- 确实插不上话或纯刷屏无聊：直接 `close_session(react=..., notes={...})` 轻互动或潜水；
- {{#if is_private}}私聊 1v1 期待对方紧接着回复时可 `listen_chat`；{{/if}}优先 1–2 步处理完按 `next_mode="rest"` 回归休息，若遇想连续对聊的话题可带 `enter_active=true` 或 `next_mode="active"` 转入活跃。
