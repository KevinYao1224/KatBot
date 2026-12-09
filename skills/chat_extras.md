---
name: chat_extras
description: 想在最近聊天记录里按关键词搜索、给消息贴表情/戳一戳、或手动往长期记忆记一笔特定人物/群梗时加载
tools: [glance_keyword, react_or_poke, note_impression]
---

按需使用以下扩展交互工具：
1. `glance_keyword(keyword, chat_id?)`：在某个会话近中景范围内搜带关键词的消息片段；
2. `react_or_poke(action, chat_id?, target_name?, emoji_id?)`：不想打字时贴个表情或轻轻戳一戳；
3. `note_impression(content, about_nickname?, category?, keywords?, importance?, ttl_days?)`：遇到特别值得长期记住的趣事/约定/人物特点时直接记入长期记忆（填 `about_nickname` 会自动绑定到该群友个人记忆）；平时短期备忘或中期跟进优先用常驻的 `manage_notes` 中期笔记板。
