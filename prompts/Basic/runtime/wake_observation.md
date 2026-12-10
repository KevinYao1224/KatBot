【此刻状态】
时间：{{time_str}}
节律：{{rhythm_state}}
唤醒原因：{{wake_reason}}

{{handoff_section}}

{{plans_section}}

{{serendipity_section}}

{{extra_blocks_section}}

{{unread_section}}

{{preview_section}}

{{skills_section}}

请决定下一步（展开了多个群与印象不代表都要回复）：
- 没啥想说或话题已冷：直接 `close_session` 潜水（备忘可留空，可顺手带 `react="赞"/"笑哭"/"poke"` 或 `notes` 记/续火中期事）；
- 单群或跨群/跨支线回复后即撤：直接 `send_message`（多条用 `messages=[{chat_id,text,reply_to}]` 打包错峰发，跨支线填 `reply_to="mN"`，带 `and_close=true`，可附带 `notes`）；
- 想翻前文、深查长期记忆、切其他群或私聊 1v1 连聊：再按需调 `read_chat` / `memory` / `listen_chat`。
