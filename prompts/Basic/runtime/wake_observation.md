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

请决定下一步（无论休息还是活跃都可用同一套批读/批发/记事能力；不代表每个群都要回复）：
- 跨群回复或混排贴表情/戳一戳后收尾：1 步调 `send_message(messages=[{chat_id,text,reply_to,react}], and_close=true, notes={...})`（纯 `react`/`poke` 不占文字配额，跨支线填 `reply_to="mN"`）；
- 都不想发言但有值得记 1–3 天的群话题/人物近况，或只想轻互动潜水：直接 `close_session(react=..., notes={add/boost/drop})`（纯潜水备忘可留空）；
- 想批量翻/速览多群前文、深查长期记忆或私聊 1v1 连聊：调 `read_chat(chat_ids=[...])` / `memory` / `listen_chat`。
