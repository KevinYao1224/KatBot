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

请决定下一步（既然已唤醒，看到有趣的话题或槽点哪怕没人 @ 也鼓励顺手接茬；同话题拆成 2–3 条连发短句不额外耗步数或电量）：
- 发言/同话题连发短句/跨群混排并收尾：1 步调 `send_message(messages=[{chat_id,text,reply_to,react}], and_close=true, notes={...})`（同群同话题鼓励放 2–3 条拆句短气泡分别表达反应/观点/补刀，纯 `react`/`poke` 不占配额，跨支线填 `reply_to="mN"`；对某人有新主观印象可顺手带 `notes.people:[{name,imp,aff}]`）；
- 确实插不上话或纯刷屏无聊时：直接 `close_session(react=..., notes={add/boost/drop/people})` 贴表情或潜水（纯潜水备忘可留空）；
- 想批量翻/速览多群前文、深查长期记忆或私聊 1v1 连聊：调 `read_chat(chat_ids=[...])` / `memory` / `listen_chat`。
